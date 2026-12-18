"""Offline inference for Haas-ja-v1.0-Ternary. (Modified: load_audio uses scipy.io.wavfile instead of soundfile.)"""
import argparse
import math
from pathlib import Path

import numpy as np
import sentencepiece as spm
from scipy.io import wavfile
import torch
from torch.nn import functional as F

BLANK = 3072
LAYERS = 24


def load_audio(src):
    sr, data = wavfile.read(str(src))
    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:
            array = (data.astype(np.float32) - 128.0) / 128.0
        else:
            array = data.astype(np.float32) / float(abs(np.iinfo(data.dtype).min))
    else:
        array = data.astype(np.float32, copy=False)
    wave = array if array.ndim == 1 else array.mean(axis=1)
    if not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Input audio is empty or invalid")
    if sr != 16000:
        from scipy.signal import resample_poly
        g = math.gcd(sr, 16000)
        wave = resample_poly(wave, 16000 // g, sr // g).astype(np.float32, copy=False)
    return torch.from_numpy(wave)


def positions(n, device, dtype):
    p = torch.arange(n - 1, -n, -1, device=device, dtype=torch.float32)
    d = torch.arange(0, 1024, 2, device=device, dtype=torch.float32)
    a = p[:, None] * torch.exp(d * (-math.log(10000) / 1024))
    return torch.stack((a.sin(), a.cos()), -1).reshape(-1, 1024).to(dtype)


def norm(x, w, prefix):
    return F.layer_norm(x, (x.shape[-1],), w[prefix + ".weight"], w[prefix + ".bias"])


def encoder_block(x, w, pos, pad):
    batch, steps, _ = x.shape

    def dense(t, key):
        return F.linear(t, w[key + ".weight"].flatten(1))

    def ff(t, num):
        h = norm(t, w, "norm_feed_forward" + num)
        h = F.silu(dense(h, "feed_forward" + num + ".linear1"))
        return t + 0.5 * dense(h, "feed_forward" + num + ".linear2")

    def heads(t, letter):
        return dense(t, "self_attn.linear_" + letter).reshape(-1, t.shape[-2], 8, 128).transpose(1, 2)

    x = ff(x, "1")
    h = norm(x, w, "norm_self_att")
    q, k, v = (heads(h, l) for l in "qkv")
    u = q + w["self_attn.pos_bias_u"][:, None, :]
    r = q + w["self_attn.pos_bias_v"][:, None, :]
    bd = r @ heads(pos, "pos").transpose(-1, -2)
    bd = F.pad(bd, (1, 0)).reshape(batch, 8, 2 * steps, steps)
    bd = bd[:, :, 1:].reshape(batch, 8, steps, 2 * steps - 1)[..., :steps]
    scores = (u @ k.transpose(-1, -2) + bd) * (128 ** -0.5)
    if pad is not None:
        scores = scores.masked_fill(pad[:, None, None, :], float("-inf"))
    h = (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, steps, 1024)
    x = x + dense(h, "self_attn.linear_out")

    h = F.glu(dense(norm(x, w, "norm_conv"), "conv.pointwise_conv1"), -1)
    if pad is not None:
        h = h.masked_fill(pad[..., None], 0)
    h = F.conv1d(h.transpose(1, 2), w["conv.depthwise_conv.weight"], padding=4, groups=1024)
    h = F.batch_norm(h, w["conv.batch_norm.running_mean"], w["conv.batch_norm.running_var"],
                     w["conv.batch_norm.weight"], w["conv.batch_norm.bias"], training=False)
    x = x + dense(F.silu(h.transpose(1, 2)), "conv.pointwise_conv2")
    return norm(ff(x, "2"), w, "norm_out")


def subset(state, prefix):
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


class Haas:
    def __init__(self, state, vocab, device="cpu", dtype=torch.float32):
        self.device = torch.device(device)
        self.dtype = dtype
        self.vocab = vocab
        self.tokenizer = spm.SentencePieceProcessor(model_proto=vocab)
        self.w = {k: v.to(self.device, dtype if k.startswith("encoder.") else torch.float32)
                  for k, v in state.items() if not k.endswith(".num_batches_tracked")}
        self.blocks = [subset(self.w, f"encoder.layers.{i}.") for i in range(LAYERS)]
        self.pred = subset(self.w, "decoder.prediction.dec_rnn.")
        self.kda = [subset(self.pred, f"layers.{i}.") for i in range(2)]
        for w in self.kda:
            w["qkv"] = torch.cat([w[l + "_proj.weight"] for l in "qkv"])
            w["conv"] = torch.cat([w[l + "_conv1d.weight"] for l in "qkv"]).squeeze(1)

    @classmethod
    def load(cls, path, device="cpu", dtype=torch.float32):
        from packing import unpack
        return cls(*unpack(path, dtype), device, dtype)

    def frontend(self, waves):
        w = self.w
        lengths = torch.tensor([max(len(y), 480) for y in waves], device=self.device)
        wave = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True).to(self.device)
        wave = F.pad(wave, (0, max(0, 480 - wave.shape[1])))
        wave = torch.cat((wave[:, :1], wave[:, 1:] - 0.97 * wave[:, :-1]), 1)
        wave.masked_fill_(torch.arange(wave.shape[1], device=self.device)[None, :] >= lengths[:, None], 0)
        spec = torch.stft(wave, 512, 160, 400, w["preprocessor.featurizer.window"],
                          pad_mode="constant", return_complex=True)
        mel = (w["preprocessor.featurizer.fb"] @ spec.abs().square() + 2**-24).log()
        lengths = lengths // 160
        mask = torch.arange(mel.shape[2], device=self.device)[None, None, :] >= lengths[:, None, None]
        avg = mel.masked_fill(mask, 0).sum(-1) / lengths[:, None]
        diff = (mel - avg[..., None]).masked_fill(mask, 0)
        std = (diff.square().sum(-1) / (lengths - 1)[:, None]).sqrt()
        x = (diff / (std[..., None] + 1e-5)).transpose(1, 2).unsqueeze(1)
        x = F.pad(x, (0, 0, 0, -x.shape[2] % 16)).to(self.dtype)
        for j in (0, 2, 3, 5, 6):
            p = f"encoder.pre_encode.conv.{j}"
            down = j in (0, 2, 5)
            x = F.conv2d(x, w[p + ".weight"], w[p + ".bias"], stride=2 if down else 1,
                         padding=int(down), groups=256 if j in (2, 5) else 1)
            if j in (0, 3, 6):
                x = F.relu(x)
        x = F.linear(x.transpose(1, 2).flatten(2), w["encoder.pre_encode.out.weight"],
                     w["encoder.pre_encode.out.bias"])
        return x * 32, (lengths + 7) // 8

    def encode(self, x, lengths, taps=()):
        pos = positions(x.shape[1], x.device, x.dtype)
        pad = torch.arange(x.shape[1], device=x.device)[None, :] >= lengths[:, None]
        states = []
        for i, block in enumerate(self.blocks, 1):
            x = encoder_block(x, block, pos, pad)
            if i in taps:
                states.append(x)
        final = F.linear(x.float(), self.w["joint.enc.weight"], self.w["joint.enc.bias"])
        return final, states

    def predict(self, labels, state=None):
        x = self.w["decoder.prediction.embed.weight"][labels]
        new = []
        for i, w in enumerate(self.kda):
            h = norm(x, self.pred, f"norms.{i}")
            if state is None:
                hist = h.new_zeros((len(h), 960, 3))
                memory = h.new_zeros((len(h), 5, 64, 64))
            else:
                hist, memory = state[i]
            conv = torch.cat((hist, F.linear(h, w["qkv"])[..., None]), -1)
            q, k, v = F.silu((conv * w["conv"]).sum(-1)).reshape(-1, 3, 5, 64).unbind(1)
            q, k = (a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1e-6) for a in (q, k))
            f = F.linear(F.linear(h, w["f_proj.0.weight"]), w["f_proj.1.weight"])
            decay = -w["A_log"].exp()[:, None] * F.softplus(f + w["dt_bias"]).reshape(-1, 5, 64)
            beta = F.linear(h, w["b_proj.weight"]).sigmoid()
            memory = memory * decay.exp()[..., None]
            err = v - (memory * k[..., None]).sum(-2)
            memory = memory + (beta[..., None] * k)[..., None] * err[..., None, :]
            y = (memory * (q * 0.125)[..., None]).sum(-2)
            y = F.rms_norm(y, (64,), w["o_norm.weight"], eps=1e-5)
            gate = F.linear(F.linear(h, w["g_proj.0.weight"]), w["g_proj.1.weight"], w["g_proj.1.bias"])
            x = x + F.linear(y.flatten(1) * gate.sigmoid(), w["o_proj.weight"])
            new.append((conv[..., 1:], memory))
        x = norm(x, self.pred, "final_norm")
        return F.linear(x, self.w["joint.pred.weight"], self.w["joint.pred.bias"]), new

    def joint(self, audio, pred):
        return F.linear(F.relu(audio + pred), self.w["joint.joint_net.2.weight"], self.w["joint.joint_net.2.bias"])

    def decode(self, audio, lengths, align=False):
        b, n, _ = audio.shape
        rows = torch.arange(b, device=audio.device)
        t = torch.zeros_like(rows)
        count = torch.zeros_like(rows)
        pred, state = self.predict(torch.full_like(t, BLANK))
        tokens, path = [], []
        while True:
            if align:
                path.append((t, pred))
            scores = self.joint(audio[rows, t.clamp_max(n - 1)], pred)
            ids = scores[:, :BLANK + 1].argmax(-1)
            ids = torch.where(t < lengths, ids, BLANK)
            emit = ids.ne(BLANK)
            tokens.append(ids)
            dt = scores[:, BLANK + 1:].argmax(-1)
            count = count + emit.long()
            dt = torch.where(emit & (count < 10), dt, dt.clamp_min(1))
            count = torch.where(dt > 0, 0, count)
            t = t + dt
            if not (t < lengths).any().item():
                break
            if b == 1:
                if emit.item():
                    pred, state = self.predict(ids, state)
                continue
            nxt, new = self.predict(ids, state)
            pred = torch.where(emit[:, None], nxt, pred)
            state = [(torch.where(emit[:, None, None], a, c), torch.where(emit[:, None, None, None], d, e))
                     for (a, d), (c, e) in zip(new, state)]
        ids = torch.stack(tokens, 1).tolist()
        text = [self.tokenizer.decode([t for t in seq if t != BLANK]) for seq in ids]
        return (text, path) if align else text

    @torch.inference_mode()
    def transcribe(self, waves):
        x, lengths = self.frontend(waves)
        return self.decode(self.encode(x, lengths)[0], lengths)


def segments(wave):
    while len(wave) > 30 * 16000:
        stop = min(30 * 16000, len(wave) - 16000)
        region = wave[22 * 16000:stop - stop % 640].reshape(-1, 640)
        cut = 22 * 16000 + int(region.square().mean(1).argmin()) * 640 + 320
        yield wave[:cut]
        wave = wave[cut:]
    yield wave


def default_model():
    here = Path(__file__).resolve().parent
    root = here / "haas-ja-ternary.safetensors"
    return root if root.is_file() else here / "output" / "haas-ja-ternary.safetensors"


def inference_dtype(device, force_fp32=False):
    if force_fp32:
        return torch.float32
    dev_type = torch.device(device).type
    if dev_type == "cpu":
        caps = getattr(torch.cpu, "get_capabilities", lambda: {})()
        return torch.bfloat16 if caps.get("avx512_bf16") or caps.get("amx_bf16") else torch.float32
    if dev_type == "cuda":
        return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    return torch.float32


def save_transcript(source, text):
    for n in range(1, 10000):
        suffix = "" if n == 1 else f"-{n}"
        dest = Path(str(source) + f".haas{suffix}.txt")
        try:
            with dest.open("x", encoding="utf-8") as out:
                print(text, file=out)
            return dest
        except FileExistsError:
            continue
    raise FileExistsError("No free transcript filename")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--model", default=default_model())
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save", action="store_true", help="Write UTF-8 text next to the audio")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true")
    precision.add_argument("--fp32", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    m = Haas.load(a.model, a.device, torch.bfloat16 if a.bf16 else inference_dtype(a.device, a.fp32))
    for name in a.audio:
        transcript = "".join(m.transcribe([y])[0] for y in segments(load_audio(name)))
        print(transcript)
        if a.save:
            print(save_transcript(name, transcript))

