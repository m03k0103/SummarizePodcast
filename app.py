import html
import os
import sys
import traceback
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import streamlit as st

# Source フォルダからモジュールインポート
PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_ROOT / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from download_and_summarize_podcast import (
    find_ffmpeg,
    generate_english_summary,
    generate_japanese_summary,
    load_whisper_model,
    normalize_text,
)
from output_store import (
    OUTPUT_DIR,
    _split_output_suffix,
    build_local_output_index,
    canonical_filename_key,
    find_output_file,
    format_date,
    format_date_ymd,
    format_duration,
    get_podcast_output_dir,
    lookup_local_output_file,
    sanitize_filename,
)
from state_store import (
    extract_podcast_uuid,
    fetch_feed_data as _fetch_feed_data_uncached,
    is_episode_processed,
    is_podcast_already_saved,
    load_saved_podcasts,
    save_saved_podcasts,
)
from pipeline import (
    download_episode_audio,
    execute_episode_pipeline,
    load_haas_model_uncached,
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class StreamlitReporter:
    """pipeline / gemini_asr の進捗通知を Streamlit UI へ出力するアダプタ"""

    def __init__(self) -> None:
        self._progress_bar = None

    def write(self, message: str) -> None:
        st.write(message)

    def caption(self, message: str) -> None:
        st.caption(message)

    def info(self, message: str) -> None:
        st.info(message)

    def spinner(self, message: str):
        return st.spinner(message)

    def progress(self, ratio: float, text: str = "") -> None:
        clamped = max(0.0, min(1.0, float(ratio)))
        if self._progress_bar is None:
            self._progress_bar = st.progress(clamped, text=text)
        else:
            self._progress_bar.progress(clamped, text=text)

    def progress_done(self) -> None:
        if self._progress_bar is not None:
            self._progress_bar.empty()
            self._progress_bar = None


@st.cache_resource(show_spinner=False)
def load_haas_model(model_path: str):
    return load_haas_model_uncached(model_path)


@st.cache_resource(show_spinner=False)
def get_cached_whisper_model(model_name: str):
    return load_whisper_model(model_name)


@st.cache_data(ttl=180, show_spinner=False)
def fetch_feed_data(url_or_uuid: str) -> tuple[dict, list[dict]]:
    return _fetch_feed_data_uncached(url_or_uuid)


# ページ基本設定
st.set_page_config(
    page_title="Podcast AI Summarizer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# スタイル読み込み (Design.md §1.1 / BAN-09 準拠: 外部 CSS 一本化)
def load_css(css_path: Path) -> None:
    if css_path.exists():
        css_content = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


load_css(PROJECT_ROOT / "styles.css")


# --- サイドバー設定 ---
st.sidebar.title("⚙️ 設定")

st.sidebar.subheader("🤖 AI 要約設定")
llm_provider = st.sidebar.selectbox(
    "LLM プロバイダー",
    ["auto", "gemini", "openai", "ollama", "textrank"],
    index=0,
    help="auto: APIキーがあればGemini/OpenAI、無ければTextRankに自動フォールバック"
)

default_gemini_key = os.environ.get("GEMINI_API_KEY", "")
gemini_key_input = st.sidebar.text_input(
    "🔑 Gemini API Key",
    value=default_gemini_key,
    type="password",
    help="GEMINI_API_KEY 環境変数がセットされている場合は自動読込されます"
)
if gemini_key_input:
    os.environ["GEMINI_API_KEY"] = gemini_key_input

default_openai_key = os.environ.get("OPENAI_API_KEY", "")
openai_key_input = st.sidebar.text_input(
    "🔑 OpenAI API Key",
    value=default_openai_key,
    type="password",
    help="OPENAI_API_KEY 環境変数がセットされている場合は自動読込されます"
)
if openai_key_input:
    os.environ["OPENAI_API_KEY"] = openai_key_input

st.sidebar.subheader("🎙️ 文字起こし設定")
asr_engine = st.sidebar.selectbox(
    "文字起こしエンジン",
    [
        "Gemini (マルチモーダル / 話者分離対応)",
        "Whisper (ローカルモデル)",
        "Haas-ja-v1.0-Ternary (日本語 / ローカル)"
    ],
    index=0,
    help="Gemini: 音声を直接Geminiに渡して話者分離付きで文字起こし / Whisper: PC上でローカル実行"
)

whisper_model = "base"
gemini_asr_model = "gemini-transcribe-1"
if asr_engine.startswith("Whisper"):
    whisper_model = st.sidebar.selectbox(
        "Whisper モデルサイズ",
        ["tiny", "base", "small", "medium", "large"],
        index=0,
        help="tiny: 軽量 / base: 標準 / small, medium, large: 拡張モデル"
    )
else:
    model_choice = st.sidebar.selectbox(
        "Gemini モデル",
        [
            "gemini-transcribe-1 (第一選択 / 文字起こし専用・長尺対応)",
            "gemini-3.8-flash (標準推奨 / 単独25分分割)",
            "gemini-3.6-flash (標準予備 / 単独25分分割)",
            "gemini-3.5-transcribe (短尺特化: 50分未満 / 単独45分分割)",
            "gemini-3.5-flash-lite (軽量 / 高枠)",
            "gemini-3.1-flash-lite (最終予備)"
        ],
        index=0,
        help="音声認識および話者分離に使用するGeminiモデル（単独音声: gemini-transcribe-1 は分割なし、3.5-transcribe は 45分、3.6 / 3.8 / lite系は 25分。複数人対談: gemini-transcribe-1 は 14分、その他モデルは 15分）"
    )
    gemini_asr_model = model_choice.split()[0]
    if not gemini_key_input:
        st.sidebar.warning("⚠️ Gemini API Key を設定してください")





st.sidebar.markdown("---")
st.sidebar.subheader("💡 システム状態")
ffmpeg_path = find_ffmpeg()
if ffmpeg_path:
    st.sidebar.success("✅ FFmpeg 検出済み")
else:
    st.sidebar.error("❌ FFmpeg 未検出 (音声変換に必要です)")

# --- メインエリア ---
st.markdown('<div class="main-header">🎙️ Podcast AI Summarizer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">ポッドキャストの監視 ➔ 音声取得 ➔ 文字起こし ➔ AI 要約</div>', unsafe_allow_html=True)

if "pipeline_errors" not in st.session_state:
    st.session_state["pipeline_errors"] = []
if st.session_state["pipeline_errors"]:
    st.error(f"前回の処理で {len(st.session_state['pipeline_errors'])} 件のエラーが発生しました。詳細を確認してください。")
    for error_record in reversed(st.session_state["pipeline_errors"]):
        with st.expander(f"{error_record['title']} — {error_record['message'][:160]}"):
            st.code(error_record["traceback"] or error_record["message"])
    if st.button("エラー履歴を消去", key="clear_pipeline_errors"):
        st.session_state["pipeline_errors"] = []
        st.rerun()

# ポッドキャスト選択・入力バー
saved_podcasts = load_saved_podcasts()
st.markdown("### 📻 対象ポッドキャストの指定")

podcast_options = [p["name"] for p in saved_podcasts] + ["✏️ URLを直接指定"]
default_idx = 0
current_selected = st.session_state.get("selected_podcast_name")
if current_selected in podcast_options:
    default_idx = podcast_options.index(current_selected)

col_sel, col_del, col_custom = st.columns([5, 1, 6])

with col_sel:
    selected_option = st.selectbox("登録済み番組から選択", podcast_options, index=default_idx)
    st.session_state["selected_podcast_name"] = selected_option

with col_del:
    st.write("")
    st.write("")
    if selected_option != "✏️ URLを直接指定":
        if st.button("🗑️", key="del_selected_pod", help=f"「{selected_option}」を登録から削除"):
            saved_podcasts = [p for p in saved_podcasts if p["name"] != selected_option]
            save_saved_podcasts(saved_podcasts)
            st.session_state["selected_podcast_name"] = saved_podcasts[0]["name"] if saved_podcasts else "✏️ URLを直接指定"
            st.toast(f"🗑️ 「{selected_option}」の登録を解除しました", icon="ℹ️")
            st.rerun()

active_entry = next((p for p in saved_podcasts if p["name"] == selected_option), None)
current_podcast_is_monologue = active_entry.get("default_is_monologue", False) if active_entry else False
current_podcast_language = active_entry.get("language", "ja") if active_entry else "ja"

with col_custom:
    if selected_option == "✏️ URLを直接指定":
        active_url = st.text_input("Pocket Casts 番組 URL または UUID (入力すると自動保存されます)", placeholder="https://pocketcasts.com/podcast/...")
    else:
        active_url = active_entry["url"] if active_entry else ""
        c_mode, c_lang = st.columns([1, 1])
        with c_mode:
            selected_default_mode = st.radio(
                "⚙️ 標準構成",
                ["👥 対談", "🎙️ 単独"],
                index=1 if current_podcast_is_monologue else 0,
                horizontal=True,
                key=f"default_speaker_mode_{selected_option}",
                help="この番組のエピソード要約時に初期選択される構成です。"
            )
        with c_lang:
            selected_lang_label = st.radio(
                "🌐 番組言語",
                ["🇯🇵 日本語", "🇺🇸 英語"],
                index=0 if current_podcast_language == "ja" else 1,
                horizontal=True,
                key=f"podcast_language_{selected_option}",
                help="日本語番組では英語サマリ作成を省略し、API消費を50%削減します。"
            )

        new_default_mono = selected_default_mode.startswith("🎙️")
        new_lang = "ja" if selected_lang_label.startswith("🇯🇵") else "en"

        changed = False
        if active_entry and new_default_mono != current_podcast_is_monologue:
            active_entry["default_is_monologue"] = new_default_mono
            changed = True
        if active_entry and new_lang != current_podcast_language:
            active_entry["language"] = new_lang
            changed = True

        if changed:
            save_saved_podcasts(saved_podcasts)
            st.toast(f"💾 「{selected_option}」の設定を更新しました", icon="✅")
            st.rerun()

# ポッドキャストデータ取得
podcast_info, episodes = {}, []
podcast_key = extract_podcast_uuid(active_url) or sanitize_filename(selected_option)

if active_url.strip():
    try:
        podcast_info, episodes = fetch_feed_data(active_url.strip())
    except Exception as e:
        st.error(f"ポッドキャスト情報の取得に失敗しました: {e}")

# URL直接指定時の自動登録処理
if selected_option == "✏️ URLを直接指定" and active_url.strip() and episodes:
    if not is_podcast_already_saved(active_url.strip(), saved_podcasts):
        p_title = podcast_info.get("title") or "新規ポッドキャスト"
        existing_names = [p["name"] for p in saved_podcasts]
        final_name = p_title
        counter = 2
        while final_name in existing_names:
            final_name = f"{p_title} ({counter})"
            counter += 1

        saved_podcasts.append({
            "name": final_name,
            "url": active_url.strip(),
            "default_is_monologue": False
        })
        save_saved_podcasts(saved_podcasts)
        st.session_state["selected_podcast_name"] = final_name
        st.toast(f"📌 「{final_name}」を登録済み番組として自動保存しました！", icon="✅")
        st.rerun()

# 番組メタデータの表示
if podcast_info and episodes:
    p_title = normalize_text(podcast_info.get("title") or selected_option, single_line=True)
    p_author = normalize_text(podcast_info.get("author") or "不明", single_line=True)
    p_desc = normalize_text(podcast_info.get("description") or "", single_line=True)
    p_desc_short = p_desc[:220] + ("..." if len(p_desc) > 220 else "")

    st.markdown(f"""
<div class="podcast-card">
    <div class="podcast-card-title">{html.escape(p_title)}</div>
    <div class="podcast-card-meta">👤 <b>配信者:</b> {html.escape(p_author)} &nbsp;&nbsp;|&nbsp;&nbsp; 📦 <b>エピソード数:</b> {len(episodes)} 件</div>
    <div class="podcast-card-desc">{html.escape(p_desc_short)}</div>
</div>
""", unsafe_allow_html=True)


# タブ構成 (エピソード一覧・テキスト要約・アーカイブの3大構成)
tab1, tab2, tab3 = st.tabs([
    "📋 エピソード一覧",
    "📄 テキスト要約",
    "📚 アーカイブ閲覧"
])


# ==========================================
# タブ 1: 📋 エピソード一覧 (統合タブ)
# ==========================================
with tab1:
    st.subheader("📋 エピソード一覧")

    col_btn, col_blank = st.columns([1, 4])
    with col_btn:
        if st.button("🔄 最新フィード再取得", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    if not episodes:
        st.info("ポッドキャストのURLを指定すると、エピソード一覧が表示されます。")
    else:
        # ローカルの出力実ファイルを一括スキャン（NFD/NFC差異・全角記号・プレフィックス違いを吸収）
        local_index = build_local_output_index(p_title)

        # エピソードごとの処理状態を判定
        table_rows = []
        for idx, ep in enumerate(episodes):
            t_title = ep.get("title") or "Untitled Episode"
            t_guid = ep.get("uuid") or ep.get("id") or ep.get("url") or ""
            t_pub = ep.get("published") or ""
            t_dur = ep.get("duration")
            t_url = ep.get("url") or ep.get("media_url") or ""
            safe_title = sanitize_filename(t_title)
            ymd = format_date_ymd(t_pub)
            prefix = ymd if ymd else (t_guid if t_guid else "")
            output_base = f"{prefix}_{safe_title}" if prefix else safe_title

            audio_file = lookup_local_output_file(local_index, output_base, ".mp3", title_only=safe_title)
            has_audio = bool(audio_file and audio_file.exists() and audio_file.stat().st_size > 0)
            summary_file = lookup_local_output_file(local_index, output_base, ".summary.ja.md", title_only=safe_title)
            has_summary = bool(summary_file and summary_file.exists() and summary_file.stat().st_size > 0)

            table_rows.append({
                "選択": False,
                "No": idx + 1,
                "公開日": ymd if ymd else format_date(t_pub),
                "タイトル": t_title,
                "再生時間": format_duration(t_dur),
                "音声データ": "✅ 済" if has_audio else "⏳ 未",
                "要約データ": "✅ 済" if has_summary else "⏳ 未",
                "_idx": idx,
                "_has_audio": has_audio,
                "_has_summary": has_summary
            })

        df_episodes = pd.DataFrame(table_rows)

        # クイック選択ツールバー
        col_q1, col_q2, col_q3, col_q4, col_q_space = st.columns([1.5, 1.5, 1.2, 1.2, 3])
        
        # 選択状態のセッションキー管理
        select_state_key = f"selected_rows_{podcast_key}"
        editor_ver_key = f"ep_editor_ver_{podcast_key}"
        if select_state_key not in st.session_state:
            st.session_state[select_state_key] = [False] * len(episodes)
        elif len(st.session_state[select_state_key]) != len(episodes):
            st.session_state[select_state_key] = [False] * len(episodes)
        if editor_ver_key not in st.session_state:
            st.session_state[editor_ver_key] = 0

        with col_q1:
            if st.button("🆕 最新回を選択", key=f"q_latest_{podcast_key}", use_container_width=True):
                new_state = [False] * len(episodes)
                if new_state:
                    new_state[0] = True
                st.session_state[select_state_key] = new_state
                st.session_state[editor_ver_key] += 1
                st.rerun()

        with col_q2:
            if st.button("⚡ 未処理を選択", key=f"q_unproc_{podcast_key}", use_container_width=True):
                st.session_state[select_state_key] = [not row["_has_summary"] for row in table_rows]
                st.session_state[editor_ver_key] += 1
                st.rerun()

        with col_q3:
            if st.button("☑️ 全選択", key=f"q_all_{podcast_key}", use_container_width=True):
                st.session_state[select_state_key] = [True] * len(episodes)
                st.session_state[editor_ver_key] += 1
                st.rerun()

        with col_q4:
            if st.button("⬜ 全解除", key=f"q_clear_{podcast_key}", use_container_width=True):
                st.session_state[select_state_key] = [False] * len(episodes)
                st.session_state[editor_ver_key] += 1
                st.rerun()

        # セッションの選択状態を DataFrame に適用
        df_episodes["選択"] = st.session_state[select_state_key]

        # 高密度1行ステータスバー (Design.md §1.4-2)
        total_eps = len(table_rows)
        audio_done_cnt = sum(1 for r in table_rows if r["_has_audio"])
        summary_done_cnt = sum(1 for r in table_rows if r["_has_summary"])
        st.markdown(
            f'<div class="status-strip">'
            f'<span class="status-strip-item"><span class="status-strip-label">全エピソード:</span> <span class="status-strip-value">{total_eps} 件</span></span>'
            f'<span class="status-strip-item"><span class="status-strip-label">音声DL済:</span> <span class="status-strip-value">{audio_done_cnt} 件</span></span>'
            f'<span class="status-strip-item"><span class="status-strip-label">要約済:</span> <span class="status-strip-value">{summary_done_cnt} 件</span></span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # エピソード一覧表 (st.data_editor)
        edited_df = st.data_editor(
            df_episodes[["選択", "No", "公開日", "タイトル", "再生時間", "音声データ", "要約データ", "_idx"]],
            hide_index=True,
            disabled=["No", "公開日", "タイトル", "再生時間", "音声データ", "要約データ"],
            column_config={
                "選択": st.column_config.CheckboxColumn("選択", default=False, width="small"),
                "No": st.column_config.NumberColumn("No", width="small"),
                "公開日": st.column_config.TextColumn("公開日", width="small"),
                "タイトル": st.column_config.TextColumn("タイトル", width="large"),
                "再生時間": st.column_config.TextColumn("時間", width="small"),
                "音声データ": st.column_config.TextColumn("音声データ", width="small"),
                "要約データ": st.column_config.TextColumn("要約データ", width="small"),
                "_idx": None  # 非表示
            },
            use_container_width=True,
            key=f"ep_editor_{podcast_key}_{st.session_state[editor_ver_key]}"
        )

        # 現在選択されているインデックスを取得（手動編集時は入力DataFrameを書き戻さず編集状態を維持）
        selected_indices = edited_df[edited_df["選択"] == True]["_idx"].tolist()

        # 実行設定 & アクションバー
        st.markdown("---")
        st.markdown(f"#### ⚙️ 実行設定 & アクション （選択中: **{len(selected_indices)}** 件）")

        col_cfg1, col_cfg2 = st.columns([1, 1])
        with col_cfg1:
            tab1_dialogue_mode = st.radio(
                "出演者構成（話者分離設定）",
                ["👥 複数人対談（話者分離あり）", "🎙️ 単独出演（話者分離なし）"],
                index=1 if current_podcast_is_monologue else 0,
                horizontal=True,
                key=f"tab1_dialogue_mode_{podcast_key}",
                help="選択したエピソード群の出演者構成を指定します（初期値: この番組の標準設定）。個別回に合わせて変更可能です。"
            )
            tab1_is_monologue = tab1_dialogue_mode.startswith("🎙️")

        with col_cfg2:
            skip_already_processed = st.checkbox("要約済みのエピソードはスキップする", value=True, key="skip_done_unified")
            force_run = st.checkbox("差分チェックを無視して強制的に再処理", value=False, key="force_run_unified")

        col_act1, col_act2 = st.columns([1, 1])
        with col_act1:
            btn_audio_only = st.button(
                "📥 選択エピソードの音声をダウンロードのみ実行",
                key=f"btn_audio_only_{podcast_key}",
                disabled=len(selected_indices) == 0,
                use_container_width=True,
                help="音声ファイル（.mp3）のみを取得・保存します。Gemini API などの要約クォータを一切消費しません。"
            )
        with col_act2:
            btn_summarize = st.button(
                "🚀 選択エピソードの要約を実行",
                key=f"btn_summarize_{podcast_key}",
                type="primary",
                disabled=len(selected_indices) == 0,
                use_container_width=True,
                help="音声取得（既存があれば再利用）➔ 文字起こし ➔ 日英要約作成を順次実行します。"
            )

        # アクション 1: 音声ダウンロードのみ
        if btn_audio_only:
            with st.status(f"選択された {len(selected_indices)} 件の音声をダウンロード中...", expanded=True) as status:
                dl_count = 0
                reuse_count = 0
                for rank, s_idx in enumerate(selected_indices, start=1):
                    ep = episodes[s_idx]
                    t_title = ep.get("title") or "Untitled Episode"
                    t_media_url = ep.get("url") or ep.get("media_url") or ""
                    t_published = ep.get("published") or ""
                    t_guid = ep.get("uuid") or ep.get("id") or ""
                    st.write(f"[{rank}/{len(selected_indices)}] `{t_title}` を取得中...")
                    try:
                        audio_path, is_downloaded = download_episode_audio(
                            ep_title=t_title,
                            ep_media_url=t_media_url,
                            podcast_name=p_title,
                            ep_published=t_published,
                            ep_guid=t_guid
                        )
                        if is_downloaded:
                            st.write(f"  ✅ ダウンロード完了: `{audio_path.name}`")
                            dl_count += 1
                        else:
                            st.write(f"  📁 既存のローカル音声ファイルを使用: `{audio_path.name}`")
                            reuse_count += 1
                    except Exception as e:
                        st.error(f"  ❌ 取得失敗: {e}")
                status.update(label=f"🎉 音声ダウンロード完了！（新規保存: {dl_count} 件, 既存利用: {reuse_count} 件）", state="complete")
                st.toast(f"📥 音声保存完了: 新規 {dl_count} 件 / 既存 {reuse_count} 件", icon="✅")
                if dl_count > 0:
                    st.rerun()

        # アクション 2: 要約実行
        if btn_summarize:
            with st.status(f"選択された {len(selected_indices)} 件の要約処理を実行中...", expanded=True) as status:
                success_count = 0
                skip_count = 0
                error_count = 0
                last_result_summary = None

                for rank, s_idx in enumerate(selected_indices, start=1):
                    ep = episodes[s_idx]
                    t_title = ep.get("title") or "Untitled Episode"
                    t_media_url = ep.get("url") or ep.get("media_url") or ""
                    t_guid = ep.get("uuid") or ep.get("id") or ep.get("url") or ""
                    t_published = ep.get("published") or ""

                    # 処理済みチェック
                    is_done = is_episode_processed(t_guid, t_title, podcast_key, p_title, t_published)
                    if is_done and skip_already_processed and not force_run:
                        st.write(f"[{rank}/{len(selected_indices)}] ⏭️ `{t_title}`: 処理済みのためスキップ")
                        skip_count += 1
                        continue

                    st.write(f"[{rank}/{len(selected_indices)}] 🚀 **`{t_title}` の処理を開始...**")
                    try:
                        transcript, ja_sum, en_sum = execute_episode_pipeline(
                            ep_title=t_title,
                            ep_guid=t_guid,
                            ep_media_url=t_media_url,
                            model_size=whisper_model,
                            llm_prov=llm_provider,
                            podcast_key=podcast_key,
                            is_latest=(s_idx == 0),
                            asr_engine="gemini" if "Gemini" in asr_engine else ("haas" if "Haas" in asr_engine else "whisper"),
                            gemini_key=gemini_key_input,
                            gemini_model=gemini_asr_model,
                            podcast_name=p_title,
                            is_monologue=tab1_is_monologue,
                            ep_published=t_published,
                            podcast_language=current_podcast_language,
                            whisper_model_loader=get_cached_whisper_model,
                            haas_model_loader=load_haas_model,
                            reporter=StreamlitReporter(),
                        )
                        success_count += 1
                        safe_title = sanitize_filename(t_title)
                        ymd = format_date_ymd(t_published)
                        output_base = f"{ymd}_{safe_title}" if ymd else f"{t_guid}_{safe_title}"
                        last_result_summary = {
                            "title": t_title,
                            "ja": ja_sum,
                            "en": en_sum,
                            "transcript": transcript,
                            "base_name": output_base,
                            "podcast_name": p_title
                        }
                    except Exception as e:
                        st.session_state["pipeline_errors"].append({
                            "title": t_title,
                            "message": str(e),
                            "traceback": traceback.format_exc(),
                        })
                        error_count += 1
                        st.error(f"❌ エピソード「{t_title}」の処理中にエラーが発生しました: {e}")

                status_state = "error" if (error_count > 0 and success_count == 0) else "complete"
                status.update(label=f"🎉 要約処理完了！（成功: {success_count} 件, スキップ: {skip_count} 件, エラー: {error_count} 件）", state=status_state)
                if last_result_summary:
                    st.session_state["last_result"] = last_result_summary
                if success_count > 0:
                    st.balloons()
                    st.rerun()

        # 直前の要約結果表示（単一エピソード処理後または選択時）
        result_data = st.session_state.get("last_result")
        if result_data:
            st.markdown("---")
            st.subheader(f"📄 処理結果: {normalize_text(result_data['title'], single_line=True)}")

            res_tab1, res_tab2, res_tab3, res_tab4 = st.tabs(["🇯🇵 日本語要約", "🇬🇧 英語要約", "📝 全文文字起こし", "🎧 音声 (MP3)"])
            with res_tab1:
                st.download_button(
                    "📥 日本語要約 (.md) をダウンロード",
                    data=result_data["ja"],
                    file_name=f"{result_data['base_name']}.summary.ja.md",
                    mime="text/markdown",
                    key="res_dl_ja"
                )
                st.markdown(result_data["ja"])

            with res_tab2:
                if result_data.get("en"):
                    st.download_button(
                        "📥 英語要約 (.md) をダウンロード",
                        data=result_data["en"],
                        file_name=f"{result_data['base_name']}.summary.en.md",
                        mime="text/markdown",
                        key="res_dl_en"
                    )
                    st.markdown(result_data["en"])
                else:
                    st.info("💡 日本語ポッドキャストのため、英語サマリの作成はスキップされました（日本語要約のみ生成）。")

            with res_tab3:
                st.download_button(
                    "📥 文字起こしテキスト (.txt) をダウンロード",
                    data=result_data["transcript"],
                    file_name=f"{result_data['base_name']}.txt",
                    mime="text/plain",
                    key="res_dl_txt"
                )
                st.text_area("文字起こし本文", value=result_data["transcript"], height=400, key="res_transcript_area")

            with res_tab4:
                p_name = result_data.get("podcast_name", "")
                af = find_output_file(result_data["base_name"], ".mp3", p_name)
                if af and af.exists():
                    st.audio(str(af))
                    size_mb = af.stat().st_size / (1024 * 1024)
                    st.caption(f"ローカル保存先: `{af}` ({size_mb:.1f} MB)")
                    if st.checkbox("📥 MP3 ダウンロード用にファイルを読み込む", value=False, key=f"res_mp3_load_{af.name}"):
                        st.download_button(
                            "📥 音声ファイル (.mp3) をダウンロード",
                            data=af.read_bytes(),
                            file_name=af.name,
                            mime="audio/mpeg",
                            key="res_dl_mp3",
                        )
                else:
                    st.caption("ローカル音声ファイルがありません")

# ==========================================
# タブ 2: 📄 テキストファイル要約
# ==========================================
with tab2:
    st.subheader("既存の文字起こしテキストから要約")
    uploaded_file = st.file_uploader("文字起こしテキストファイル (.txt) をアップロード", type=["txt"])
    text_direct = st.text_area("またはテキストを直接貼り付け", height=200)

    if st.button("📝 テキストを要約", key="txt_btn", type="primary"):
        target_text = ""
        base_name = "custom_transcript"
        if uploaded_file:
            target_text = uploaded_file.read().decode("utf-8", errors="ignore")
            base_name = Path(uploaded_file.name).stem
        elif text_direct.strip():
            target_text = text_direct.strip()

        if not target_text:
            st.warning("テキストファイルまたはテキスト本文を入力してください。")
        else:
            with st.spinner("要約を生成中..."):
                ja_sum = generate_japanese_summary(target_text, "en", llm_provider=llm_provider)
                en_sum = generate_english_summary(target_text, "en", llm_provider=llm_provider)

                text_summary_dir = get_podcast_output_dir("テキスト要約")
                (text_summary_dir / f"{base_name}.summary.ja.md").write_text(ja_sum, encoding="utf-8")
                (text_summary_dir / f"{base_name}.summary.en.md").write_text(en_sum, encoding="utf-8")

                st.success("✅ 要約が生成されました！")
                col_ja, col_en = st.columns(2)
                with col_ja:
                    st.markdown("### 🇯🇵 日本語要約")
                    st.markdown(ja_sum)
                with col_en:
                    st.markdown("### 🇬🇧 英語要約")
                    st.markdown(en_sum)


# ==========================================
# タブ 3: 📚 要約アーカイブ閲覧
# ==========================================
with tab3:
    st.subheader("📚 保存済みアーカイブ")
    all_files = [f for f in OUTPUT_DIR.rglob("*") if f.is_file()]

    if not all_files:
        st.info("まだ Output フォルダに出力ファイルがありません。")
    else:
        grouped_records = {}
        for f in all_files:
            name = f.name
            rel_dir = f.parent.relative_to(OUTPUT_DIR)
            category = str(rel_dir).replace("\\", "/") if str(rel_dir) != "." else "（未分類）"

            parsed = _split_output_suffix(name)
            if not parsed:
                continue
            base, _ = parsed
            canon_base = canonical_filename_key(base)
            rec = grouped_records.setdefault((category, canon_base), {})
            rec.setdefault("display_base", normalize_text(base, single_line=True))

            if name.endswith(".summary.ja.md"):
                rec["ja"] = f
            elif name.endswith(".summary.ja.txt"):
                rec.setdefault("ja", f)
            elif name.endswith(".summary.en.md"):
                rec["en"] = f
            elif name.endswith(".summary.en.txt"):
                rec.setdefault("en", f)
            elif name.endswith(".txt"):
                rec["txt"] = f
            elif name.endswith(".mp3"):
                rec["mp3"] = f

        # ポッドキャスト番組一覧で絞り込み
        all_categories = sorted(list({k[0] for k in grouped_records.keys()}))
        filter_options = ["すべて表示"] + all_categories
        col_cat_filter, col_srch = st.columns([1, 2])
        with col_cat_filter:
            selected_cat = st.selectbox("🎙️ ポッドキャストで絞り込み", filter_options, index=0)

        # 候補一覧の生成
        items = []
        for (cat, canon_base), rec in grouped_records.items():
            if selected_cat != "すべて表示" and cat != selected_cat:
                continue
            display_base = rec.get("display_base") or canon_base
            display_label = f"[{cat}] {display_base}" if selected_cat == "すべて表示" else display_base
            items.append((display_label, cat, display_base, rec))

        items.sort(key=lambda x: x[0], reverse=True)

        with col_srch:
            search_query = st.text_input("🔍 アーカイブを検索（タイトルやGUID、キーワード）", "")
        if search_query.strip():
            q_norm = normalize_text(search_query, single_line=True).lower()
            items = [it for it in items if q_norm in normalize_text(it[0], single_line=True).lower()]

        if not items:
            st.info("検索条件に一致するアーカイブが見つかりませんでした。")
        else:
            choice_labels = [it[0] for it in items]
            selected_choice = st.selectbox("表示するアーカイブを選択", choice_labels)
            matched_item = next((it for it in items if it[0] == selected_choice), None)

            if matched_item:
                display_label, cat, selected_base, rec = matched_item
                st.markdown(f"#### 📂 {selected_base}  `({cat})`")

                arc_tab1, arc_tab2, arc_tab3, arc_tab4 = st.tabs(["🇯🇵 日本語要約", "🇬🇧 英語要約", "📝 文字起こし全文", "🎧 音声 (MP3)"])
                with arc_tab1:
                    if "ja" in rec:
                        ja_c = rec["ja"].read_text(encoding="utf-8", errors="ignore")
                        st.download_button("📥 日本語要約 (.md) をダウンロード", ja_c, file_name=rec["ja"].name, mime="text/markdown", key="arc_dl_ja")
                        st.markdown(ja_c)
                    else:
                        st.caption("日本語要約ファイルがありません")

                with arc_tab2:
                    if "en" in rec:
                        en_c = rec["en"].read_text(encoding="utf-8", errors="ignore")
                        st.download_button("📥 英語要約 (.md) をダウンロード", en_c, file_name=rec["en"].name, mime="text/markdown", key="arc_dl_en")
                        st.markdown(en_c)
                    else:
                        st.caption("英語要約ファイルがありません")

                with arc_tab3:
                    if "txt" in rec:
                        txt_c = rec["txt"].read_text(encoding="utf-8", errors="ignore")
                        st.download_button("📥 文字起こしテキストをダウンロード", txt_c, file_name=rec["txt"].name, mime="text/plain", key="arc_dl_txt")
                        st.text_area("全文テキスト", txt_c, height=450, key="arc_transcript_area")
                    else:
                        st.caption("文字起こしファイルがありません")

                with arc_tab4:
                    if "mp3" in rec:
                        mp3_f = rec["mp3"]
                        st.audio(str(mp3_f))
                        size_mb = mp3_f.stat().st_size / (1024 * 1024)
                        st.caption(f"ローカル保存先: `{mp3_f}` ({size_mb:.1f} MB)")
                        if st.checkbox("📥 MP3 ダウンロード用にファイルを読み込む", value=False, key=f"arc_mp3_load_{mp3_f.name}"):
                            st.download_button(
                                "📥 音声ファイル (.mp3) をダウンロード",
                                data=mp3_f.read_bytes(),
                                file_name=mp3_f.name,
                                mime="audio/mpeg",
                                key="arc_dl_mp3",
                            )
                    else:
                        st.caption("ローカル音声ファイルがありません")

