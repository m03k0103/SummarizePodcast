# Podcast AI Summarizer Agent Development Guidelines (AGENTS.md)

本ドキュメントは、Podcast AI Summarizer リポジトリにおいて作業を行うすべての AI Agent（ペアプログラミングアシスタント）に対する必須の行動規範および本リポジトリ固有の開発運用ルールを定めたものです。

> [!IMPORTANT]
> **共通行動規範・開発運用ルールの遵守**:
> コミュニケーション規範、Windows文字コード、**Implementation Plan の事前承認**、**コマンドの自律実行**、**Git ブランチ運用・即時リモート push**、**Drops.md の標準4大構成・最新化タイミング**、**データ修正時の2大責務（再発防止ガード＋横展開確認）**、**客観的表現の徹底** 等の共通規範は、すべて [`GLOBAL_RULES.md`](file:///C:/Users/m03k0/.gemini/antigravity/rules/GLOBAL_RULES.md) に定義されています。エージェントはこれらを完全に遵守してください。

---

## 1. 文字起こしおよび要約パイプラインの運用原則

1. **文字起こしエンジンの標準・優先設定**
   - デフォルトの文字起こしエンジンは **Gemini（マルチモーダル音声直接入力 / 話者分離対応）** とする。
   - モデルは優先順位に従い **`gemini-transcribe-1`（Gemini Transcribe 1）を第一選択** とし、レート制限・エラー時のフォールバック順序は `gemini-transcribe-1` ➔ `gemini-3.8-flash` ➔ `gemini-3.6-flash` ➔ `gemini-3.5-transcribe`（50分未満ファイル限定） ➔ `gemini-3.5-flash-lite` ➔ `gemini-3.1-flash-lite` とする。
   - `gemini-3.5-flash` は非推奨（内部で `gemini-3.6-flash` に自動転送）のため、選択肢およびフォールバックリストから除外する。
   - モデル別の音声チャンク分割ポリシーとして、一人語り時は `gemini-transcribe-1` が分割なし、`gemini-3.5-transcribe` が 45分、`gemini-3.6-flash` 等の汎用モデルは 25分（フォールバック時の自動再分割ガード付き）、複数人対談時は `gemini-transcribe-1` が 14分、その他モデルは 15分を基準とする。
   - ローカル実行時は Whisper（tiny, base, small, medium, large）を使用し、FFmpeg のパス解決を確実に行うこと。

2. **音声ファイル（MP3）の永続保持原則**
   - ダウンロードした音声ファイル（`.mp3`）は、文字起こし完了後も削除せず `Output/` フォルダ内に永続保持すること（ストレージ解放のための即時削除を行わない）。

3. **話者分離と出力品質の保護原則**
   - 長尺の対談ポッドキャストにおいて、直前の話者ラベルの慣性に引きずられて一方の話者（例: `[話者2]`）のみが出力され続ける「話者膠着」を防止すること。
   - 同一フレーズの反復ループ（デジェネレーション）を防止するため、`temperature: 0.2` 設定および正規表現によるループ検知ガードを維持すること。

4. **出力ファイルおよび要約フォーマット規約**
   - 1エピソードにつき、以下のファイルセットを `Output/` 配下に生成・保存すること：
     - `{YYYYMMDD}_{タイトル}.mp3`: 音声バイナリ
     - `{YYYYMMDD}_{タイトル}.txt`: 全文文字起こしテキスト（全モデル共通の統一スタイル：対談 `[MM:SS] [話者X (名前)]: 発言内容` / 一人語り `[MM:SS] 発言内容`、各ブロック間空行1行 `\n\n`）
     - `{YYYYMMDD}_{タイトル}.summary.ja.md`: 日本語要約（概要・主要ポイント・結論）
     - `{YYYYMMDD}_{タイトル}.summary.en.md`: 英語要約（※日本語ポッドキャストでは作成不要・スキップ。英語等の外国語ポッドキャストでのみ生成）

---

## 2. 改善ロードマップ管理（Drops.md）の運用

1. **Drops.md の標準4大構成の維持**
   - `Drops.md` は以下の4大構成を厳格に維持すること：
     1. **今後の改善・開発構想（Tracks ロードマップ）**
     2. **各Trackの詳細**
     3. **実装済 Drop一覧**
     4. **アーカイブ：実装済み一覧（詳細）**
2. **最新化タイミング**
   - Implementation Plan 作成・実装着手時に対象 Track の着手状態を反映し、main マージ時に成果数値を反映して最新化すること。

---

## 3. コードグラフ（SpannerCG）の活用規約

1. **`spannercg_explore` の優先利用**
   - `spannercg.json` の `repoId` は `m03k0103/SummarizePodcast`。
   - コード探索・依存影響確認・編集前調査では、ファイル検索や全文読み込みを繰り返す前に MCP ツール `spannercg_explore` を優先利用すること。
   - 呼び出し時は `projectPath: "D:\\dev\\SummarizePodcast"` または `repo: "m03k0103/SummarizePodcast"` を指定し、**英語のシンボル名またはファイル名** をクエリに含めること（例: `execute_episode_pipeline transcribe_audio_with_gemini gemini_asr.py`）。

2. **インデックスの同期**
   - ファイル追加・移動・削除、または大幅なリファクタリングを行った後は `spannercg sync` を実行し、ローカルおよび共有 Spanner Omni のコードグラフを最新化すること。

3. **共有 `spannercg-omni` コンテナの保護と復旧**
   - WSL2 `Ubuntu` 上の共有コンテナ `spannercg-omni`（`localhost:15000`）は他プロジェクトと共用しているため、停止・削除・再作成を行わないこと。
   - `spannercg` コマンドが `ECONNREFUSED` で失敗した場合はコンテナを再作成せず、WSL2 のアイドル停止を解除する復旧コマンドを実行してから再確認すること：
     ```powershell
     Start-Process wsl -ArgumentList "-d Ubuntu -- sleep infinity" -WindowStyle Hidden
     ```
