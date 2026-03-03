# 2026-03-03 追加: Ruri (HF) 埋め込みバックエンド + 入力優先順位

## 目的
- 埋め込みモデルに CPU でも動作する軽量 Ruri (`cl-nagoya/ruri-v3-310m`) を採用。
- 文章入力は「ユーザのペースト > アップロード > サンプル」の優先順位で使用。

## 変更点
- 依存追加: `transformers`, `torch` を `pyproject.toml` / `requirements.txt` に追加。
- `rag_demo/config.py`: デフォルト埋め込みバックエンドを "Ruri (HF)" に、Ruri 設定を追加。
- `rag_demo/embedding.py`: HFモデルの平均プーリング埋め込み関数 `embed_texts_hf_mean_pool` を追加。
- `streamlit_app.py`:
  - サイドバーに "Ruri (HF)" を追加し、モデル名と max_length を設定可能に。
  - Ruri を選択時、`AutoTokenizer`/`AutoModel` を `@st.cache_resource` でロードし CPU で実行。
  - 文書入力ロジックを「ペースト > アップロード > サンプル」の順に変更し、画面にどれを使っているか表示。

## メモ
- Ruri推論は CPU 前提で `device="cpu"` 固定。必要なら GPU/MPS 検出へ拡張可。
- Streamlit Cloud での初回モデルダウンロードに時間がかかる場合あり（HFのキャッシュ使用）。
