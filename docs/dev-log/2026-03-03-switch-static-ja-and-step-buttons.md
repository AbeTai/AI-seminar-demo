# 2026-03-03 変更: Static Embedding Japanese への切替 & ステップ実行ボタン

## 目的
- Ruri ではなく `hotchpotch/static-embedding-japanese` を埋め込みに採用（CPUで動作）。
- 各ステップをユーザ任意のタイミングで実行できるように、ボタン駆動 + `st.session_state` で状態保持。

## 変更点
- `rag_demo/config.py`:
  - デフォルト埋め込みバックエンドを "Static JA (HF)" に設定。
  - `hf_model_name="hotchpotch/static-embedding-japanese"`, `hf_max_length` を追加。
- `rag_demo/embedding.py`:
  - 既存語彙/IDFで単発テキストをベクトル化する `embed_texts_local_with_vocab` を追加（Count/TF-IDFのクエリ埋め込み用）。
- `streamlit_app.py`:
  - `load_hf_encoder` に統一し、Static JA (HF) を利用。
  - ステップ1〜5（Chunking, Embedding, Similarity, Retrieval, Answer）をそれぞれボタンで実行。
  - `st.session_state` に chunks / vectors / vocab / idf / sims / retrieved / context / answer を保持して再実行で状態を維持。
  - 入力優先順位（ペースト > アップロード > サンプル）は維持。
- `README.md`:
  - デフォルト埋め込みモデルを Static JA (HF) に更新。

## 補足
- HFモデルは初回起動時にダウンロードされキャッシュ使用。
- 多くの日本語トークナイザは `sentencepiece` が必要。`use_fast=False` でロードし依存を追加。
- Count/TF-IDFではクエリは同一語彙/IDFでベクトル化するため、個別関数を用意して整合性を確保。
