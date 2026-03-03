# 2026-03-03 初期実装: RAGデモ（Streamlit）

## 実装意図
- 初心者向けにRAGの基本フロー（チャンク→ベクトル化→類似度→上位取得→回答）を段階的に体験できるようにする。
- 依存を最小限にし、外部APIなしでも動作（ローカルBoW/TF-IDF）できるようにした。APIキーがあればOpenAIも選択可能。
- 設定・定数は`rag_demo/config.py`に集約。
- デバッグログは簡易的なメモリロガー（`rag_demo/logger.py`）でUI下部に表示。

## 追加/変更点
- `streamlit_app.py`: UI本体。手順0〜5を画面上で順次実行可能。
- `rag_demo/chunker.py`: 文章のチャンク分割（sentence/word/character + overlap）。
- `rag_demo/embedding.py`: ローカルBoW/TF-IDF実装、OpenAI埋め込みのオプション、L2正規化。
- `rag_demo/similarity.py`: 内積計算とクエリ対チャンクの一括類似度。
- `rag_demo/responder.py`: 上位チャンクからの文脈構築、抽出型/ OpenAIでの回答。
- `rag_demo/config.py`: UI/Chunk/Embedding/Retrieval/Answerの設定集約。
- `.streamlit/config.toml`: UIテーマとサーバ設定。
- `samples/sample_ja_en.txt`: デモ用のサンプル文書（JA/EN混在）。
- `pyproject.toml` / `requirements.txt`: 依存管理（uv / Streamlit Cloud向け）。

## 使い方（ローカル、uv）
1. `uv sync`
2. `uv run streamlit run streamlit_app.py`

## 使い方（Streamlit Cloud）
- リポジトリを指定し、エントリポイントを`streamlit_app.py`に設定。`requirements.txt`で依存が解決される。
- OpenAIを使う場合はシークレットに`OPENAI_API_KEY`を設定。

## 既知の制限 / 改善候補
- PDF等のリッチフォーマットは未対応（テキスト/MDのみ）。
- OpenAI Embeddings/Chatはオプション。キーがない場合は抽出型回答で代替。
- ベクトル表示は次元数が大きい場合に先頭N次元のみ表示。
- 将来的に可視化（2D投影）や、チャンクハイライト等のUI改善を検討可能。

