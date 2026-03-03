# 2026-03-03 変更: LLM を Gemini に切替 + 非RAG生成の追加 + .env 対応

## 目的
- 回答LLMを OpenAI から Gemini に変更し、APIキーは `.env` (`GEMINI_API_KEY`) から自動読み込み。
- リトリーバルなしの生成（非RAGベースライン）も出力可能にする。

## 変更点
- 依存追加: `google-generativeai`, `python-dotenv`。
- `rag_demo/config.py`: `AnswerConfig` を `Gemini` デフォルト(`gemini-1.5-flash`)に更新。
- `rag_demo/responder.py`: `answer_gemini_system_only` を追加。
- `streamlit_app.py`:
  - `.env` を `load_dotenv()` で読み込み、`GEMINI_API_KEY` を使用。
  - Answering モード: `Gemini` または `Extractive`。
  - Step 5:
    - 「Build (top-1) & answer」: 取得チャンクの上位1件をコンテキストに挿入、最終システムプロンプトを表示し Gemini で回答。
    - 「Answer without retrieval」: 文脈なしの最終システムプロンプトを表示し、Geminiでベースライン回答も出力。
- `.env.example` を追加。

## 備考
- Streamlit Cloud にデプロイする際は Secrets/環境変数に `GEMINI_API_KEY` を設定。
