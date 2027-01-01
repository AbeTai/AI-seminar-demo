# RAG Demo

RAG（検索拡張生成）の流れを、初心者向けに 1 ステップずつ画面で見せる Streamlit デモです。

1. 文書の読み込み
2. チャンク分割
3. 埋め込み（ベクトルの中身も表示）
4. 質問とチャンクの内積による類似度計算
5. 上位チャンクの検索
6. プロンプトの組み立てと回答生成

## 使い方

[uv](https://docs.astral.sh/uv/) が必要です。

```bash
uv sync
export GEMINI_API_KEY=...   # .env に書いても可
uv run streamlit run streamlit_app.py
```

サイドバーの Mode を `Extractive` にすると、回答生成に Gemini を使いません。

## 設定

モデル名やチャンクサイズの既定値は [rag_demo/config.py](rag_demo/config.py) にまとめています。

| 項目 | 既定値 |
|---|---|
| 埋め込み | [`hotchpotch/static-embedding-japanese`](https://huggingface.co/hotchpotch/static-embedding-japanese)（初回にダウンロード、CPU で動作） |
| 回答生成 | `gemini-2.5-flash` |

## Streamlit Community Cloud

エントリポイントに `streamlit_app.py` を指定し、`GEMINI_API_KEY` を Secrets に登録します。
