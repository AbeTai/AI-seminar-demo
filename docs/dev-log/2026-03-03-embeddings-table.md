# 2026-03-03 追加: Embeddingsテーブル表示

## 目的
- 「Compute embeddings」ボタン押下後に、チャンクごとのベクトルを確認できるよう、`id | content | embedding(vector)` のテーブルを表示。

## 変更点
- `streamlit_app.py` Step 2末尾:
  - `st.session_state.chunk_vecs` が存在する場合に、`chunk_texts` と合わせて DataFrame を構築し、`st.dataframe` で表示。
  - SentenceTransformersの戻り値（`np.ndarray`）と従来の`List[np.ndarray]`の両方に対応。

## 備考
- `embedding(vector)` は `np.array2string(..., precision=3)` で表示。長いベクトルは省略表示される場合あり。
