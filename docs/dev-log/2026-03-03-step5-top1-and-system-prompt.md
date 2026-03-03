# 2026-03-03 変更: Step 5 で top-1 のみをシステムプロンプトに挿入 + 表示

## 目的
- ユーザ要望に合わせ、プロンプトに追加するチャンクは上位1件のみ。
- 「ユーザ入力 + 取得チャンク」をはめ込んだシステムプロンプトの最終形をUIで表示。

## 実装
- `streamlit_app.py` Step 5:
  - `st.session_state.retrieved[:1]` で top-1 のみ採用。
  - `system_filled = f"{answering.system_prompt}\n\nContext:\n{context}\n\nQuestion:\n{query}"` を構築して表示。
  - OpenAI 回答時は `answer_openai_system_only(system_filled, model)` を用い、システムメッセージに集約。
- `rag_demo/responder.py`:
  - `answer_openai_system_only` を追加（systemメッセージに最終プロンプト、userは最小プロンプト）。

## 備考
- これにより、UIに表示される「最終システムプロンプト」と実際に送信される内容が一致。
