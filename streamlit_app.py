import os
from typing import List

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from rag_demo import __init__  # noqa: F401
from rag_demo.chunker import chunk_text
from rag_demo.config import answering, chunking, embedding, retrieval, ui
from rag_demo.embedding import (
    embed_texts_local,
    embed_texts_openai,
    embed_texts_hf_mean_pool,
    embed_texts_local_with_vocab,
    l2_normalize,
)
from rag_demo.logger import InMemoryLogger
from rag_demo.responder import (
    answer_extractive,
    answer_gemini_system_only,
    build_context,
)
from rag_demo.similarity import pairwise_query_similarities


st.set_page_config(page_title="RAG Demo", layout="wide")
load_dotenv()  # load .env (GEMINI_API_KEY)


@st.cache_resource(show_spinner=False)
def load_hf_encoder(model_name: str):
    from transformers import AutoTokenizer, AutoModel
    # Many Japanese models require sentencepiece; prefer slow tokenizer to avoid conversion
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    mdl = AutoModel.from_pretrained(model_name)
    return tok, mdl


@st.cache_resource(show_spinner=False)
def load_st_encoder(model_name: str):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device="cpu")
    return model


def ensure_state():
    s = st.session_state
    s.setdefault("chunks", None)
    s.setdefault("chunk_texts", None)
    s.setdefault("chunk_vecs", None)
    s.setdefault("emb_backend_used", None)
    s.setdefault("local_vocab", None)
    s.setdefault("local_idf", None)
    s.setdefault("query_vec", None)
    s.setdefault("sims", None)
    s.setdefault("retrieved", None)
    s.setdefault("context", None)
    s.setdefault("system_filled", None)
    s.setdefault("system_filled_baseline", None)
    s.setdefault("answer", None)


def main() -> None:
    log = InMemoryLogger()
    ensure_state()

    st.title(ui.app_title)
    st.caption(ui.description)

    with st.sidebar:
        st.header("Settings")

        st.subheader("1) Chunking")
        method = st.selectbox(
            "Method", ["sentences", "words", "characters"], index=["sentences", "words", "characters"].index(chunking.default_method)
        )
        chunk_size = st.slider("Chunk size", 20, 500, chunking.default_size, step=10)
        overlap = st.slider("Overlap", 0, 200, chunking.default_overlap, step=5)

        st.subheader("2) Embeddings")
        backend_options = ["Static JA (HF)", "TF-IDF", "Count", "OpenAI"]
        # ensure index even if default may not exist in list order
        default_idx = backend_options.index(embedding.default_backend) if embedding.default_backend in backend_options else 0
        backend = st.selectbox("Backend", backend_options, index=default_idx)
        normalize = st.checkbox("L2 normalize (dot = cosine)", value=embedding.normalize)
        openai_embed_model = st.text_input("OpenAI Embedding Model", value=embedding.openai_embedding_model)
        hf_model_name = st.text_input("HF Static Embedding Model", value=embedding.hf_model_name)
        hf_max_len = st.number_input("HF Max Length", min_value=64, max_value=4096, value=embedding.hf_max_length, step=64)

        st.subheader("3) Retrieval")
        top_k = st.slider("Top-K", 1, 10, retrieval.top_k, step=1)

        st.subheader("4) Answering")
        answer_mode = st.selectbox("Mode", ["Gemini", "Extractive"], index=["Gemini", "Extractive"].index(answering.mode))
        gemini_chat_model = st.text_input("Gemini Model", value=answering.gemini_model)
        # if os.environ.get("GEMINI_API_KEY"):
        #     st.caption("GEMINI_API_KEY loaded from .env")
        # else:
        #     st.warning("GEMINI_API_KEY is not set. Add it to your .env.")

        st.divider()
        st.info("各ステップは調整しながら実行できます。デバッグ出力は下部に表示。")

    st.subheader("Step 0. Load a document")
    sample_path = "samples/sample_ja_en.txt"
    sample_text = open(sample_path, "r", encoding="utf-8").read() if os.path.exists(sample_path) else ""
    pasted = st.text_area("Paste text (preferred)", value="", height=200, placeholder="ここに文章を貼り付けてください。空ならサンプルを使用します。")
    uploaded = st.file_uploader("Or upload a .txt/.md file (optional)", type=["txt", "md"], accept_multiple_files=False)
    if pasted.strip():
        text = pasted
        st.caption("Using pasted text")
    elif uploaded:
        text = uploaded.read().decode("utf-8", errors="ignore")
        st.caption("Using uploaded file")
    else:
        text = sample_text
        st.caption("Using sample text")

    st.subheader("Step 1. Chunking")
    col_run1, col_clear1 = st.columns([1,1])
    if col_run1.button("Run chunking"):
        if text.strip():
            chunks = chunk_text(text, method=method, size=chunk_size, overlap=overlap)
            st.session_state.chunks = chunks
            st.session_state.chunk_texts = [c.text for c in chunks]
            # reset downstream
            st.session_state.chunk_vecs = None
            st.session_state.local_vocab = None
            st.session_state.local_idf = None
            st.session_state.emb_backend_used = None
            st.session_state.query_vec = None
            st.session_state.sims = None
            st.session_state.retrieved = None
            st.session_state.context = None
            st.session_state.answer = None
            log.log(f"Chunked into {len(chunks)} chunks using method={method}, size={chunk_size}, overlap={overlap}")
        else:
            st.warning("Please provide some text to continue.")
    if st.session_state.chunks is not None:
        st.write(f"Chunk count: {len(st.session_state.chunks)}")
        df_chunks = pd.DataFrame({
            "id": [c.id for c in st.session_state.chunks],
            "preview": [c.text[: ui.max_preview_chars] + ("..." if len(c.text) > ui.max_preview_chars else "") for c in st.session_state.chunks],
        })
        st.dataframe(df_chunks, use_container_width=True, hide_index=True)

    st.subheader("Step 2. Embedding (vectorization)")
    if st.button("Compute embeddings"):
        if st.session_state.chunk_texts is None:
            st.warning("Please run chunking first.")
        else:
            chunk_texts = st.session_state.chunk_texts
            if backend == "OpenAI":
                try:
                    chunk_vecs = embed_texts_openai(chunk_texts, model=openai_embed_model, normalize=normalize)
                    st.session_state.emb_backend_used = "OpenAI"
                    st.session_state.chunk_vecs = chunk_vecs
                    st.session_state.local_vocab = None
                    st.session_state.local_idf = None
                    log.log(f"OpenAI embeddings computed with model={openai_embed_model}")
                except Exception as e:
                    st.warning(f"OpenAI embeddings unavailable: {e}\nFalling back to TF-IDF.")
                    res = embed_texts_local(chunk_texts, backend="TF-IDF", normalize=normalize)
                    st.session_state.emb_backend_used = "TF-IDF"
                    st.session_state.chunk_vecs = res.vectors
                    st.session_state.local_vocab = res.vocab
                    st.session_state.local_idf = res.idf
            elif backend == "Static JA (HF)":
                try:
                    # Prefer sentence-transformers interface if available
                    st_model = load_st_encoder(hf_model_name)
                    chunk_vecs = st_model.encode(
                        chunk_texts,
                        normalize_embeddings=normalize,
                        convert_to_numpy=True,
                        batch_size=8,
                    )
                    st.session_state.emb_backend_used = "Static JA (HF)"
                    st.session_state.chunk_vecs = chunk_vecs
                    st.session_state.local_vocab = None
                    st.session_state.local_idf = None
                    log.log(
                        f"HF embeddings (SentenceTransformers) computed: model={hf_model_name}, dims={len(chunk_vecs[0]) if len(chunk_vecs)>0 else 0}"
                    )
                except Exception as e:
                    try:
                        # Fallback to raw HF model with mean pooling
                        tok, mdl = load_hf_encoder(hf_model_name)
                        chunk_vecs = embed_texts_hf_mean_pool(
                            chunk_texts, tokenizer=tok, model=mdl, max_length=int(hf_max_len), device="cpu", normalize=normalize
                        )
                        st.session_state.emb_backend_used = "Static JA (HF)"
                        st.session_state.chunk_vecs = chunk_vecs
                        st.session_state.local_vocab = None
                        st.session_state.local_idf = None
                        log.log(
                            f"HF embeddings (mean pool) computed: model={hf_model_name}, dims={len(chunk_vecs[0]) if len(chunk_vecs)>0 else 0}"
                        )
                    except Exception as e2:
                        st.error(f"HF embeddings failed: {e2}\nFalling back to TF-IDF.")
                        res = embed_texts_local(chunk_texts, backend="TF-IDF", normalize=normalize)
                        st.session_state.emb_backend_used = "TF-IDF"
                        st.session_state.chunk_vecs = res.vectors
                        st.session_state.local_vocab = res.vocab
                        st.session_state.local_idf = res.idf
            else:
                res = embed_texts_local(chunk_texts, backend=backend, normalize=normalize)
                st.session_state.emb_backend_used = backend
                st.session_state.chunk_vecs = res.vectors
                st.session_state.local_vocab = res.vocab
                st.session_state.local_idf = res.idf
                log.log(f"Local embeddings computed: backend={backend}, dims={len(res.vocab)}")

            # reset downstream
            st.session_state.query_vec = None
            st.session_state.sims = None
            st.session_state.retrieved = None
            st.session_state.context = None
            st.session_state.answer = None

    if st.session_state.chunk_vecs is not None:
        if st.session_state.emb_backend_used in ("TF-IDF", "Count"):
            vocab = st.session_state.local_vocab
            st.write(f"Vector dimension: {len(vocab)} (vocabulary size)")
            with st.expander("Preview vectors (first few dims)"):
                for i, v in enumerate(st.session_state.chunk_vecs[: min(5, len(st.session_state.chunk_vecs))]):
                    st.write(
                        f"Chunk {i} vector (first {ui.debug_show_vector_dims} dims): {np.array2string(v[:ui.debug_show_vector_dims], precision=3)}"
                    )
        else:
            dim = 0
            try:
                if st.session_state.chunk_vecs is not None and len(st.session_state.chunk_vecs) > 0:
                    dim = len(st.session_state.chunk_vecs[0])
            except Exception:
                dim = 0
            st.write(f"Embedding dim: {dim}")

        # Show table: id | content | embedding(vector)
        try:
            texts = st.session_state.chunk_texts or []
            vecs = st.session_state.chunk_vecs
            if isinstance(vecs, np.ndarray):
                vec_list = [vecs[i] for i in range(vecs.shape[0])]
            else:
                vec_list = list(vecs)
            table_df = pd.DataFrame({
                "id": list(range(len(vec_list))),
                "content": [
                    texts[i] if i < len(texts) else "" for i in range(len(vec_list))
                ],
                "embedding(vector)": [
                    np.array2string(np.asarray(v), precision=3) for v in vec_list
                ],
            })
            st.dataframe(table_df, use_container_width=True, hide_index=True)
        except Exception as e:
            st.warning(f"Failed to render embeddings table: {e}")

    st.subheader("Step 3. Dot product similarity (query vs. chunks)")
    query = st.text_input("Enter your question (query)", value="What is RAG?")
    if st.button("Compute similarities"):
        if st.session_state.chunk_vecs is None:
            st.warning("Please compute embeddings first.")
        elif not query.strip():
            st.warning("Please enter a query.")
        else:
            try:
                backend_used = st.session_state.emb_backend_used
                if backend_used == "OpenAI":
                    qv = embed_texts_openai([query], model=openai_embed_model, normalize=normalize)[0]
                elif backend_used == "Static JA (HF)":
                    try:
                        st_model = load_st_encoder(hf_model_name)
                        qv = st_model.encode([query], normalize_embeddings=normalize, convert_to_numpy=True)[0]
                    except Exception:
                        tok, mdl = load_hf_encoder(hf_model_name)
                        qv = embed_texts_hf_mean_pool(
                            [query], tokenizer=tok, model=mdl, max_length=int(hf_max_len), device="cpu", normalize=normalize
                        )[0]
                else:
                    qv = embed_texts_local_with_vocab([query], backend=backend_used, vocab=st.session_state.local_vocab, idf=st.session_state.local_idf, normalize=normalize)[0]
                st.session_state.query_vec = qv
                st.session_state.sims = pairwise_query_similarities(qv, st.session_state.chunk_vecs)
            except Exception as e:
                st.error(f"Failed to compute similarities: {e}")
    if st.session_state.sims is not None:
        chunks = st.session_state.chunks or []
        sims = st.session_state.sims
        sim_df = pd.DataFrame({
            "chunk_id": [i for i, _ in sims],
            "similarity(dot)": [round(s, 4) for _, s in sims],
            "preview": [chunks[i].text[: ui.max_preview_chars] + ("..." if len(chunks[i].text) > ui.max_preview_chars else "") for i, _ in sims],
        })
        st.dataframe(sim_df, use_container_width=True, hide_index=True)
        st.caption("Note: with L2 normalization on, dot product ≈ cosine similarity.")

    st.subheader("Step 4. Retrieve top chunks")
    if st.button("Retrieve top-K"):
        if st.session_state.sims is None:
            st.warning("Please compute similarities first.")
        else:
            top = st.session_state.sims[:top_k]
            st.session_state.retrieved = top
    if st.session_state.retrieved is not None:
        chunks = st.session_state.chunks or []
        for rank, (i, s) in enumerate(st.session_state.retrieved, start=1):
            st.write(f"Top {rank} • chunk {i} • score={s:.4f}")
            st.info(chunks[i].text)

    st.subheader("Step 5. Build prompt and answer")
    col_build1, col_build2 = st.columns([1,1])
    if col_build1.button("Build (top-1) & answer"):
        if st.session_state.retrieved is None:
            st.warning("Please retrieve top-K first.")
        else:
            chunks = st.session_state.chunks or []
            # Use only top-1 chunk for prompt augmentation
            top1 = st.session_state.retrieved[:1]
            selected_texts = [chunks[i].text for i, _ in top1]
            context = build_context(selected_texts)
            st.session_state.context = context
            # Fill system prompt with context and user question
            system_filled = (
                f"{answering.system_prompt}\n\nContext:\n{context}\n\nQuestion:\n{query}"
            )
            st.session_state.system_filled = system_filled
            if answer_mode == "Gemini" and os.environ.get("GEMINI_API_KEY"):
                with st.spinner("Calling Gemini (with retrieval)..."):
                    try:
                        ans = answer_gemini_system_only(system_content=system_filled, model=gemini_chat_model)
                    except Exception as e:
                        st.error(f"Gemini call failed: {e}")
                        ans = ""
            else:
                ans = answer_extractive(query, selected_texts)
            st.session_state.answer = ans

    if col_build2.button("Answer without retrieval"):
        # Build prompt without any retrieved context
        system_filled_baseline = (
            f"{answering.system_prompt}\n\nContext:\n(none)\n\nQuestion:\n{query}"
        )
        st.session_state.system_filled_baseline = system_filled_baseline
        if answer_mode == "Gemini" and os.environ.get("GEMINI_API_KEY"):
            with st.spinner("Calling Gemini (no retrieval)..."):
                try:
                    ans_base = answer_gemini_system_only(system_content=system_filled_baseline, model=gemini_chat_model)
                except Exception as e:
                    st.error(f"Gemini call failed: {e}")
                    ans_base = ""
        else:
            # Extractive without retrieval is just echoing question (no context); keep simple
            ans_base = "(No retrieval) " + query
        # Keep both answers in state; don't override retrieval answer
        st.session_state.answer = st.session_state.answer or ""
        st.session_state.answer = st.session_state.answer
        st.session_state.answer_baseline = ans_base
    if st.session_state.system_filled is not None:
        st.text_area("Final system prompt (with retrieval: top-1)", value=st.session_state.system_filled, height=250)
    if st.session_state.system_filled_baseline is not None:
        st.text_area("Final system prompt (no retrieval)", value=st.session_state.system_filled_baseline, height=200)
    if st.session_state.context is not None and st.session_state.system_filled is None:
        # Fallback display if system_filled absent
        st.text_area("Context to feed LLM", value=st.session_state.context, height=250)
    if st.session_state.answer is not None:
        st.success("Answer (with retrieval)")
        st.write(st.session_state.answer)
    if getattr(st.session_state, "answer_baseline", None) is not None:
        st.success("Answer (no retrieval)")
        st.write(st.session_state.answer_baseline)

    st.divider()
    with st.expander("Debug logs"):
        st.code("\n".join(log.as_list()) or "(no logs yet)")


if __name__ == "__main__":
    main()
