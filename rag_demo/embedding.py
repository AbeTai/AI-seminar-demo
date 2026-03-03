from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[一-龠々ーぁ-んァ-ヶ]|\S")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def build_vocab(texts: List[str]) -> Dict[str, int]:
    vocab: Dict[str, int] = {}
    for t in texts:
        for tok in tokenize(t):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def bow_vector(text: str, vocab: Dict[str, int]) -> np.ndarray:
    vec = np.zeros(len(vocab), dtype=np.float32)
    toks = tokenize(text)
    for tok in toks:
        idx = vocab.get(tok)
        if idx is not None:
            vec[idx] += 1.0
    if len(toks) > 0:
        vec /= float(len(toks))  # normalize by length (TF)
    return vec


def idf_vector(texts: List[str], vocab: Dict[str, int]) -> np.ndarray:
    N = len(texts)
    df = np.zeros(len(vocab), dtype=np.float32)
    for t in texts:
        seen = set()
        for tok in set(tokenize(t)):
            idx = vocab.get(tok)
            if idx is not None and idx not in seen:
                df[idx] += 1
                seen.add(idx)
    # Smooth IDF
    idf = np.array([math.log((N + 1) / (df_i + 1)) + 1.0 for df_i in df], dtype=np.float32)
    return idf


def tfidf_vector(text: str, vocab: Dict[str, int], idf: np.ndarray) -> np.ndarray:
    tf = bow_vector(text, vocab)  # already normalized tf
    return tf * idf


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    if n == 0:
        return vec
    return vec / n


@dataclass
class EmbeddingResult:
    vectors: List[np.ndarray]
    vocab: Dict[str, int]
    idf: np.ndarray | None


def embed_texts_local(
    texts: List[str],
    backend: str = "TF-IDF",
    normalize: bool = True,
) -> EmbeddingResult:
    backend = (backend or "TF-IDF").upper()
    vocab = build_vocab(texts)
    idf = idf_vector(texts, vocab) if backend == "TF-IDF" else None
    vectors: List[np.ndarray] = []
    for t in texts:
        if backend == "COUNT":
            v = bow_vector(t, vocab)
        else:  # TF-IDF default
            v = tfidf_vector(t, vocab, idf=idf if idf is not None else np.ones(len(vocab)))
        if normalize:
            v = l2_normalize(v)
        vectors.append(v)
    return EmbeddingResult(vectors=vectors, vocab=vocab, idf=idf)


# Optional OpenAI embeddings (used only if API key present and requested)
def embed_texts_openai(texts: List[str], model: str, normalize: bool = True) -> List[np.ndarray]:
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")
    client = OpenAI(api_key=api_key)
    resp = client.embeddings.create(model=model, input=texts)
    out: List[np.ndarray] = []
    for item in resp.data:
        v = np.array(item.embedding, dtype=np.float32)
        if normalize:
            v = l2_normalize(v)
        out.append(v)
    return out


# Generic HF encoder (e.g., Ruri): mean-pool last_hidden_state with attention mask
def embed_texts_hf_mean_pool(
    texts: List[str],
    tokenizer,
    model,
    *,
    max_length: int = 512,
    device: Optional[str] = None,
    normalize: bool = True,
) -> List[np.ndarray]:
    import torch

    if device is None:
        device = "cpu"
    model.to(device)
    model.eval()
    out_vecs: List[np.ndarray] = []
    # Simple batching to avoid OOM
    batch_size = 8
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            toks = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            toks = {k: v.to(device) for k, v in toks.items()}
            outputs = model(**toks)
            token_embeds = outputs.last_hidden_state  # (B, T, H)
            mask = toks.get("attention_mask", torch.ones(token_embeds.size()[:2], device=device))
            mask = mask.unsqueeze(-1)  # (B, T, 1)
            summed = (token_embeds * mask).sum(dim=1)  # (B, H)
            counts = mask.sum(dim=1).clamp(min=1e-6)
            mean_pooled = summed / counts  # (B, H)
            for row in mean_pooled:
                v = row.detach().cpu().float().numpy()
                if normalize:
                    v = l2_normalize(v)
                out_vecs.append(v)
    return out_vecs


def embed_texts_local_with_vocab(
    texts: List[str],
    backend: str,
    vocab: Dict[str, int],
    idf: Optional[np.ndarray],
    normalize: bool = True,
) -> List[np.ndarray]:
    backend = (backend or "TF-IDF").upper()
    out: List[np.ndarray] = []
    for t in texts:
        if backend == "COUNT":
            v = bow_vector(t, vocab)
        else:
            v = tfidf_vector(t, vocab, idf=idf if idf is not None else np.ones(len(vocab), dtype=np.float32))
        if normalize:
            v = l2_normalize(v)
        out.append(v)
    return out
