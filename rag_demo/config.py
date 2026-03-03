from dataclasses import dataclass


@dataclass
class UIConfig:
    app_title: str = "RAG Demo: Chunking → Embedding → Similarity → Answer"
    description: str = (
        "初心者向けにRAGの流れを可視化するデモ。左のサイドバーで設定、画面で手順を順に実行。"
    )
    default_top_k: int = 3
    max_preview_chars: int = 120
    debug_show_vector_dims: int = 16  # show first N dims for brevity


@dataclass
class ChunkConfig:
    default_method: str = "sentences"  # choices: sentences, words, characters
    default_size: int = 120
    default_overlap: int = 20


@dataclass
class EmbedConfig:
    default_backend: str = "Static JA (HF)"  # choices: Static JA (HF), Count, TF-IDF, OpenAI
    normalize: bool = True  # L2 normalize vectors (dot = cosine)
    openai_embedding_model: str = "text-embedding-3-small"
    hf_model_name: str = "hotchpotch/static-embedding-japanese"
    hf_max_length: int = 512


@dataclass
class RetrievalConfig:
    top_k: int = 3


@dataclass
class AnswerConfig:
    mode: str = "Gemini"  # choices: Extractive, Gemini
    gemini_model: str = "gemini-2.5-flash"
    system_prompt: str = (
        ""
    )
    user_prompt_template: str = (
        "Answer the question using ONLY the context.\n\n"
        "Context:\n{context}\n\nQuestion:\n{question}"
    )


ui = UIConfig()
chunking = ChunkConfig()
embedding = EmbedConfig()
retrieval = RetrievalConfig()
answering = AnswerConfig()
