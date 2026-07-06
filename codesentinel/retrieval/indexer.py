"""
FAISS + BM25 index builder for CodeSentinel.

Embeds CodeChunks with SentenceTransformers, builds a FAISS IndexFlatIP
for dense retrieval, and a BM25Okapi index for sparse retrieval.
Both indices are persisted to FAISS_INDEX_PATH so they survive restarts.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from codesentinel.config import settings
from codesentinel.retrieval.parser import CodeChunk, parse_repository


# -- Lazy imports (heavy deps) -------------------------------------------------

def _get_faiss():
    import faiss  # noqa: PLC0415
    return faiss


def _get_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415
    return SentenceTransformer(model_name)


def _get_bm25():
    from rank_bm25 import BM25Okapi  # noqa: PLC0415
    return BM25Okapi


# -- Tokeniser for BM25 --------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokeniser for BM25."""
    import re
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text.lower())
    return tokens if tokens else ["<empty>"]


# -- Index container -----------------------------------------------------------

class CodeIndex:
    """
    Holds a FAISS dense index, a BM25 sparse index, and the underlying
    CodeChunk list so retriever.py can map scores back to chunks.
    """

    def __init__(
        self,
        chunks: list[CodeChunk],
        faiss_index,
        bm25_index,
        embeddings: np.ndarray,
    ) -> None:
        self.chunks = chunks
        self.faiss_index = faiss_index
        self.bm25_index = bm25_index
        self.embeddings = embeddings

    def __len__(self) -> int:
        return len(self.chunks)


# -- Build ---------------------------------------------------------------------

def build_index(repo_path: str | Path, save: bool = True) -> CodeIndex:
    """
    Parse *repo_path*, embed all chunks, build FAISS + BM25, and optionally
    persist to settings.FAISS_INDEX_PATH.

    Args:
        repo_path: Root directory of the cloned repository.
        save: Whether to persist the built index to disk.

    Returns:
        A CodeIndex ready for querying.
    """
    logger.info(f"Building index for repository: {repo_path}")

    # 1. Parse source files into chunks
    chunks = parse_repository(repo_path)
    if not chunks:
        raise ValueError(f"No parseable source files found in {repo_path}")

    logger.info(f"Embedding {len(chunks)} code chunks with '{settings.EMBEDDING_MODEL}'")

    # 2. Build embeddings
    model = _get_sentence_transformer(settings.EMBEDDING_MODEL)
    texts = [f"{c.chunk_type} {c.name}\n{c.code}" for c in chunks]
    embeddings: np.ndarray = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,  # required for IndexFlatIP cosine similarity
        convert_to_numpy=True,
    )
    embeddings = embeddings.astype(np.float32)

    # 3. Build FAISS index (inner-product = cosine similarity on normalised vecs)
    faiss = _get_faiss()
    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)
    logger.info(f"FAISS IndexFlatIP built: {faiss_index.ntotal} vectors, dim={dim}")

    # 4. Build BM25 index
    BM25Okapi = _get_bm25()
    tokenised = [_tokenize(t) for t in texts]
    bm25_index = BM25Okapi(tokenised)
    logger.info("BM25Okapi index built")

    index = CodeIndex(chunks, faiss_index, bm25_index, embeddings)

    if save:
        _save_index(index)

    return index


# -- Persistence ---------------------------------------------------------------

def _save_index(index: CodeIndex) -> None:
    """Persist CodeIndex to settings.FAISS_INDEX_PATH."""
    faiss = _get_faiss()
    save_dir = Path(settings.FAISS_INDEX_PATH)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save FAISS binary
    faiss.write_index(index.faiss_index, str(save_dir / "faiss.index"))

    # Save BM25 + chunks + embeddings via pickle
    with open(save_dir / "bm25.pkl", "wb") as f:
        pickle.dump(index.bm25_index, f)

    with open(save_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(
            [
                {
                    "chunk_id": c.chunk_id,
                    "file_path": c.file_path,
                    "language": c.language,
                    "chunk_type": c.chunk_type,
                    "name": c.name,
                    "code": c.code,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "metadata": c.metadata,
                }
                for c in index.chunks
            ],
            f,
            indent=2,
        )

    np.save(str(save_dir / "embeddings.npy"), index.embeddings)
    logger.info(f"Index saved to {save_dir}")


def load_index() -> CodeIndex:
    """
    Load a previously built CodeIndex from settings.FAISS_INDEX_PATH.

    Raises:
        FileNotFoundError: If the index directory or any required file is missing.
    """
    faiss = _get_faiss()
    save_dir = Path(settings.FAISS_INDEX_PATH)

    required = ["faiss.index", "bm25.pkl", "chunks.json", "embeddings.npy"]
    for fname in required:
        if not (save_dir / fname).exists():
            raise FileNotFoundError(
                f"Index file '{fname}' not found in {save_dir}. "
                "Run `build_index(repo_path)` first."
            )

    logger.info(f"Loading index from {save_dir}")

    faiss_index = faiss.read_index(str(save_dir / "faiss.index"))

    with open(save_dir / "bm25.pkl", "rb") as f:
        bm25_index = pickle.load(f)

    with open(save_dir / "chunks.json", "r", encoding="utf-8") as f:
        raw_chunks = json.load(f)

    chunks = [
        CodeChunk(
            chunk_id=c["chunk_id"],
            file_path=c["file_path"],
            language=c["language"],
            chunk_type=c["chunk_type"],
            name=c["name"],
            code=c["code"],
            start_line=c["start_line"],
            end_line=c["end_line"],
            metadata=c["metadata"],
        )
        for c in raw_chunks
    ]

    embeddings: np.ndarray = np.load(str(save_dir / "embeddings.npy"))

    logger.info(f"Index loaded: {len(chunks)} chunks")
    return CodeIndex(chunks, faiss_index, bm25_index, embeddings)


def get_or_build_index(repo_path: Optional[str | Path] = None) -> CodeIndex:
    """
    Return the cached index if it exists, otherwise build it from *repo_path*.

    This is the recommended entry point for agents that need an index.
    """
    try:
        return load_index()
    except FileNotFoundError:
        if repo_path is None:
            raise RuntimeError(
                "No index found and no repo_path provided to build one. "
                "Run `build_index(repo_path)` explicitly first."
            )
        logger.info("No existing index found -- building from repository.")
        return build_index(repo_path)
