"""Embedder factory -- selects and caches the active backend.

Provides backward-compatible top-level functions (embed_text,
embed_query) that delegate to whichever backend is currently active.
"""

from .base_embedder import BaseEmbedder
from .gemini_embedder import GeminiAPIKeyError, GeminiQuotaError  # noqa: F401

_current_embedder: BaseEmbedder | None = None


def get_embedder(backend: str = "gemini", **kwargs) -> BaseEmbedder:
    """Factory to get or create the active embedder."""
    global _current_embedder
    if _current_embedder is None:
        if backend == "gemini":
            from .gemini_embedder import GeminiEmbedder

            _current_embedder = GeminiEmbedder()
        elif backend == "local":
            from .local_embedder import LocalEmbedder

            model = kwargs.get("model", "multilingual-minilm")
            dims = kwargs.get("dimensions")
            _current_embedder = LocalEmbedder(model_name=model, dimensions=dims)
        else:
            raise ValueError(f"Unknown backend: {backend}")
    return _current_embedder


def reset_embedder():
    """Reset the cached embedder (for switching backends)."""
    global _current_embedder
    _current_embedder = None


# Convenience functions
def embed_text(text: str, verbose: bool = False) -> list[float]:
    return get_embedder().embed_text(text, verbose=verbose)


def embed_query(query_text: str, verbose: bool = False) -> list[float]:
    return get_embedder().embed_query(query_text, verbose=verbose)
