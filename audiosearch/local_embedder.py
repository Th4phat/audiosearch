"""Local text embedding using sentence-transformers (multilingual).

Much simpler than sentrysearch's Qwen3-VL embedder since we only need
text-to-text embedding, not vision-language.
"""

import os
import sys
import time

from .base_embedder import BaseEmbedder


class LocalModelError(RuntimeError):
    """Raised when the local model fails to load or run."""


MODEL_ALIASES: dict[str, str] = {
    "multilingual-minilm": "paraphrase-multilingual-MiniLM-L12-v2",
    "bge-m3": "BAAI/bge-m3",
}

_REVERSE_ALIASES: dict[str, str] = {v: k for k, v in MODEL_ALIASES.items()}

_MODEL_DIMS: dict[str, int] = {
    "multilingual-minilm": 384,
    "bge-m3": 1024,
}


def normalize_model_key(model: str) -> str:
    """Return canonical short key for a model (used in collection names)."""
    if model in MODEL_ALIASES:
        return model
    if model in _REVERSE_ALIASES:
        return _REVERSE_ALIASES[model]
    return model.replace("/", "_").replace("-", "_").lower()


def detect_default_model() -> str:
    """Pick the best default local model based on available hardware."""
    try:
        import torch

        if torch.cuda.is_available():
            return "bge-m3"
    except ImportError:
        pass
    return "multilingual-minilm"


class LocalEmbedder(BaseEmbedder):
    """sentence-transformers backend for text embedding."""

    def __init__(
        self, model_name: str = "multilingual-minilm", dimensions: int | None = None
    ):
        self._model_name = MODEL_ALIASES.get(model_name, model_name)
        short_key = _REVERSE_ALIASES.get(self._model_name, model_name)
        self._dimensions = dimensions or _MODEL_DIMS.get(short_key, 384)
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise LocalModelError(
                f"Missing dependencies for local backend: {e}\n\n"
                "Install with: uv sync --extra local"
            ) from e

        try:
            is_cached = False
            try:
                from huggingface_hub import try_to_load_from_cache

                cached = try_to_load_from_cache(self._model_name, "config.json")
                is_cached = (
                    cached is not None
                    and not isinstance(cached, str)
                    or (isinstance(cached, str) and os.path.exists(cached))
                )
            except Exception:
                pass

            if is_cached:
                print(f"Loading {self._model_name}...", file=sys.stderr)
            else:
                print(
                    f"Downloading {self._model_name} (this only happens once)...",
                    file=sys.stderr,
                )

            self._model = SentenceTransformer(self._model_name)
            print(f"Model loaded", file=sys.stderr)
        except Exception as e:
            raise LocalModelError(f"Failed to load {self._model_name}: {e}") from e

    def embed_text(self, text: str, verbose: bool = False) -> list[float]:
        self._load_model()
        t0 = time.monotonic()
        embedding = self._model.encode(text, normalize_embeddings=True)
        result = embedding.tolist()[: self._dimensions]
        elapsed = time.monotonic() - t0

        if verbose:
            print(
                f"    [verbose] dims={len(result)}, "
                f"text_len={len(text)}, "
                f"inference_time={elapsed:.2f}s",
                file=sys.stderr,
            )

        return result

    def embed_batch(self, texts: list[str], verbose: bool = False) -> list[list[float]]:
        self._load_model()
        t0 = time.monotonic()
        embeddings = self._model.encode(texts, normalize_embeddings=True, batch_size=32)
        elapsed = time.monotonic() - t0

        if verbose:
            print(
                f"    [verbose] batch: {len(texts)} texts, "
                f"inference_time={elapsed:.2f}s ({elapsed / len(texts):.2f}s/text)",
                file=sys.stderr,
            )

        return [emb.tolist()[: self._dimensions] for emb in embeddings]

    def embed_query(self, query_text: str, verbose: bool = False) -> list[float]:
        return self.embed_text(query_text, verbose=verbose)

    def dimensions(self) -> int:
        return self._dimensions
