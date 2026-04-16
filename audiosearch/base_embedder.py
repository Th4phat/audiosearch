"""Abstract base class for text embedding backends."""

from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    @abstractmethod
    def embed_text(self, text: str, verbose: bool = False) -> list[float]:
        """Embed a text string (e.g., a transcript)."""
        ...

    def embed_batch(self, texts: list[str], verbose: bool = False) -> list[list[float]]:
        """Embed multiple texts. Default implementation calls embed_text for each.
        
        Subclasses can override for true batch API support.
        """
        return [self.embed_text(text, verbose=verbose) for text in texts]

    @abstractmethod
    def embed_query(self, query_text: str, verbose: bool = False) -> list[float]:
        """Embed a search query string."""
        ...

    @abstractmethod
    def dimensions(self) -> int:
        ...
