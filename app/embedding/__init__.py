"""Embedding abstractions and SentenceTransformer implementation."""

from .base import BaseEmbedder
from .sentence_transformer import SentenceTransformerEmbedder, l2_normalize

__all__ = [
    "BaseEmbedder",
    "SentenceTransformerEmbedder",
    "l2_normalize",
]
