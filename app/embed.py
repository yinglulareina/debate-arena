"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Text embedders. The real one wraps a sentence-transformers model. The hash
embedder needs no model download and is used for tests and for the sample
mode of the app.
"""

import hashlib
import math
import re


class SentenceEmbedder:
    """Dense embeddings from a sentence-transformers model."""

    def __init__(self, model_name, device=None):
        # Imported here so that tests do not need torch installed.
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)

    def embed(self, texts):
        vectors = self.model.encode(list(texts), batch_size=64,
                                    normalize_embeddings=True,
                                    show_progress_bar=False)
        return vectors.tolist()


class HashEmbedder:
    """
    Bag-of-words vectors built with the hashing trick.

    Each word is hashed to one of the dim positions. Texts that share words get
    a high cosine similarity, which is enough to test the retrieval code.
    """

    STOPWORDS = frozenset(
        "a an the and or but of to in on for with is are was were be been it "
        "this that i you he she we they not do does have has will would can "
        "at by as from so if about what when how why".split())

    def __init__(self, dim=256):
        self.dim = dim

    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if word in self.STOPWORDS:
                    continue
                digest = hashlib.md5(word.encode("utf-8")).digest()
                vector[int.from_bytes(digest[:4], "big") % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors
