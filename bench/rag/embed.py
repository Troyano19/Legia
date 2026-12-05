"""Embeddings: modelo multilingue real (sentence-transformers) o 'hashing' sin descargas (pruebas / sin red)."""
import zlib

import numpy as np

from bench.rag.text import fold, tokens


class HashingEmbedder:
    """Vectores de n-gramas de caracteres y palabras con hashing con signo. Determinista y sin modelo."""
    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts, kind: str = "query") -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            f = " " + fold(t) + " "
            feats = [f[j:j + 3] for j in range(len(f) - 2)] + ["w:" + w for w in tokens(t)]
            for g in feats:
                h = zlib.crc32(g.encode("utf-8"))
                out[i, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class STEmbedder:
    """sentence-transformers; para la familia e5 anade los prefijos query:/passage:."""

    def __init__(self, model_id: str):
        from sentence_transformers import SentenceTransformer
        self.name = model_id
        self.model = SentenceTransformer(model_id, device="cpu")
        self.e5 = "e5" in model_id.lower()

    def encode(self, texts, kind: str = "query") -> np.ndarray:
        if self.e5:
            texts = [("passage: " if kind == "passage" else "query: ") + t for t in texts]
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False),
                          dtype=np.float32)


def get_embedder(name: str):
    return HashingEmbedder() if name == "hashing" else STEmbedder(name)


class LazyEmbedder:
    """Carga el embedder la primera vez que se usa. Con una base solo de lexico (busqueda exacta) no se carga nunca."""

    def __init__(self, name: str):
        self.name = name
        self._e = None

    def encode(self, texts, kind: str = "query") -> np.ndarray:
        if self._e is None:
            self._e = get_embedder(self.name)
        return self._e.encode(texts, kind)
