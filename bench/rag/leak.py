"""Filtro anti-fuga: la base de conocimiento no puede contener frases de validacion, criba ni evaluacion.

Se descarta una entrada si coincide (normalizada) con alguna frase de los subconjuntos o comparte una
fraccion alta de sus trigramas de palabras con ella (casi duplicados). Las frases de menos de 3 palabras
solo se comparan por igualdad exacta.
"""
from bench.config import PHASES, resolve
from bench.rag.text import ngrams, norm_sentence, tokens


class LeakGuard:
    def __init__(self, sentences, n: int = 3, overlap: float = 0.6):
        self.n, self.overlap = n, overlap
        self.exact = set()
        self.grams: list[set] = []
        self.index: dict = {}
        for s in sentences:
            ns = norm_sentence(s)
            if not ns:
                continue
            self.exact.add(ns)
            g = ngrams(tokens(s), n)
            if g:
                idx = len(self.grams)
                self.grams.append(g)
                for x in g:
                    self.index.setdefault(x, []).append(idx)

    def is_leak(self, text: str) -> bool:
        if norm_sentence(text) in self.exact:
            return True
        g = ngrams(tokens(text), self.n)
        if not g:
            return False
        hits: dict = {}
        for x in g:
            for idx in self.index.get(x, ()):
                hits[idx] = hits.get(idx, 0) + 1
        for idx, c in hits.items():
            if c / min(len(g), len(self.grams[idx])) >= self.overlap:
                return True
        return False

    @classmethod
    def from_splits(cls, cfg):
        import json
        sents = []
        splits_dir = resolve(cfg["data"]["splits_dir"])
        for ph in PHASES:
            p = splits_dir / f"{ph}.jsonl"
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            sents += [r["es"], r["leon"]]
        leak = cfg.get("rag", {}).get("leak", {})
        return cls(sents, n=leak.get("ngram", 3), overlap=leak.get("overlap", 0.6)), len(sents)
