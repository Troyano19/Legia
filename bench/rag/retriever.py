"""Recuperacion hibrida: denso (ChromaDB) + BM25 con fusion RRF, y busqueda exacta de vocabulario.

Direccion es2leon: se consulta por el lado castellano y se devuelve el lado leones (y al reves en leon2es).
"""
import hashlib
import json
from difflib import SequenceMatcher

import numpy as np

from bench.rag import kb as kb_mod
from bench.rag import lemma as lemma_mod
from bench.rag.embed import LazyEmbedder
from bench.rag.text import fold, lex_norm, lex_pairs, norm_sentence, tokens

LANG = {"es": "castellano", "leon": "leonés"}
SIDE = {"es2leon": ("es", "leon"), "leon2es": ("leon", "es")}   # (lado de consulta, lado de respuesta)

CONF_RANK = {"alta": 3, "media": 2, "baja": 1}
TIPO_PREF = {"equivalente": 0, "locucion": 1, "expresion": 2, "glosa": 3}     # menor = preferido
DEFAULTS = {"include_varieties": None, "embedder": "intfloat/multilingual-e5-small", "k_pairs": 3, "k_lexicon": 8, "k_notes": 2,
            "rrf_k": 60, "weights": {"dense": 1.0, "bm25": 1.0}, "max_chars": 1800,
            # vocabulario normalizado (bench.rag.lexnorm)
            "lex_min_conf": "media",     # alta | media | baja: confianza minima de un equivalente para usarlo como traduccion
            "lex_max_variants": 3,       # formas alternativas que se muestran para una misma palabra
            "lex_defs": True,            # leon2es: mostrar definiciones (NO traducciones) cuando no hay equivalente
            "max_def_chars": 140,
            "lemmatize": True}           # si hay simplemma, prueba el lema cuando la forma exacta no esta (bebe -> beber)


def _sha(entries) -> str:
    h = hashlib.sha1()
    for e in entries:
        h.update(e["id"].encode())
    return h.hexdigest()


class Retriever:
    def __init__(self, cfg, entries, embedder, client, rcfg):
        self.cfg, self.entries, self.emb, self.client, self.r = cfg, entries, embedder, client, rcfg
        self.by_id = {e["id"]: e for e in entries}
        self._bm25 = {}
        self._lex = {"es": {}, "leon": {}}
        self._prepare()

    # ---------- construccion ----------
    @classmethod
    def load(cls, cfg, rebuild=False):
        import chromadb
        from chromadb.config import Settings

        rcfg = {**DEFAULTS, **cfg.get("rag", {})}
        entries = kb_mod.load_entries(cfg)
        inc = rcfg.get("include_varieties")
        if inc:
            inc = {fold(v) for v in inc}
            entries = [e for e in entries if fold(e.get("variety", "")) in inc]
        if not entries:
            raise SystemExit("La base de conocimiento esta vacia (o el filtro include_varieties no deja ninguna entrada). "
                             "Usa `rag-ingest` antes de ejecutar con --rag.")
        emb = LazyEmbedder(rcfg["embedder"])    # el modelo solo se carga si hay pares/notas que embeber
        want = {"embedder": emb.name, "entries_sha": _sha(entries)}
        # un indice por combinacion (embedder + entradas): cambiar el filtro de variedades no pisa otros indices
        cdir = kb_mod.kb_dir(cfg) / "indexes" / hashlib.sha1(json.dumps(want, sort_keys=True).encode()).hexdigest()[:10]
        cdir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(cdir / "chroma"), settings=Settings(anonymized_telemetry=False))
        mpath = cdir / "manifest.json"
        have = json.loads(mpath.read_text()) if mpath.exists() else {}
        rcfg = {k: v for k, v in rcfg.items() if k != "arms"}
        self = cls(cfg, entries, emb, client, rcfg)
        if rebuild or any(have.get(k) != v for k, v in want.items()):
            print(f"[rag] construyendo indice ({len(entries)} entradas, embedder={emb.name})...")
            self.build()
            counts = {}
            for e in entries:
                counts[e["type"]] = counts.get(e["type"], 0) + 1
            mpath.write_text(json.dumps({**want, "n_entries": len(entries), "counts": counts,
                                         "include_varieties": rcfg.get("include_varieties")}, indent=2, ensure_ascii=False))
        return self

    def build(self):
        specs = {"pairs_es": [(e["id"], e["es"]) for e in self.entries if e["type"] == "pair"],
                 "pairs_leon": [(e["id"], e["leon"]) for e in self.entries if e["type"] == "pair"],
                 "notes": [(e["id"], e["text"]) for e in self.entries if e["type"] == "text"]}
        for name, items in specs.items():
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
            col = self.client.create_collection(name, metadata={"hnsw:space": "cosine"})
            kind = "passage" if name == "notes" else "query"
            for i in range(0, len(items), 256):
                batch = items[i:i + 256]
                vecs = self.emb.encode([t for _, t in batch], kind)
                col.add(ids=[x for x, _ in batch], embeddings=vecs.tolist(), documents=[t for _, t in batch])

    def _prepare(self):
        from rank_bm25 import BM25Okapi
        docs = {"pairs_es": [(e["id"], e["es"]) for e in self.entries if e["type"] == "pair"],
                "pairs_leon": [(e["id"], e["leon"]) for e in self.entries if e["type"] == "pair"],
                "notes": [(e["id"], e["text"]) for e in self.entries if e["type"] == "text"]}
        for name, items in docs.items():
            if items:
                self._bm25[name] = ([i for i, _ in items], BM25Okapi([tokens(t) or ["_"] for _, t in items]))
        self.min_rank = CONF_RANK.get(str(self.r.get("lex_min_conf", "media")), 2)
        for e in self.entries:
            if e["type"] != "lexicon":
                continue
            for form in [e["leon"], *e.get("forms", [])]:             # lado leones: lema y variantes
                k = lex_norm(form)
                if k:
                    self._lex["leon"].setdefault(k, []).append((e, None, form))
            for q in self._eqs(e, idx=True):                            # lado castellano: cada equivalente utilizable
                k = lex_norm(q["es"])
                if q["tipo"] == "expresion" and " " not in k:           # ¡hombre! (interjeccion): no equivale a "hombre" en una frase
                    continue
                if k:
                    self._lex["es"].setdefault(k, []).append((e, q, q["es"]))

    def _eqs(self, e, idx=False):
        """Equivalentes castellanos utilizables como traduccion: [{es, rank, tipo, nsrc, orden, propio}]."""
        out = []
        if "eq" in e:
            for x in e["eq"]:
                if x[2] >= self.min_rank:
                    out.append({"es": x[0], "tipo": x[1], "rank": x[2], "nsrc": x[3] if len(x) > 3 else 1,
                                "orden": x[4] if len(x) > 4 else 0, "propio": bool(x[5]) if len(x) > 5 else False})
        elif e.get("es") and not (idx and e.get("variant")):             # entradas antiguas (sin normalizar): `;` separa
            out = [{"es": p.strip(), "rank": 3, "tipo": "equivalente", "nsrc": 1, "orden": i, "propio": False}
                   for i, p in enumerate(e["es"].split(";")) if p.strip()]
        return out

    # ---------- recuperacion ----------
    def _hybrid(self, name, query, k, skip):
        if name not in self._bm25 or k <= 0:
            return []
        w, rrf_k = self.r["weights"], self.r["rrf_k"]
        pool = max(20, 5 * k)
        ids, bm = self._bm25[name]
        scores = bm.get_scores(tokens(query) or ["_"])
        bm_rank = [ids[i] for i in np.argsort(-scores)[:pool] if scores[i] > 0]
        col = self.client.get_collection(name)
        q = self.emb.encode([query], "query")
        dense_rank = col.query(query_embeddings=q.tolist(), n_results=min(pool, col.count()))["ids"][0]
        fused = {}
        for rank, i in enumerate(dense_rank):
            fused[i] = fused.get(i, 0.0) + w["dense"] / (rrf_k + rank + 1)
        for rank, i in enumerate(bm_rank):
            fused[i] = fused.get(i, 0.0) + w["bm25"] / (rrf_k + rank + 1)
        out = []
        for i, _ in sorted(fused.items(), key=lambda kv: -kv[1]):
            e = self.by_id[i]
            if skip(e):
                continue
            out.append(e)
            if len(out) == k:
                break
        return out

    def _lexicon(self, query, direction, k):
        qside, aside = SIDE[direction]
        pairs_ = lex_pairs(query)
        toks = [t for t, _ in pairs_]
        orig = [o for _, o in pairs_]
        use_lemma = bool(self.r.get("lemmatize", True)) and lemma_mod.available()
        found, seen, i = [], set(), 0
        while i < len(toks):
            hit = None
            for n in (3, 2, 1):
                if i + n > len(toks):
                    continue
                phrase = " ".join(toks[i:i + n])
                cands = [phrase]
                if n == 1:
                    if len(phrase) < 3:
                        continue
                    if phrase.endswith("es"):
                        cands.append(phrase[:-2])
                    if phrase.endswith("s"):
                        cands.append(phrase[:-1])
                    if use_lemma:
                        cands += list(lemma_mod.candidates(phrase, qside))
                for c in cands:
                    cs = self._lex[qside].get(c, ())
                    if cs:
                        hit = (phrase, cs, n, None if c == phrase or c in (phrase[:-1], phrase[:-2]) else c)
                        break
                if hit:
                    break
            if hit:
                phrase, cs, n, via = hit
                h = self._answer(cs, direction, seen)
                if h:
                    h["form"] = " ".join(orig[i:i + n])
                    if via:
                        h["via"] = via
                    found.append((i, n, len(phrase), h))
                i += n
            else:
                i += 1
        best = sorted(found, key=lambda x: (-x[1], -x[2], x[0]))[:k]       # frases largas y palabras largas primero
        return [x[3] for x in sorted(best, key=lambda x: x[0])]            # en el orden de la frase

    @staticmethod
    def _sim(a: str, b: str) -> float:
        """Parecido ortografico (castellano vs leones) para preferir cognados: comer ~ comere, lobo ~ llobu."""
        return SequenceMatcher(None, fold(a).replace("ll", "l").replace("ñ", "n"), fold(b).replace("ll", "l")).ratio()

    def _answer(self, cs, direction, seen):
        """Construye la respuesta de una consulta de vocabulario a partir de las entradas candidatas."""
        qside, aside = SIDE[direction]
        maxv = int(self.r.get("lex_max_variants", 3))
        cs = [c for c in cs if c[0]["id"] not in seen]
        if not cs:
            return None
        if aside == "leon":                                              # es2leon: se devuelven lemas leoneses
            def key(c):
                e, q, es_ = c
                return (0 if e.get("variety") == "leonés" else 1, -q["rank"], TIPO_PREF.get(q["tipo"], 1), -q["nsrc"],
                        q["propio"], -self._sim(es_, e["leon"]), q["orden"])
            answers, firsts = [], []
            for e, q, es_ in sorted(cs, key=key):
                new = False
                for a in e["leon"].replace("|", "/").split("/"):          # entradas antiguas pueden traer "a / b"
                    a = a.strip()
                    if a and a.lower() not in {x.lower() for x in answers} and len(answers) < maxv:
                        answers.append(a)
                        new = True
                if new:
                    firsts.append(e)
                seen.add(e["id"])
            if not answers:
                return None
            first = firsts[0] if len(firsts) == 1 else None
            note = None
            if first is not None:
                bits = [first.get("note"), f"fem. {first['fem']}" if first.get("fem") else None]
                note = "; ".join(b for b in bits if b) or None
            return {"kind": "eq", "answer": " / ".join(answers), "pos": first.get("pos") if first is not None else None, "note": note}
        # leon2es: equivalentes castellanos; si no hay ninguno, definiciones (explicacion, no traduccion)
        cs = sorted(cs, key=lambda c: (0 if c[0].get("variety") == "leonés" else 1, -c[0].get("prio", 0)))
        answers, defs, firsts = [], [], []
        for e, _, _ in cs[:maxv]:
            seen.add(e["id"])
            firsts.append(e)
            eqs = sorted(self._eqs(e), key=lambda q: (-q["rank"], TIPO_PREF.get(q["tipo"], 1), -q["nsrc"], q["propio"], q["orden"]))
            for q in eqs[:3]:
                if q["es"].lower() not in {x.lower() for x in answers}:
                    answers.append(q["es"])
            if e.get("defs"):
                defs.append(e["defs"][0])
            elif e.get("gloss") and not eqs:
                defs.append(f"{e['gloss']} (glosa en inglés)")
        first = firsts[0] if len(firsts) == 1 else None
        m = int(self.r.get("max_def_chars", 140))
        short = lambda d, n: d if len(d) <= n else d[:n].rsplit(" ", 1)[0] + "…"
        if answers:
            bits = []
            if first is not None:
                bits = [first.get("note"), f"fem. {first['fem']}" if first.get("fem") else None]
            if defs and self.r.get("lex_defs", True) and "(glosa en inglés)" not in defs[0]:
                bits.append("otro sentido: " + short(defs[0], m // 2))      # acepcion que solo existe como definicion
            note = "; ".join(b for b in bits if b) or None
            return {"kind": "eq", "answer": " / ".join(answers), "pos": first.get("pos") if first is not None else None, "note": note}
        if defs and self.r.get("lex_defs", True):
            d = short(defs[0], m)
            if "(glosa en inglés)" in d:                                   # compatibilidad con Wiktionary sin traducir
                return {"kind": "eq", "answer": d, "pos": None, "note": None}
            return {"kind": "def", "answer": d, "pos": None, "note": None}
        return None

    def retrieve(self, text, direction, exclude_texts=()):
        """Devuelve {'pairs': [...], 'lexicon': [...], 'notes': [...]}; exclude_texts evita entradas identicas."""
        qside, aside = SIDE[direction]
        ex = {norm_sentence(t) for t in exclude_texts if t} | {norm_sentence(text)}

        def skip(e):
            return any(norm_sentence(e.get(f, "")) in ex for f in ("es", "leon", "text") if e.get(f))

        return {"pairs": self._hybrid(f"pairs_{qside}", text, self.r["k_pairs"], skip),
                "lexicon": self._lexicon(text, direction, self.r["k_lexicon"]),
                "notes": self._hybrid("notes", text, self.r["k_notes"], skip)}

    def references(self, text, direction, exclude_texts=()):
        res = self.retrieve(text, direction, exclude_texts)
        return format_references(res, direction, self.r["max_chars"]), res


def format_references(res, direction, max_chars=1800):
    """Bloque de texto para <referencia>; devuelve None si no hay nada recuperado."""
    qside, aside = SIDE[direction]
    parts = []
    if res["pairs"]:
        lines = [f"Ejemplos de traducciones ({LANG[qside]} → {LANG[aside]}):"]
        for e in res["pairs"]:
            lines.append(f"- {LANG[qside]}: {e[qside]}\n  {LANG[aside]}: {e[aside]}")
        parts.append("\n".join(lines))
    eq = [l for l in res["lexicon"] if l.get("kind", "eq") == "eq"]
    dfs = [l for l in res["lexicon"] if l.get("kind") == "def"]
    if eq:
        lines = ["Vocabulario:"]
        for l in eq:
            extra = f" ({l['pos']})" if l.get("pos") else ""
            note = f" [{l['note']}]" if l.get("note") else ""
            via = f" ({l['via']})" if l.get("via") else ""
            lines.append(f"- {l['form']}{via} → {l['answer']}{extra}{note}")
        parts.append("\n".join(lines))
    if dfs:
        lines = ["Significados (explican la palabra; no son traducciones literales):"]
        for l in dfs:
            via = f" ({l['via']})" if l.get("via") else ""
            lines.append(f"- {l['form']}{via}: {l['answer']}")
        parts.append("\n".join(lines))
    notes = [e["text"] for e in res["notes"]]
    out = "\n\n".join(parts)
    for n in notes:                       # las notas se recortan primero si no caben
        block = "Notas sobre la lengua:\n" + n
        if len(out) + len(block) + 2 <= max_chars:
            out = f"{out}\n\n{block}" if out else block
    return out[:max_chars] if out else None
