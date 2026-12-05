"""Base de conocimiento: entries.jsonl es la fuente de verdad (con procedencia y licencia de cada entrada).

Tipos de entrada:
  pair     par de oraciones es / leon (ejemplos de traduccion)
  lexicon  entrada de vocabulario: leon = cabeza, es = equivalente(s) separados por ';'
  text     fragmento de gramatica / ortografia / explicacion (campo text, lang opcional)
"""
import csv
import hashlib
import json
import re
from pathlib import Path

from bench.config import resolve
from bench.data import _ES_KEYS, _LEON_KEYS, _norm, _pick
from bench.rag import lexnorm
from bench.rag.leak import LeakGuard

TYPES = ("pair", "lexicon", "text")


def kb_dir(cfg) -> Path:
    return resolve(cfg.get("rag", {}).get("kb_dir", "data/rag"))


def entries_path(cfg) -> Path:
    return kb_dir(cfg) / "entries.jsonl"


def load_entries(cfg) -> list[dict]:
    p = entries_path(cfg)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def entry_id(e: dict) -> str:
    parts = [e["type"], e.get("es", ""), e.get("leon", ""), e.get("gloss", ""), e.get("text", ""), e.get("variety", "")]
    if e.get("defs"):                      # no altera los ids de entradas anteriores (que no tienen `defs`)
        parts.append("|".join(e["defs"]))
    key = "\t".join(parts)
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def _rows(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if suffix in (".tsv", ".csv"):
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ","))
    raise SystemExit(f"Formato no soportado para pares/vocabulario: {suffix} (usa .tsv, .csv o .jsonl)")


def read_source(path: Path, etype: str, lang: str | None = None, chunk_chars: int = 700) -> list[dict]:
    """Lee un fichero y devuelve entradas sin procedencia todavia."""
    out = []
    if etype in ("pair", "lexicon"):
        for r in _rows(path):
            es, leon = _norm(_pick(r, _ES_KEYS)), _norm(_pick(r, _LEON_KEYS))
            if not es or not leon:
                continue
            e = {"type": etype, "es": es, "leon": leon}
            low = {k.strip().lower(): v for k, v in r.items() if k}
            for extra in ("pos", "note"):
                if low.get(extra):
                    e[extra] = _norm(low[extra])
            out.append(e)
    elif etype == "text":
        raw = path.read_text(encoding="utf-8")
        paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        buf = ""
        for p in paras:
            if buf and len(buf) + len(p) > chunk_chars:
                out.append({"type": "text", "text": buf})
                buf = p
            else:
                buf = f"{buf}\n\n{p}".strip()
        if buf:
            out.append({"type": "text", "text": buf})
        if lang:
            for e in out:
                e["lang"] = lang
    else:
        raise SystemExit(f"Tipo desconocido: {etype} (usa {TYPES})")
    return out


_LICENSE = re.compile(r"(CC[ -]BY(?:-[A-Za-z]+)* [\d.]+|GPL-?[\d.]+|©[^—]*)")


def _license_of(fuente: str) -> str:
    m = _LICENSE.search(fuente or "")
    if not m:
        return "no indicada"
    lic = m.group(1).strip()
    return f"{lic} (derechos reservados)" if lic.startswith("©") else lic


def _clean_form(s: str) -> str:
    return _norm(re.sub(r"^[\s,;:.]+|[\s,;:]+$", "", s or ""))


def read_documents(path: Path, keep_identical=False, keep_verb_index=False, stats=None) -> list[dict]:
    """Lee JSONL con esquema {id, documento, metadatos} (Wiktionary, Apertium, normas ortograficas)."""
    st = stats if stats is not None else {}
    out = []
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        m, doc = r.get("metadatos", {}), r.get("documento", "")
        fuente = m.get("fuente", path.name)
        base = {"source": fuente, "license": _license_of(fuente), "variety": m.get("variedad", "sin indicar"),
                "file": path.name, "src_id": r.get("id")}
        if "castellano" in m and "asturiano" in m:                    # Apertium: lexico es -> ast
            es, ast = _clean_form(m["castellano"]), _clean_form(m["asturiano"])
            if not es or not ast:
                st["empty"] = st.get("empty", 0) + 1
                continue
            if es == ast and not keep_identical:
                st["identical_dropped"] = st.get("identical_dropped", 0) + 1
                continue
            e = {"type": "lexicon", "es": es, "leon": ast, **base}
            if m.get("categoria"):
                e["pos"] = m["categoria"]
            out.append(e)
        elif "leones" in m and m.get("castellano"):                   # Wiktionary con glosa traducida al castellano
            es, head = _clean_form(m["castellano"]), _clean_form(m["leones"])
            if not es or not head:
                st["empty"] = st.get("empty", 0) + 1
                continue
            e = {"type": "lexicon", "es": es, "leon": head, **base}
            if m.get("glosa_en"):
                e["gloss"] = m["glosa_en"]
            if m.get("nota"):
                e["note"] = m["nota"]
            if m.get("categoria"):
                e["pos"] = m["categoria"]
            if m.get("es_variante"):
                e["variant"] = True      # solo se usa en leon2es: en es2leon se devuelve la forma principal
            out.append(e)
        elif "leones" in m:                                            # Wiktionary: cabeza leonesa + glosa en ingles
            gm = re.search(r"Significado \(inglés\):\s*(.*?)(?:\.\s*(?:Formas alternativas:|Etimología:)|\.?\s*$)", doc, re.S)
            gloss = _norm((gm.group(1) if gm else "").rstrip("."))
            head = _clean_form(m["leones"])
            if not head or not gloss:
                st["empty"] = st.get("empty", 0) + 1
                continue
            e = {"type": "lexicon", "es": "", "leon": head, "gloss": gloss, **base}
            if m.get("categoria"):
                e["pos"] = m["categoria"]
            out.append(e)
        elif m.get("tipo") == "norma":                                 # normas ortograficas: texto
            if m.get("subtipo") == "indice_verbos" and not keep_verb_index:
                st["verb_index_dropped"] = st.get("verb_index_dropped", 0) + 1
                continue
            out.append({"type": "text", "text": _norm(doc), "lang": "ast", "subtype": m.get("subtipo"), **base})
        else:
            st["unknown_schema"] = st.get("unknown_schema", 0) + 1
    return out


_SRC_NAME = {"wiktionary": "Wiktionary (en)", "alderique": "L'Alderique", "pallabreiru": "Pallabreiru", "apertium": "Apertium spa-ast"}
_SRC_LIC = {"wiktionary": "CC BY-SA 4.0", "alderique": "no indicada", "pallabreiru": "no indicada", "apertium": "GPL-3.0"}


def is_normalized(path: Path) -> bool:
    """True si el JSONL tiene el esquema del lexico normalizado (bench.rag.lexnorm)."""
    try:
        with open(path, encoding="utf-8") as f:
            first = f.readline()
        return json.loads(first).get("schema") == lexnorm.SCHEMA
    except Exception:       # noqa: BLE001
        return False


def read_normalized(path: Path, keep_identical=False, stats=None) -> list[dict]:
    """Lexico normalizado -> una entrada `lexicon` por lema, con equivalentes (`eq`) y definiciones (`defs`) separados."""
    st = stats if stats is not None else {}
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out = []
    for r in rows:
        allq = r.get("equivalentes", [])
        eqs = [v for v in allq if keep_identical or not v.get("identico")]
        st["identical_dropped"] = st.get("identical_dropped", 0) + len(allq) - len(eqs)
        defs = [d["texto"] for d in r.get("definiciones", [])]
        ident_only = not eqs and not defs and bool(allq)
        if not eqs and not defs and not ident_only:
            st["empty"] = st.get("empty", 0) + 1
            continue
        if ident_only:                      # se conserva (sin respuesta) para que el lema no se busque por lematizacion
            st["identical_only_kept"] = st.get("identical_only_kept", 0) + 1
        srcs = r.get("fuentes", [])
        best = max((lexnorm.CONF_RANK[v["conf"]] for v in eqs), default=1)
        e = {"type": "lexicon", "leon": r["lema"], "es": "; ".join(v["es"] for v in eqs),
             "eq": [[v["es"], v["tipo"], lexnorm.CONF_RANK[v["conf"]], len(v.get("fuentes", [])), v.get("orden", 0),
                     bool(v.get("propio"))] for v in eqs],
             "defs": defs, "conf": {3: "alta", 2: "media", 1: "baja"}[best], "prio": r.get("prio", 0),
             "source": " + ".join(_SRC_NAME.get(x, x) for x in srcs),
             "license": "; ".join(sorted({_SRC_LIC.get(x, "no indicada") for x in srcs})),
             "variety": r.get("variedad", "sin indicar"), "file": path.name, "src_id": r.get("id")}
        for k_src, k_dst in (("formas", "forms"), ("fem", "fem"), ("genero", "gender"), ("categoria", "pos"), ("nota", "note")):
            if r.get(k_src):
                e[k_dst] = r[k_src]
        out.append(e)
    return out


def ingest(cfg, files, etype, source=None, license_=None, lang=None, exclude_eval=True, variety=None,
           keep_identical=False, keep_verb_index=False) -> dict:
    """Anade entradas a entries.jsonl con procedencia, licencia y filtro anti-fuga."""
    existing = load_entries(cfg)
    have = {e["id"] for e in existing}
    guard, n_eval = LeakGuard.from_splits(cfg) if exclude_eval else (None, 0)
    stats = {"read": 0, "added": 0, "duplicates": 0, "leak_removed": 0, "eval_sentences_checked": n_eval}
    new = []
    for f in files:
        if etype == "auto" and is_normalized(Path(f)):
            items = read_normalized(Path(f), keep_identical, stats)
        elif etype == "auto":
            items = read_documents(Path(f), keep_identical, keep_verb_index, stats)
        else:
            if not source or not license_:
                raise SystemExit("--source y --license son obligatorios salvo con --type auto")
            items = read_source(Path(f), etype, lang)
            for e in items:
                e.update(source=source, license=license_, file=Path(f).name, variety=variety or "sin indicar")
        for e in items:
            stats["read"] += 1
            if etype != "auto" and variety:
                e["variety"] = variety
            e["id"] = entry_id(e)
            if e["id"] in have:
                stats["duplicates"] += 1
                continue
            if guard is not None and e["type"] != "lexicon":
                texts = [e["es"], e["leon"]] if e["type"] == "pair" else [e["text"]]
                if any(guard.is_leak(t) for t in texts):
                    stats["leak_removed"] += 1
                    continue
            have.add(e["id"])
            new.append(e)
            stats["added"] += 1
    p = entries_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as out:
        for e in new:
            out.write(json.dumps(e, ensure_ascii=False) + "\n")
    return stats


def stats(cfg) -> dict:
    ents = load_entries(cfg)
    by_type, by_source, by_variety = {}, {}, {}
    for e in ents:
        by_type[e["type"]] = by_type.get(e["type"], 0) + 1
        by_variety[e.get("variety", "sin indicar")] = by_variety.get(e.get("variety", "sin indicar"), 0) + 1
        k = f'{e.get("source")} [{e.get("license")}]'
        by_source[k] = by_source.get(k, 0) + 1
    return {"total": len(ents), "by_type": by_type, "by_variety": by_variety, "by_source": by_source}
