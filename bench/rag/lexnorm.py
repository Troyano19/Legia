"""Normalizacion del lexico leones (y asturiano) procedente de varias fuentes a UN esquema unico.

Entrada  : Wiktionary (glosas ya en castellano), diccionario de L'Alderique, Pallabreiru, Apertium spa-ast.
Salida   : lexico_normalizado.jsonl, una fila por (variedad, lema) con
             lema, formas, fem, genero, categoria,
             equivalentes [{es, tipo, conf, fuentes, orden, identico}],   <- se pueden usar como traduccion
             definiciones [{texto, truncada, fuentes}],                    <- explican el significado, NO son traduccion
             conf (mejor confianza), prio (orden de preferencia), fuentes.

Que se normaliza:
  * marcas de genero (m., f., m. f.), terminaciones de femenino (Xustificau-ada) y mayusculas iniciales;
  * ortografia: Pallabreiru escribe la ñ como "nn" (apannare) -> ñ; se conserva la forma original en `orig`;
  * entradas bidireccionales (L'Alderique) -> siempre direccion lema(leones) -> castellano;
  * pares identicos (casa = casa) se marcan, no se descartan;
  * fusion de las mismas parejas procedentes de varias fuentes (mas fuentes = mas confianza).

Que se clasifica (campo `tipo` de cada equivalente):
  equivalente  palabra o sintagma corto que SE PUEDE sustituir en una frase
  locucion     frase hecha o locucion  <->  frase castellana
  expresion    interjeccion o exclamacion
  glosa        paráfrasis o definicion: ayuda a entender el significado, pero no es una traduccion directa
"""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from bench.rag.text import lex_norm

SCHEMA = "lexico-norm-1"
CONF_RANK = {"alta": 3, "media": 2, "baja": 1}
# prioridad al elegir el lema que se muestra y el orden de empate entre fuentes
SRC_PRIORITY = {"wiktionary": 4, "alderique": 3, "pallabreiru": 2, "apertium": 1}
LICENSES = {
    "wiktionary": "CC BY-SA 4.0 (glosas traducidas al castellano: traduccion propia, pendiente de revision)",
    "alderique": "no indicada (Asociacion L'Alderique)",
    "pallabreiru": "no indicada (pallabreirulliones.com)",
    "apertium": "GPL-3.0 (apertium-spa-ast)",
}

_GENERIC_HEADS = {
    "persona", "personas", "cosa", "cosas", "lugar", "sitio", "parte", "partes", "conjunto", "accion", "acción", "efecto",
    "cualidad", "instrumento", "herramienta", "utensilio", "recipiente", "tipo", "clase", "especie", "planta", "animal",
    "ave", "pez", "arbol", "árbol", "arbusto", "fruto", "prenda", "objeto", "hecho", "estado", "momento", "periodo",
    "período", "cada", "dicese", "dícese", "termino", "término", "expresion", "expresión", "forma", "manera", "medida",
    "trozo", "pedazo", "porcion", "porción", "cantidad", "abundancia", "golpe", "defecto", "enfermedad", "mal", "terreno",
    "zona", "espacio", "monticulo", "montículo", "capacidad", "ruido", "sonido", "voz", "tiempo", "hora", "dia", "día",
    "que", "quien", "quienes", "el", "la", "los", "las", "un", "una", "unos", "unas", "lo", "u", "ú", "úl", "ul",
}
_RELATIVE = re.compile(r"\b(que|cuyo|cuya|donde|cuando|mediante|según|segun|cuyos|cuyas)\b", re.I)
_EXPR_GLOSS = re.compile(r"^(expresi[oó]n|interjecci[oó]n|exclamaci[oó]n|voz|onomatopeya|sonido|se dice|ú\.|úl\.)\b", re.I)
_INF = re.compile(r"(ar|er|ir|ár|ér|ír)(se)?$", re.I)
_LEON_INF = re.compile(r"(are|ere|ire|ase|ese|ise)$", re.I)
_GENDER_TAIL = re.compile(r"[\s,]+((?:(?:m|f|n|pl)\.?[\s,]*)+)$")
_GENDER_MID = re.compile(r"(?<=\s)(?:m|f|n)\.(?=[\s,]|$)(?:\s*(?:m|f|n)\.(?=[\s,]|$))*")
_FEM_ES = re.compile(r"(?<=[A-Za-zÁÉÍÓÚáéíóúüñÑ])-(?:a|as|ada|adas|ona|esa|triz|ina|isa|dora|ra|ia|za|ca|ica)\b")
_FEM_LEON = re.compile(r"^(?P<base>[^\s-]{2,}?)(?P<fem>(?:-[a-záéíóúüñ]{1,5}){1,2})$", re.I)
_PAREN = re.compile(r"\s*\(([^)]*)\)")
TRUNC_LEN = 50     # L'Alderique recorta sus definiciones a 50 caracteres


# ---------------------------------------------------------------- utilidades
def nwords(s: str) -> int:
    return len(re.findall(r"[^\W\d_]+", s or "", re.U))


def _sp(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "")


def lower_first(s: str, keep: bool = False) -> str:
    return s if keep or not s else s[0].lower() + s[1:]


def strip_gender(s: str):
    """'Aguacil m. f.' -> ('Aguacil', 'm f'). Quita tambien marcas sueltas dentro del texto."""
    s = _sp(s)
    g = None
    m = _GENDER_TAIL.search(s)
    if m:
        g = " ".join(re.findall(r"(m|f|n|pl)\b", m.group(1)))
        s = s[:m.start()]
    s = _GENDER_MID.sub("", s)
    return _sp(s).rstrip(",;:").strip(), g


def clean_es(s: str):
    """Lado castellano de Pallabreiru: sin genero, sin '-a', sin parentesis. -> (texto, genero, nota)."""
    s, g = strip_gender(s)
    s = _FEM_ES.sub("", s)
    note = None
    m = _PAREN.search(s)
    if m:
        note = _sp(m.group(1)) or None
        s = _PAREN.sub("", s)
    s = re.sub(r"\s+([,;.])", r"\1", s)
    s = re.sub(r",(?=\S)", ", ", s)
    return _sp(s).strip(" ,;:"), g, note


def clean_leon(s: str):
    """Lado leones: sin genero, femenino separado (xustificau-ada), sin espacios raros. -> (lema, fem, genero)."""
    s, g = strip_gender(s)
    s = _sp(s).rstrip(",;:")
    fem = None
    m = _FEM_LEON.match(s)
    if m and not re.search(r"\d", s):
        s, fem = m.group("base"), m.group("fem")
    return s, fem, g


def enye(s: str) -> str:
    """'apannare' -> 'apañare', 'nnuncia' -> 'ñuncia' (convencion de Pallabreiru y de algunos lemas de Wiktionary)."""
    return s.replace("nn", "ñ").replace("Nn", "Ñ").replace("NN", "Ñ")


def split_equivalents(s: str):
    """'zoquete; necio' -> ['zoquete', 'necio']; solo si cada trozo es corto (si no, es una definicion)."""
    parts = [p.strip() for p in re.split(r"\s*[;]\s*|\s*,\s*|\s+/\s+", s) if p.strip()]
    if len(parts) > 1 and all(nwords(p) <= 3 and not _RELATIVE.search(p) for p in parts):
        return parts
    return [s]


def classify(leon: str, es: str, in_vocab: bool = False):
    """-> (tipo, confianza) a partir de la forma del lado castellano (ver docstring del modulo)."""
    ln, n = nwords(leon), nwords(es)
    first = (re.findall(r"[^\W\d_]+", es.lower(), re.U) or [""])[0]
    if leon[:1] in "¡¿" or es[:1] in "¡¿":
        if _EXPR_GLOSS.match(es.lstrip("¡¿ ")):
            return "glosa", "baja"
        return "expresion", "alta" if n <= 1 else "media"
    if in_vocab:
        return ("equivalente" if ln <= 1 else "locucion"), "alta"
    if n <= 1:
        return "equivalente", "alta"
    if first in _GENERIC_HEADS or _RELATIVE.search(es):
        return "glosa", "baja"
    if ln >= 2:
        return ("locucion", "media") if n <= 6 else ("glosa", "baja")
    if n == 2:
        return "equivalente", "media"
    return "glosa", "baja"


def infer_pos(lema: str, es: str, gender):
    if gender and re.search(r"[mf]", gender):
        return "sustantivo"
    if _LEON_INF.search(lema) and _INF.search(es or "") and nwords(lema) == 1:
        return "verbo"
    return None


# ---------------------------------------------------------------- construccion
class _Rec:
    __slots__ = ("variedad", "lema", "formas", "fem", "gen", "pos", "nota", "eq", "defs", "srcs", "orig", "src_prio", "ids", "common")

    def __init__(self, variedad, lema):
        self.variedad, self.lema = variedad, lema
        self.formas, self.gen, self.pos, self.nota = set(), set(), set(), set()
        self.fem = None
        self.eq, self.defs = {}, {}
        self.srcs, self.orig, self.ids = set(), set(), []
        self.src_prio = -1
        self.common = False          # alguna fuente lo da como palabra comun (no nombre propio)


def _add_eq(rec, es, tipo, conf, src, order, ident, nota=None, propio=False):
    k = lex_norm(es)
    if not k:
        return
    cur = rec.eq.get(k)
    if cur is None:
        rec.eq[k] = {"es": es, "tipo": tipo, "conf": conf, "fuentes": {src}, "orden": order, "identico": ident, "nota": nota,
                     "propio": propio}
    else:
        cur["fuentes"].add(src)
        if CONF_RANK[conf] > CONF_RANK[cur["conf"]]:
            cur["conf"], cur["tipo"] = conf, tipo
        cur["orden"] = min(cur["orden"], order)
        if nota and not cur.get("nota"):
            cur["nota"] = nota


def _add_def(rec, text, src, truncated=False):
    k = lex_norm(text)
    if not k:
        return
    cur = rec.defs.get(k)
    if cur is None:
        rec.defs[k] = {"texto": text, "truncada": truncated, "fuentes": {src}}
    else:
        cur["fuentes"].add(src)


def _get(recs, variedad, lema, src, proper=False):
    key = (variedad, lex_norm(lema))
    rec = recs.get(key)
    if rec is None:
        rec = recs[key] = _Rec(variedad, lema)
    rec.common = rec.common or not proper
    if SRC_PRIORITY[src] > rec.src_prio:                # el lema mostrado es el de la fuente mas fiable
        rec.lema, rec.src_prio = lema, SRC_PRIORITY[src]
    rec.srcs.add(src)
    return rec


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_vocab(alderique, wiktionary, apertium):
    """Vocabulario castellano de referencia (de fuentes ESTRUCTURADAS) para distinguir palabras de definiciones."""
    vocab, proper = set(), set()
    for r in apertium:
        m = r["metadatos"]
        es = re.sub(r"^[\s,;:.]+|[\s,;:]+$", "", m.get("castellano", ""))
        if es:
            vocab.add(lex_norm(es))
            if m.get("nombre_propio"):
                proper.add(lex_norm(es))
    for r in wiktionary:
        m = r["metadatos"]
        for p in re.split(r"\s*[;,]\s*", m.get("castellano", "")):
            if p and nwords(p) <= 3:
                vocab.add(lex_norm(p))
    for e in alderique:
        for t in e["traducciones"]:
            if t["lengua_destino"] == "leonés" and nwords(e["palabra"]) <= 3:
                vocab.add(lex_norm(e["palabra"]))
            elif t["lengua_destino"] == "castellano" and nwords(t["texto"]) <= 3:
                vocab.add(lex_norm(t["texto"]))
    vocab.discard("")
    return vocab, proper


def load_stopwords(path) -> set:
    """Palabras gramaticales castellanas (una lista por linea; las lineas con # son comentarios)."""
    if not path:
        return set()
    with open(path, encoding="utf-8") as f:
        return {w.lower() for line in f if not line.lstrip().startswith("#") for w in line.split()}


def _is_function(es: str, stop: set) -> bool:
    toks = re.findall(r"[^\W\d_]+", (es or "").lower(), re.U)
    return bool(stop) and bool(toks) and all(t in stop for t in toks)


def build(wiktionary_path=None, alderique_path=None, pallabreiru_path=None, apertium_path=None, stats=None, stopwords=None):
    """Lee las fuentes (todas opcionales) y devuelve la lista de registros normalizados (dict) ordenada por lema.
    stopwords: conjunto de palabras gramaticales castellanas; los equivalentes formados solo por ellas se descartan."""
    st = stats if stats is not None else Counter()
    stop = set(stopwords or ())
    wik = _read_jsonl(wiktionary_path) if wiktionary_path else []
    ald = json.load(open(alderique_path, encoding="utf-8"))["entradas"] if alderique_path else []
    pal = json.load(open(pallabreiru_path, encoding="utf-8"))["entradas"] if pallabreiru_path else []
    ape = _read_jsonl(apertium_path) if apertium_path else []
    vocab, proper = build_vocab(ald, wik, ape)
    recs: dict = {}

    # ---- Wiktionary (leones)
    alts = []
    for r in wik:
        m = r["metadatos"]
        if not m.get("castellano") or not m.get("leones"):
            continue
        lema = enye(_sp(m["leones"]))
        if m.get("es_variante"):
            alts.append((lema, m))
            continue
        rec = _get(recs, "leonés", lema, "wiktionary")
        if m.get("categoria"):
            rec.pos.add(m["categoria"])
        if m.get("nota"):
            rec.nota.add(m["nota"])
        if m["leones"] != lema:
            rec.orig.add(m["leones"])
        rec.ids.append(("wiktionary", r["id"]))
        for i, es in enumerate(p for p in re.split(r"\s*;\s*", m["castellano"]) if p):
            tipo, conf = classify(lema, es, lex_norm(es) in vocab)
            _add_eq(rec, es, tipo, conf, "wiktionary", i, lex_norm(es) == lex_norm(lema), None)
        st["wiktionary_in"] += 1
    for lema, m in alts:                                   # variantes -> formas del lema principal (o registro propio)
        main = recs.get(("leonés", lex_norm(enye(m.get("variante_de", "")))))
        if main is not None:
            main.formas.add(lema)
            st["wiktionary_variant_merged"] += 1
        else:
            rec = _get(recs, "leonés", lema, "wiktionary")
            for i, es in enumerate(p for p in re.split(r"\s*;\s*", m["castellano"]) if p):
                tipo, conf = classify(lema, es, lex_norm(es) in vocab)
                _add_eq(rec, es, tipo, conf, "wiktionary", i, False)
            st["wiktionary_variant_own"] += 1

    # ---- L'Alderique (bidireccional)
    for e in ald:
        for t in e["traducciones"]:
            sentido = t.get("sentido") or 1
            if t["lengua_destino"] == "castellano":
                leon_raw, es_raw = e["palabra"], t["texto"]
            else:
                es_raw, leon_raw = e["palabra"], t["texto"]
            leon_raw, es_raw = _sp(leon_raw), _sp(es_raw)
            if not leon_raw or not es_raw:
                continue
            lema = enye(leon_raw)
            trunc = len(es_raw) >= TRUNC_LEN and not es_raw.rstrip().endswith((".", ")", "!", "?")) and nwords(es_raw) >= 4
            es_raw = es_raw.rstrip()
            rec = _get(recs, "leonés", lema, "alderique")
            rec.ids.append(("alderique", e["palabra"]))
            tipo, conf = classify(lema, es_raw, lex_norm(es_raw) in vocab)
            if tipo == "glosa":
                _add_def(rec, es_raw[:1].lower() + es_raw[1:], "alderique", trunc)
                st["alderique_glosa"] += 1
            else:
                parts = split_equivalents(es_raw)
                for j, p in enumerate(parts):
                    if _is_function(p, stop):
                        st["alderique_gramatical"] += 1
                        continue
                    _add_eq(rec, p, tipo, conf, "alderique", sentido * 10 + j, lex_norm(p) == lex_norm(lema))
            st["alderique_in"] += 1

    # ---- Pallabreiru
    for e in pal:
        lema_raw, fem, g1 = clean_leon(e["leones"])
        es_clean, g2, nota = clean_es(e["castellano"])
        if not lema_raw or not es_clean:
            st["pallabreiru_empty"] += 1
            continue
        es_proper = lex_norm(es_clean) in proper
        lema = enye(lower_first(lema_raw, es_proper))
        es_clean = lower_first(es_clean, es_proper)
        gender = g1 or g2
        rec = _get(recs, "leonés", lema, "pallabreiru", proper=es_proper)
        rec.ids.append(("pallabreiru", e["id"]))
        if "nn" in lema_raw.lower():
            rec.orig.add(lema_raw)
        if fem and not rec.fem:
            rec.fem = fem
        if gender:
            rec.gen.add(gender)
        if nota:
            rec.nota.add(nota)
        tipo, conf = classify(lema, es_clean, lex_norm(es_clean) in vocab)
        pos = infer_pos(lema, es_clean, gender) or ("adjetivo" if fem else None)
        if pos:
            rec.pos.add(pos)
        if tipo == "glosa":
            _add_def(rec, es_clean, "pallabreiru")
            st["pallabreiru_glosa"] += 1
        else:
            for j, p in enumerate(split_equivalents(es_clean)):
                if _is_function(p, stop):
                    st["pallabreiru_gramatical"] += 1
                    continue
                _add_eq(rec, p, tipo, conf, "pallabreiru", 100 + j, lex_norm(p) == lex_norm(lema), propio=es_proper)
        st["pallabreiru_in"] += 1

    # ---- Apertium (asturiano)
    for r in ape:
        m = r["metadatos"]
        es = re.sub(r"^[\s,;:.]+|[\s,;:]+$", "", m.get("castellano", ""))
        ast = re.sub(r"^[\s,;:.]+|[\s,;:]+$", "", m.get("asturiano", ""))
        es, ast = _sp(es), _sp(ast)
        if not es or not ast:
            st["apertium_empty"] += 1
            continue
        rec = _get(recs, "asturiano", ast, "apertium", proper=bool(m.get("nombre_propio")))
        if m.get("categoria"):
            rec.pos.add(m["categoria"])
        ident = lex_norm(es) == lex_norm(ast)
        _add_eq(rec, es, "expresion" if m.get("expresion") else "equivalente", "alta", "apertium", 0, ident)
        st["apertium_in"] += 1

    # ---- cierre: confianza por acuerdo entre fuentes, prioridad y salida
    out = []
    for (variedad, _), rec in recs.items():
        eqs = []
        for k, v in rec.eq.items():
            if len(v["fuentes"]) >= 2 and v["tipo"] != "glosa":
                v["conf"] = "alta"
            eqs.append(v)
        eqs.sort(key=lambda v: (-CONF_RANK[v["conf"]], -len(v["fuentes"]), v["orden"], v["es"]))
        defs = sorted(rec.defs.values(), key=lambda v: (-len(v["fuentes"]), v["texto"]))
        if not eqs and not defs:
            continue
        # una definicion cuyo texto coincide con un equivalente ya presente no aporta nada
        have = {lex_norm(v["es"]) for v in eqs}
        defs = [d for d in defs if lex_norm(d["texto"]) not in have]
        best = max((CONF_RANK[v["conf"]] for v in eqs), default=1)
        nsrc = len(rec.srcs)
        lema = lower_first(rec.lema) if rec.common else rec.lema      # 'Nel' (Manuel) + 'nel' (en el) -> 'nel'
        out.append({
            "schema": SCHEMA,
            "variedad": variedad,
            "lema": lema,
            "formas": sorted(rec.formas),
            "fem": rec.fem,
            "genero": " ".join(sorted({x for g in rec.gen for x in g.split()})) or None,
            "categoria": sorted(rec.pos)[0] if rec.pos else None,
            "nota": "; ".join(sorted(rec.nota)) or None,
            "equivalentes": [{"es": v["es"], "tipo": v["tipo"], "conf": v["conf"], "fuentes": sorted(v["fuentes"]),
                              "orden": v["orden"], "propio": v["propio"], "identico": v["identico"]} for v in eqs],
            "definiciones": [{"texto": d["texto"], "truncada": d["truncada"], "fuentes": sorted(d["fuentes"])} for d in defs],
            "conf": {3: "alta", 2: "media", 1: "baja"}[best],
            "prio": best * 100 + min(nsrc, 4) * 10 + max(SRC_PRIORITY[s] for s in rec.srcs),
            "fuentes": sorted(rec.srcs),
            "orig": sorted(rec.orig),
        })
    out.sort(key=lambda r: (r["variedad"], lex_norm(r["lema"]), r["lema"]))
    for i, r in enumerate(out, 1):
        r["id"] = f"lex-{i:06d}"
    return out


def write(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({"id": r["id"], **{k: v for k, v in r.items() if k != "id"}}, ensure_ascii=False) + "\n")


def report(records) -> dict:
    """Recuentos para la memoria del TFG."""
    rep = {"registros": len(records), "por_variedad": Counter(), "por_fuente": Counter(), "por_combinacion_de_fuentes": Counter(),
           "equivalentes": 0, "equivalentes_por_fuente": Counter(), "equivalentes_en_varias_fuentes": 0,
           "equivalentes_por_tipo": Counter(),
           "equivalentes_por_conf": Counter(), "solo_definicion": 0, "con_equivalente": 0, "multifuente": 0,
           "definiciones": 0, "definiciones_truncadas": 0, "equivalentes_identicos": 0}
    for r in records:
        rep["por_variedad"][r["variedad"]] += 1
        for s in r["fuentes"]:
            rep["por_fuente"][s] += 1
        rep["por_combinacion_de_fuentes"]["+".join(r["fuentes"])] += 1
        if len(r["fuentes"]) > 1:
            rep["multifuente"] += 1
        if r["equivalentes"]:
            rep["con_equivalente"] += 1
        else:
            rep["solo_definicion"] += 1
        for v in r["equivalentes"]:
            rep["equivalentes"] += 1
            rep["equivalentes_en_varias_fuentes"] += len(v["fuentes"]) > 1
            for src in v["fuentes"]:
                rep["equivalentes_por_fuente"][src] += 1
            rep["equivalentes_por_tipo"][v["tipo"]] += 1
            rep["equivalentes_por_conf"][v["conf"]] += 1
            rep["equivalentes_identicos"] += int(v["identico"])
        for d in r["definiciones"]:
            rep["definiciones"] += 1
            rep["definiciones_truncadas"] += int(d["truncada"])
    return {k: (dict(v) if isinstance(v, Counter) else v) for k, v in rep.items()}


def write_review(records, path, n=150, seed=7):
    """Hoja TSV con una muestra ESTRATIFICADA (solo leones) para que una persona valide la clasificacion.

    Columnas vacias a rellenar: `ok` (s/n) y `tipo_correcto` (equivalente/locucion/expresion/glosa).
    """
    import csv
    import random

    rnd = random.Random(seed)
    buckets = defaultdict(list)
    for r in records:
        if r["variedad"] != "leonés":
            continue
        if r["equivalentes"]:
            v = r["equivalentes"][0]
            buckets[(v["tipo"], v["conf"], len(r["fuentes"]) > 1)].append(r)
        else:
            buckets[("glosa", "baja", False)].append(r)
    per = max(1, n // max(1, len(buckets)))
    rows = []
    for key, items in sorted(buckets.items()):
        for r in rnd.sample(items, min(per, len(items))):
            v = r["equivalentes"][0] if r["equivalentes"] else None
            rows.append({"id": r["id"], "lema": r["lema"], "castellano": "; ".join(x["es"] for x in r["equivalentes"][:4]),
                         "definicion": " || ".join(d["texto"] for d in r["definiciones"][:2]),
                         "tipo": v["tipo"] if v else "glosa", "conf": r["conf"], "fuentes": "+".join(r["fuentes"]),
                         "ok": "", "tipo_correcto": ""})
    rnd.shuffle(rows)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return str(path)
