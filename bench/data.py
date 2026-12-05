"""Preparacion y carga de los conjuntos de datos.

Fuente principal del banco v3 (source: pairs): JSONL/TSV/CSV propio con columnas es, leon (e id opcional).
Son los pares 1-1 castellano / leones de El Prencipicu: se barajan con la semilla y se reparten en
  - validation (pocos) + screening (fase 1), y
  - evaluation (el resto, fase 2).
Fuente alternativa (source: flores_plus): FLORES+ castellano / asturiano, como en el banco v2.
"""
import csv
import hashlib
import json
import random
import unicodedata
from pathlib import Path

from bench.config import resolve, split_name

_ES_KEYS = ("es", "spa", "castellano", "source")
_LEON_KEYS = ("leon", "ast", "leones", "leonés", "target")


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", (s or "").strip())


def _pick(row: dict, keys):
    lowered = {k.strip().lower(): v for k, v in row.items() if k}
    for k in keys:
        if k in lowered:
            return lowered[k]
    raise KeyError(f"No se encuentra ninguna de las columnas {keys} en {list(lowered)}")


def read_pairs(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    elif suffix in (".tsv", ".csv"):
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ","))
    else:
        raise SystemExit(f"Formato no soportado: {suffix} (usa .tsv, .csv o .jsonl)")
    out = []
    for r in rows:
        p = {"es": _norm(_pick(r, _ES_KEYS)), "leon": _norm(_pick(r, _LEON_KEYS))}
        if r.get("id"):                      # se conserva el identificador propio del corpus (p. ej. prencipicu-c01-p001)
            p["id"] = str(r["id"])
        out.append(p)
    return out


def pair_id(es: str, leon: str) -> str:
    return hashlib.sha1(f"{es}\t{leon}".encode("utf-8")).hexdigest()[:10]


def prepare_pairs(cfg: dict, pairs_file: str | None = None) -> dict:
    dcfg = cfg["data"]
    src_path = resolve(pairs_file or dcfg["pairs_file"])
    if not src_path.exists():
        raise SystemExit(f"No existe {src_path}. Coloca ahi los pares revisados (columnas: es, leon).")
    raw = read_pairs(src_path)

    seen, pairs, stats = set(), [], {"input": len(raw), "empty": 0, "duplicates": 0, "identical": 0}
    for p in raw:
        if not p["es"] or not p["leon"]:
            stats["empty"] += 1
            continue
        key = (p["es"], p["leon"])
        if key in seen:
            stats["duplicates"] += 1
            continue
        seen.add(key)
        if dcfg.get("drop_identical", False) and p["es"] == p["leon"]:
            stats["identical"] += 1
            continue
        pairs.append({**p, "id": p.get("id") or pair_id(p["es"], p["leon"])})

    pairs.sort(key=lambda p: p["id"])
    random.Random(cfg["seed"]).shuffle(pairs)

    n_val, n_scr = dcfg["splits"]["validation"], dcfg["splits"]["screening"]
    if len(pairs) <= n_val + n_scr:
        raise SystemExit(f"Solo hay {len(pairs)} pares validos; se necesitan mas de {n_val + n_scr}.")
    splits = {
        "validation": pairs[:n_val],
        "screening": pairs[n_val:n_val + n_scr],
        "evaluation": pairs[n_val + n_scr:],
    }
    out_dir = resolve(dcfg["splits_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    ids = [p["id"] for p in pairs]
    if len(ids) != len(set(ids)):
        raise SystemExit("Hay identificadores repetidos en el fichero de pares")
    manifest = {
        "source": "pairs", "reference_variety": dcfg.get("reference_variety", "leonés (El Prencipicu, variedad cabreiresa)"),
        "identical_pairs": {k: sum(p["es"] == p["leon"] for p in v) for k, v in splits.items()},
        "source_file": str(src_path.name),
        "source_sha256": hashlib.sha256(src_path.read_bytes()).hexdigest(),
        "seed": cfg["seed"],
        "filtered": stats,
        "valid_pairs": len(pairs),
        "sizes": {k: len(v) for k, v in splits.items()},
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def load_split(cfg: dict, phase: str) -> list[dict]:
    path = resolve(cfg["data"]["splits_dir"]) / f"{split_name(phase)}.jsonl"
    if not path.exists():
        raise SystemExit(f"Falta {path}. Ejecuta primero `prepare-data`.")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def src_ref(pair: dict, direction: str) -> tuple[str, str]:
    return (pair["es"], pair["leon"]) if direction == "es2leon" else (pair["leon"], pair["es"])


# ---------------------------------------------------------------- FLORES+

_TEXT_COLS = ("text", "sentence", "sentences")
_SPLIT_ALIASES = {"dev": ("dev",), "devtest": ("devtest",)}


def _split_of_path(path: Path):
    """Deduce dev / devtest a partir de las partes de la ruta o del nombre (devtest se comprueba antes que dev)."""
    parts = [x.lower() for x in path.parts[-4:]] + [path.stem.lower()]
    for split in ("devtest", "dev"):
        for part in parts:
            toks = part.replace("-", "_").replace(".", "_").split("_")
            if split in toks or part == split:
                return split
    return None


def discover_flores(root: Path, src_code: str, tgt_code: str) -> dict:
    """Busca ficheros por lengua y particion bajo `root`: {split: {code: ruta}}. Admite parquet, jsonl, json, tsv/csv y .dev/.devtest."""
    found = {"dev": {}, "devtest": {}}
    for code in (src_code, tgt_code):
        for path in sorted(root.rglob("*")):
            if not path.is_file() or code not in "/".join(path.parts[-4:]):
                continue
            if path.suffix.lower() not in (".parquet", ".jsonl", ".json", ".tsv", ".csv", ".dev", ".devtest", ".txt"):
                continue
            split = _split_of_path(path)
            if path.suffix.lower() in (".dev", ".devtest"):
                split = path.suffix.lower().lstrip(".")
            if split:
                found[split].setdefault(code, path)
    return found


def _read_flores_file(path: Path) -> list[dict]:
    """Devuelve [{id, text}] con id = columna `id` si existe, si no el numero de fila."""
    suffix = path.suffix.lower()
    if suffix in (".dev", ".devtest", ".txt"):
        lines = path.read_text(encoding="utf-8").splitlines()
        return [{"id": i, "text": _norm(t)} for i, t in enumerate(lines)]
    if suffix == ".parquet":
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data.get("rows") or data.get("data")
    elif suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ","))
    out = []
    for i, r in enumerate(rows):
        low = {str(k).lower(): v for k, v in r.items()}
        col = next((c for c in _TEXT_COLS if c in low), None)
        if col is None:
            raise SystemExit(f"{path}: no hay columna de texto entre {_TEXT_COLS}; columnas: {list(low)}")
        out.append({"id": low.get("id", i), "text": _norm(str(low[col]))})
    return out


def download_flores(cfg: dict, dest: Path) -> Path:
    """Descarga solo los ficheros de las dos lenguas. FLORES+ es un dataset con acceso restringido: hace falta HF_TOKEN
    y haber aceptado las condiciones en https://huggingface.co/datasets/openlanguagedata/flores_plus."""
    import os
    from huggingface_hub import snapshot_download
    fc = cfg["data"]["flores"]
    codes = (fc["src_code"], fc["tgt_code"])
    path = snapshot_download(repo_id=fc["repo"], repo_type="dataset", local_dir=str(dest),
                             allow_patterns=[f"*{c}*" for c in codes] + ["README*", "*.md"],
                             token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"))
    return Path(path)


def prepare_flores(cfg: dict, source_dir: str | None = None) -> dict:
    fc = cfg["data"]["flores"]
    src_code, tgt_code = fc["src_code"], fc["tgt_code"]
    root = resolve(source_dir or fc.get("local_dir", "data/flores_plus"))
    found = discover_flores(root, src_code, tgt_code) if root.exists() else {"dev": {}, "devtest": {}}
    if not all(len(found[s]) == 2 for s in ("dev", "devtest")):
        print(f"[flores] no encuentro los ficheros en {root}; descargando de {fc['repo']}...")
        root.mkdir(parents=True, exist_ok=True)
        download_flores(cfg, root)
        found = discover_flores(root, src_code, tgt_code)
    missing = [(s, c) for s in ("dev", "devtest") for c in (src_code, tgt_code) if c not in found[s]]
    if missing:
        raise SystemExit(f"Faltan ficheros FLORES+ {missing} bajo {root}. Descargalos a mano de "
                         f"https://huggingface.co/datasets/{fc['repo']} (acepta las condiciones) y vuelve a ejecutar "
                         f"`prepare-data --source-dir <carpeta>`.")

    pools, files_used = {}, {}
    for split in ("dev", "devtest"):
        es_rows = _read_flores_file(found[split][src_code])
        ast_rows = _read_flores_file(found[split][tgt_code])
        if len(es_rows) != len(ast_rows):
            raise SystemExit(f"FLORES+ {split}: {len(es_rows)} frases en {src_code} y {len(ast_rows)} en {tgt_code}")
        by_id = {r["id"]: r["text"] for r in ast_rows}
        pairs, bad = [], 0
        for r in es_rows:
            ast = by_id.get(r["id"])
            if ast is None:                       # ids distintos: se alinea por posicion solo si TODAS las filas coinciden en orden
                bad += 1
                continue
            pairs.append({"flores_id": r["id"], "es": r["text"], "leon": ast})
        if bad:
            if bad == len(es_rows):
                pairs = [{"flores_id": a["id"], "es": a["text"], "leon": b["text"]} for a, b in zip(es_rows, ast_rows)]
                print(f"[flores] {split}: los ids no coinciden; se alinea por posicion")
            else:
                raise SystemExit(f"FLORES+ {split}: {bad} ids sin pareja")
        for p in pairs:
            p["id"] = f"{split}-{p['flores_id']}"
        pools[split] = [p for p in pairs if p["es"] and p["leon"]]
        files_used[split] = {c: str(found[split][c].relative_to(root)) for c in (src_code, tgt_code)}

    n_val, n_scr = cfg["data"]["splits"]["validation"], cfg["data"]["splits"]["screening"]
    dev = list(pools["dev"])
    if len(dev) < n_val + n_scr:
        raise SystemExit(f"dev solo tiene {len(dev)} frases")
    random.Random(cfg["seed"]).shuffle(dev)
    splits = {"validation": dev[:n_val], "screening": dev[n_val:n_val + n_scr], "evaluation": pools["devtest"]}
    out_dir = resolve(cfg["data"]["splits_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    ident = {k: sum(p["es"] == p["leon"] for p in v) for k, v in splits.items()}
    manifest = {
        "source": "flores_plus", "repo": fc["repo"], "codes": [src_code, tgt_code], "files": files_used,
        "file_sha256": {s: {c: hashlib.sha256((root / files_used[s][c]).read_bytes()).hexdigest()
                            for c in (src_code, tgt_code)} for s in files_used},
        "seed": cfg["seed"], "sizes": {k: len(v) for k, v in splits.items()}, "identical_pairs": ident,
        "valid_pairs": sum(len(v) for v in splits.values()),
        "filtered": {"note": "FLORES+ no se filtra (se conserva la linea base de copia como control)"},
        "reference_variety": "asturiano (proxy del leones)",
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def prepare(cfg: dict, pairs_file: str | None = None, source_dir: str | None = None) -> dict:
    source = cfg["data"].get("source", "flores_plus")
    if pairs_file or source == "pairs":
        return prepare_pairs(cfg, pairs_file)
    return prepare_flores(cfg, source_dir)
