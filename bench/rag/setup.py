"""Construccion de las bases del RAG para la ablacion: un lexico y una base por brazo (bench.yaml > rag.arms).

Cada brazo se construye SOLO con sus fuentes (p. ej. `pallabreiru`, `alderique`, `ambas`), de modo que ninguna
informacion de la otra fuente (lemas, genero, notas) se cuela en el brazo de una sola fuente.
Por cada brazo:  data/fuentes/lexico_<brazo>.jsonl  (lexico normalizado, esquema lexico-norm-1)
                 data/rag/<brazo>/entries.jsonl      (base de conocimiento que usa el recuperador)
y un informe comun  data/rag/setup_report.json  con los recuentos para la memoria (entradas por fuente,
descartes por palabras gramaticales, fusion entre fuentes y filtro anti-fuga frente a los conjuntos de evaluacion).
"""
import json
import shutil
from collections import Counter
from pathlib import Path

from bench.config import arm_cfg, rag_arms, resolve
from bench.rag import kb, lexnorm
from bench.rag.leak import LeakGuard
from bench.rag.text import tokens

LEAK_MIN_TOKENS = 5       # las locuciones cortas pueden coincidir con el texto sin ser una fuga


def _drop_leaks(records, guard, st):
    """Quita equivalentes, definiciones y lemas largos que coinciden con oraciones de validacion/criba/evaluacion."""
    out = []
    for r in records:
        def leak(t):
            return len(tokens(t)) >= LEAK_MIN_TOKENS and guard.is_leak(t)
        if leak(r["lema"]):
            st["fuga_lema"] += 1
            continue
        eqs = [v for v in r["equivalentes"] if not leak(v["es"])]
        defs = [d for d in r["definiciones"] if not leak(d["texto"])]
        st["fuga_equivalente"] += len(r["equivalentes"]) - len(eqs)
        st["fuga_definicion"] += len(r["definiciones"]) - len(defs)
        if not eqs and not defs:
            continue
        out.append({**r, "equivalentes": eqs, "definiciones": defs})
    return out


def setup(cfg, paths: dict, out_dir="data/fuentes") -> dict:
    """paths: {fuente: ruta} con las fuentes disponibles (alderique, pallabreiru, y opcionalmente wiktionary, apertium)."""
    arms = rag_arms(cfg)
    if not arms:
        raise SystemExit("bench.yaml no define rag.arms")
    stop = lexnorm.load_stopwords(resolve(cfg["rag"]["stopwords_file"])) if cfg["rag"].get("stopwords_file") else set()
    guard, n_eval = LeakGuard.from_splits(cfg)
    if not n_eval:
        raise SystemExit("Ejecuta antes `prepare-data`: el filtro anti-fuga necesita los conjuntos de evaluacion.")
    out_dir = resolve(out_dir)
    report = {"stopwords": len(stop), "eval_sentences_checked": n_eval, "arms": {}}
    for arm, sources in arms.items():
        missing = [s for s in sources if not paths.get(s)]
        if missing:
            raise SystemExit(f"Brazo `{arm}`: faltan las fuentes {missing} (opciones --alderique / --pallabreiru ...)")
        st = Counter()
        recs = lexnorm.build(**{f"{s}_path": paths[s] for s in sources}, stats=st, stopwords=stop)
        recs = _drop_leaks(recs, guard, st)
        lex_path = out_dir / f"lexico_{arm}.jsonl"
        lexnorm.write(recs, lex_path)
        acfg = arm_cfg(cfg, arm)
        kdir = kb.kb_dir(acfg)
        if kdir.exists():
            shutil.rmtree(kdir)          # la base de un brazo se reconstruye entera (reproducible)
        ing = kb.ingest(acfg, [str(lex_path)], "auto", exclude_eval=False)
        report["arms"][arm] = {"sources": list(sources), "lexicon_file": str(lex_path.relative_to(resolve("."))),
                               "entrada_y_descartes": dict(st), "lexico": lexnorm.report(recs), "ingesta": ing,
                               "base": kb.stats(acfg)}
        print(f"[rag-setup] {arm}: {len(recs)} lemas -> {kdir}")
    rp = kb.kb_dir(cfg) / "setup_report.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
