"""Metricas del TFG: chrF++ (principal), BLEU y TER con SacreBLEU a nivel de corpus, linea base de copia,
contrastes de significacion pareados, COMET (solo leon->castellano), formato, tiempos y estabilidad entre ejecuciones.

Contrastes (los dos que implementa SacreBLEU, `sacrebleu.significance.PairedTest`), siempre sobre chrF++ y sobre las
MISMAS oraciones en los dos sistemas:
  * bootstrap pareado (`bs`, Koehn 2004): B = metrics.bootstrap_samples remuestras con reemplazo; da ademas la media y el
    intervalo de confianza del 95 % de cada sistema;
  * aleatorizacion aproximada (`ar`, Riezler y Maxwell 2005): metrics.ar_trials permutaciones que intercambian al azar
    las salidas de ambos sistemas oracion a oracion.
H0 en ambos: los dos sistemas tienen la misma calidad (diferencia de chrF++ = 0); contraste bilateral.
Los p-valores de cada familia de comparaciones se corrigen con Holm-Bonferroni. Ver docs/ESTADISTICA.md.

El banco SOLO mide: no aplica umbrales, no descarta modelos y no elige configuraciones.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
from sacrebleu.metrics import BLEU, CHRF, TER

from bench.config import DIRECTIONS, phase_dir, rag_arms, split_model_name
from bench.data import load_split, src_ref
from bench.runner import read_records

METRICS = ("chrf_pp", "bleu", "ter")


def score_corpus(hyps, refs):
    chrf, bleu, ter = CHRF(word_order=2), BLEU(), TER()
    out = {
        "chrf_pp": chrf.corpus_score(hyps, [refs]).score,
        "bleu": bleu.corpus_score(hyps, [refs]).score,
        "ter": ter.corpus_score(hyps, [refs]).score,
    }
    sigs = {"chrf_pp": str(chrf.get_signature()), "bleu": str(bleu.get_signature()), "ter": str(ter.get_signature())}
    return out, sigs


def holm(pvals):
    """Correccion de Holm-Bonferroni; None se respeta. Devuelve p ajustados en el mismo orden."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    order = sorted(idx, key=lambda i: pvals[i])
    adj, running = [None] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvals[i]))
        adj[i] = running
    return adj


def paired_tests(hyps_a, hyps_b, refs, n_boot=1000, n_ar=10000):
    """Contrastes pareados de chrF++ de B frente a A. Devuelve un dict con:
    chrf_a, chrf_b, delta (= B - A), p_bs (bootstrap pareado), p_ar (aleatorizacion aproximada),
    ci_a y ci_b = [inferior, superior] del IC 95 % bootstrap de cada sistema.
    Si las dos salidas son identicas no hay nada que contrastar: p = 1 (sacrebleu daria 1/(n+1), un artefacto)."""
    from sacrebleu.significance import PairedTest
    hyps_a, hyps_b = list(hyps_a), list(hyps_b)
    out = {}
    if hyps_a == hyps_b:
        sc = float(CHRF(word_order=2).corpus_score(hyps_a, [refs]).score)
        out.update(chrf_a=sc, chrf_b=sc, delta=0.0, p_bs=1.0, p_ar=1.0)
        n_ar = 0
    r = PairedTest([("A", hyps_a), ("B", hyps_b)], {"chrf_pp": CHRF(word_order=2)}, [refs],
                   test_type="bs", n_samples=n_boot, n_jobs=1)()[1]
    a, b = r[next(k for k in r if k != "System")]
    out.setdefault("chrf_a", float(a.score))
    out.setdefault("chrf_b", float(b.score))
    out.setdefault("delta", float(b.score - a.score))
    out.setdefault("p_bs", None if b.p_value is None else float(b.p_value))
    out["ci_a"] = [float(a.mean - a.ci), float(a.mean + a.ci)]
    out["ci_b"] = [float(b.mean - b.ci), float(b.mean + b.ci)]
    if n_ar:
        r = PairedTest([("A", hyps_a), ("B", hyps_b)], {"chrf_pp": CHRF(word_order=2)}, [refs],
                       test_type="ar", n_samples=n_ar, n_jobs=1)()[1]
        b = r[next(k for k in r if k != "System")][1]
        out["p_ar"] = None if b.p_value is None else float(b.p_value)
    return out


def paired_compare(hyps_a, hyps_b, refs, n_samples):
    """Compatibilidad con el banco v2: (chrF++ A, chrF++ B, p del bootstrap pareado)."""
    t = paired_tests(hyps_a, hyps_b, refs, n_samples, 0)
    return t["chrf_a"], t["chrf_b"], t["p_bs"]


def _job(args):
    key, a, b, refs, n_boot, n_ar = args
    os.environ.setdefault("SACREBLEU_SEED", "12345")       # remuestreo reproducible
    return key, paired_tests(a, b, refs, n_boot, n_ar)


def run_tests(jobs, n_boot, n_ar, n_proc=0):
    """jobs: {clave: (hyps_a, hyps_b, refs)} -> {clave: resultado}. En paralelo por procesos (cada contraste es independiente)."""
    items = [(k, a, b, refs, n_boot, n_ar) for k, (a, b, refs) in jobs.items()]
    n_proc = n_proc or os.cpu_count() or 1
    if n_proc <= 1 or len(items) <= 2:
        return dict(_job(it) for it in items)
    import multiprocessing as mp
    with ProcessPoolExecutor(min(n_proc, len(items)), mp_context=mp.get_context("spawn")) as ex:
        return dict(ex.map(_job, items, chunksize=1))


def comet_scores(cfg, srcs, hyps, refs):
    """Devuelve la puntuacion de sistema COMET o None si no esta disponible."""
    mcfg = cfg["metrics"]["comet"]
    if not mcfg.get("enabled", True):
        return None
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError:
        return None
    global _COMET
    if "_COMET" not in globals():
        _COMET = load_from_checkpoint(download_model(mcfg["model"]))     # se carga una sola vez por evaluacion
    data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)]
    import torch
    out = _COMET.predict(data, batch_size=mcfg.get("batch_size", 16), gpus=1 if torch.cuda.is_available() else 0)
    return float(out.system_score)


def _mean_std(values):
    """Media y desviacion tipica muestral; con una sola ejecucion la desviacion es None (no se muestra ±)."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None)


def _dist(values):
    vals = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(vals):
        return None
    return {"mean": float(vals.mean()), "median": float(np.median(vals)), "p95": float(np.percentile(vals, 95)),
            "max": float(vals.max()), "n": int(len(vals))}


def evaluate_phase(cfg, phase, models=None, with_comet=True):
    pairs = load_split(cfg, phase)
    root = phase_dir(cfg, phase)
    mcfg = cfg["metrics"]
    alpha, n_boot, n_ar = mcfg["alpha"], mcfg["bootstrap_samples"], mcfg.get("ar_trials", 10000)
    result = {"phase": phase, "n_pairs": len(pairs), "alpha": alpha, "bootstrap_samples": n_boot, "ar_trials": n_ar,
              "rag_arms": rag_arms(cfg), "baseline": {}, "models": {}, "signatures": {}}
    refs_by_dir, srcs_by_dir = {}, {}
    hyps_store = {}         # (modelo, direccion) -> (k, hipotesis) de la ejecucion con menor k
    jobs = {}

    for d in DIRECTIONS:
        srcs = [src_ref(p, d)[0] for p in pairs]
        refs = [src_ref(p, d)[1] for p in pairs]
        refs_by_dir[d], srcs_by_dir[d] = refs, srcs
        base, sigs = score_corpus(srcs, refs)
        result["baseline"][d] = base
        result["signatures"] = sigs

    model_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name != "figures") if root.exists() else []
    for mdir in model_dirs:
        name = mdir.name
        if models and name not in models:
            continue
        meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8")) if (mdir / "meta.json").exists() else {}
        timing = json.loads((mdir / "timing.json").read_text(encoding="utf-8")) if (mdir / "timing.json").exists() else {}
        base_model, arm = split_model_name(name)
        spec = meta.get("spec", {})
        entry = {"base_model": base_model, "rag_arm": arm, "kind": spec.get("kind"), "backend": spec.get("backend"),
                 "memory": meta.get("memory", {}), "backend_info": meta.get("backend_info", {}),
                 "precision": meta.get("precision"), "batch_size": meta.get("batch_size"),
                 "concurrency": meta.get("concurrency"), "generation": meta.get("generation"), "timing": timing, "directions": {}}
        for d in DIRECTIONS:
            runs, hyps_by_run = {}, {}
            for rf in sorted((mdir / d).glob("run*.jsonl")) if (mdir / d).exists() else []:
                k = int(rf.stem.removeprefix("run"))
                recs = read_records(rf)
                ok = [recs[p["id"]] for p in pairs if p["id"] in recs and not recs[p["id"]].get("error")]
                if not ok:
                    continue
                hyps = [recs[p["id"]]["hyp"] if p["id"] in recs and not recs[p["id"]].get("error") else ""
                        for p in pairs]
                sc, _ = score_corpus(hyps, refs_by_dir[d])
                sc["n_ok"], sc["n_total"] = len(ok), len(pairs)
                hyps_by_run[k] = hyps
                if (name, d) not in hyps_store or k < hyps_store[(name, d)][0]:
                    hyps_store[(name, d)] = (k, hyps)
                jobs[("copy", name, d, k)] = (srcs_by_dir[d], hyps, refs_by_dir[d])
                sc["format_rate"] = float(np.mean([r["format_ok"] for r in ok]))
                lat1 = [r["latency_s"] for r in ok if r.get("latency_s") is not None and (r.get("batch") or 1) == 1]
                sc["latency_s"] = float(np.mean(lat1)) if lat1 else None      # latencia interactiva: solo con lote/concurrencia 1
                sc["latency_dist"] = _dist(lat1)
                sc["request_s"] = _dist([r.get("latency_s") for r in ok])     # duracion de cada peticion o lote, tal como se ejecuto
                sc["rag_s"] = _dist([r.get("rag_s") for r in ok])
                for tk in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
                    vals = [r[tk] for r in ok if r.get(tk) is not None]
                    sc[tk] = int(sum(vals)) if vals else None
                rv = [r.get("reasoning_tokens") or r.get("reasoning_chars") for r in ok]
                sc["reasoning_per_sentence"] = float(np.mean([v or 0 for v in rv])) if any(rv) else None
                sc["reasoning_unit"] = "tokens" if any(r.get("reasoning_tokens") for r in ok) else ("caracteres" if any(rv) else None)
                sc["truncated"] = sum(1 for r in ok if r.get("finish_reason") in ("length", "MAX_TOKENS"))
                if with_comet and d == "leon2es":
                    sc["comet"] = comet_scores(cfg, srcs_by_dir[d], hyps, refs_by_dir[d])
                runs[k] = sc
            if not runs:
                continue
            agg = {"n_runs": len(runs)}
            agg["reasoning_unit"] = next(iter(runs.values())).get("reasoning_unit")
            agg["truncated"] = int(sum(r.get("truncated") or 0 for r in runs.values()))
            for m in (*METRICS, "format_rate", "latency_s", "comet", "n_ok", "reasoning_per_sentence"):
                mean, std = _mean_std([r.get(m) for r in runs.values()])
                agg[m] = {"mean": mean, "std": std}
            for m in ("request_s", "latency_dist"):
                ds = [r[m] for r in runs.values() if r.get(m)]
                agg[m] = {kk: float(np.mean([x[kk] for x in ds])) for kk in ("mean", "median", "p95", "max")} if ds else None
            t_runs = [v["s_per_sentence"] for v in timing.get(d, {}).values() if v.get("s_per_sentence")]
            agg["s_per_sentence_throughput"] = {"mean": float(np.mean(t_runs)) if t_runs else None, "std": None}
            agg["delta_chrf_vs_copy"] = agg["chrf_pp"]["mean"] - result["baseline"][d]["chrf_pp"]
            if len(hyps_by_run) > 1:        # estabilidad entre ejecuciones (APIs)
                hs = list(hyps_by_run.values())
                same = [len({h[i] for h in hs}) == 1 for i in range(len(pairs))]
                agg["stability"] = {"identical_rate": float(np.mean(same)),
                                    "chrf_pp_range": float(max(r["chrf_pp"] for r in runs.values()) - min(r["chrf_pp"] for r in runs.values()))}
            entry["directions"][d] = {"runs": runs, "aggregate": agg}
        if entry["directions"]:
            result["models"][name] = entry

    comps = _plan_comparisons(result, hyps_store)
    for i, c in enumerate(comps):
        d = c["direction"]
        jobs[("cmp", i)] = (hyps_store[(c["a"], d)][1], hyps_store[(c["b"], d)][1], refs_by_dir[d])
    tests = run_tests(jobs, n_boot, n_ar, int(mcfg.get("jobs", 0) or 0))

    # sistema frente a la copia del origen: por ejecucion; Holm sobre la primera ejecucion de cada modelo, por direccion
    for name, e in result["models"].items():
        for d, v in e["directions"].items():
            for k, sc in v["runs"].items():
                t = tests[("copy", name, d, k)]
                sc.update(p_vs_copy=t["p_bs"], p_vs_copy_ar=t["p_ar"], chrf_pp_ci95=t["ci_b"])
            first = v["runs"][min(v["runs"])]
            v["aggregate"]["chrf_pp_ci95"] = first["chrf_pp_ci95"]
    for d in DIRECTIONS:
        names = [n for n, e in result["models"].items() if d in e["directions"]]
        firsts = [result["models"][n]["directions"][d]["runs"] for n in names]
        firsts = [r[min(r)] for r in firsts]
        for key, src in (("p_vs_copy_holm", "p_vs_copy"), ("p_vs_copy_ar_holm", "p_vs_copy_ar")):
            for n, adj in zip(names, holm([f[src] for f in firsts])):
                result["models"][n]["directions"][d]["aggregate"][key] = adj
        for n in names:
            ag = result["models"][n]["directions"][d]["aggregate"]
            ag["beats_copy"] = bool(ag["delta_chrf_vs_copy"] > 0 and ag["p_vs_copy_holm"] is not None and ag["p_vs_copy_holm"] < alpha)

    for i, c in enumerate(comps):
        t = tests[("cmp", i)]
        c.update(chrf_a=t["chrf_a"], chrf_b=t["chrf_b"], delta_chrf=t["delta"], ci_a=t["ci_a"], ci_b=t["ci_b"],
                 p=t["p_bs"], p_ar=t["p_ar"])
    for fam in {c["family"] for c in comps}:
        for d in DIRECTIONS:
            rows = [c for c in comps if c["family"] == fam and c["direction"] == d]
            for r, a1, a2 in zip(rows, holm([r["p"] for r in rows]), holm([r["p_ar"] for r in rows])):
                r["p_holm"], r["p_ar_holm"] = a1, a2
                r["significant"] = bool(a1 is not None and a1 < alpha)
                r["significant_ar"] = bool(a2 is not None and a2 < alpha)
    result["comparisons"] = comps
    result["precisions"] = sorted({e.get("precision") or "?" for e in result["models"].values()})

    with open(root / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    return result


def _plan_comparisons(result, hyps_store):
    """Comparaciones pareadas (chrF++), con Holm dentro de cada (familia, direccion). Δ = B − A siempre.
       - rag_vs_base:   A = <modelo> sin RAG,  B = <modelo>+rag-<brazo>            (Δ = con RAG − sin RAG)
       - rag_arm_vs_arm: A y B = dos brazos del mismo modelo (ablacion entre fuentes)
       - model_vs_best: A = modelo sin RAG con mayor chrF++ de esa direccion, B = cada otro modelo sin RAG
         (solo es una referencia para el contraste; el banco no selecciona nada)
       Se usa la ejecucion de menor numero de cada sistema."""
    out = []
    for d in DIRECTIONS:
        have = sorted(n for (n, dd) in hyps_store if dd == d)
        by_base = {}
        for n in have:
            b, arm = split_model_name(n)
            by_base.setdefault(b, {})[arm] = n
        for b, arms in sorted(by_base.items()):
            if None in arms:
                out += [{"direction": d, "family": "rag_vs_base", "model": b, "a": arms[None], "b": n}
                        for arm, n in sorted(arms.items(), key=lambda kv: str(kv[0])) if arm]
            rag = sorted(a for a in arms if a)
            out += [{"direction": d, "family": "rag_arm_vs_arm", "model": b, "a": arms[x], "b": arms[y]}
                    for x, y in combinations(rag, 2)]
        plain = [n for n in have if split_model_name(n)[1] is None]
        if len(plain) > 1:
            best = max(plain, key=lambda n: result["models"][n]["directions"][d]["aggregate"]["chrf_pp"]["mean"])
            out += [{"direction": d, "family": "model_vs_best", "model": n, "a": best, "b": n} for n in plain if n != best]
    return out
