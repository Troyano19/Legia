"""Genera summary.csv, comparisons.csv y report.md a partir de metrics.json. Solo presenta lo medido."""
import csv
import json

from bench.config import DIRECTIONS, phase_dir

DIR_TITLE = {"es2leon": "Castellano → Leonés", "leon2es": "Leonés → Castellano"}
FAM_TITLE = {"rag_vs_base": "Efecto del RAG: cada brazo frente a sin RAG (A = sin RAG, B = con RAG; Δ = con RAG − sin RAG)",
             "rag_arm_vs_arm": "Ablación entre fuentes del RAG (A y B = brazos del mismo modelo)",
             "model_vs_best": "Cada modelo frente al de mayor chrF++ (ambos sin RAG; A = mayor chrF++, B = modelo)"}


def _fmt(m, digits=2):
    """media ± desviacion entre ejecuciones; sin ± si solo hay una ejecucion (modelos locales, deterministas)."""
    if not m or m.get("mean") is None:
        return "–"
    if m.get("std") is None:
        return f"{m['mean']:.{digits}f}"
    return f"{m['mean']:.{digits}f} ± {m['std']:.{digits}f}"


def _p(v):
    return "–" if v is None else ("<0.001" if v < 0.001 else f"{v:.3f}")


def _num(v, digits=2):
    return "–" if v is None else f"{v:.{digits}f}"


def _mem(entry):
    mem = entry.get("memory", {})
    v = mem.get("gpu_peak_gb") or mem.get("rss_gb")
    return f"{v:.1f}" if v else "–"


def _latency_table(cfg):
    """Latencia interactiva (fase `latency`, lote 1) por modelo y direccion, si existe: {(modelo, dir): dist}."""
    p = phase_dir(cfg, "latency") / "metrics.json"
    if not p.exists():
        return {}
    lat = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for n, e in lat["models"].items():
        for d, v in e["directions"].items():
            if v["aggregate"].get("latency_dist"):
                out[(n, d)] = v["aggregate"]["latency_dist"]
    return out


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def write_report(cfg, phase):
    root = phase_dir(cfg, phase)
    data = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    lat = _latency_table(cfg) if phase != "latency" else {}
    alpha = data["alpha"]
    csv_rows = []
    lines = [f"# Resultados LEGIA — fase `{phase}`", "",
             f"Pares evaluados: {data['n_pairs']} (El Prencipicu, referencias en leonés) · α = {alpha} · "
             f"bootstrap pareado con B = {data.get('bootstrap_samples')} remuestras · aleatorización aproximada con "
             f"{data.get('ar_trials')} permutaciones · corrección de Holm.", "",
             "Los modelos locales son deterministas (temperatura 0): una ejecución, sin ±. Los modelos por API se ejecutan "
             "3 veces: media ± desviación típica muestral entre ejecuciones. `RAG`: – = sin RAG; si no, el brazo de la ablación.",
             "Este informe solo recoge mediciones: no aplica umbrales ni descarta o selecciona modelos.", ""]
    for d in DIRECTIONS:
        base = data["baseline"][d]
        lines += [f"## {DIR_TITLE[d]}", "",
                  f"Línea base de copia (devolver el origen sin traducir): chrF++ {base['chrf_pp']:.2f} · BLEU {base['bleu']:.2f} · "
                  f"TER {base['ter']:.2f}", ""]
        ordered = sorted(((n, e) for n, e in data["models"].items() if d in e["directions"]),
                         key=lambda kv: (kv[1].get("base_model") or kv[0], kv[1].get("rag_arm") or ""))
        header = ["Modelo", "RAG", "chrF++", "IC 95 %", "BLEU", "TER", "Δ copia", "p copia (bs / ar, Holm)"]
        if d == "leon2es":
            header.append("COMET")
        header += ["Formato OK", "Ejec.", "Cobertura"]
        rows, trows, srows = [], [], []
        for name, e in ordered:
            ag, runs = e["directions"][d]["aggregate"], e["directions"][d]["runs"]
            n_total = next(iter(runs.values()))["n_total"]
            ci = ag.get("chrf_pp_ci95")
            cells = [e.get("base_model") or name, e.get("rag_arm") or "–", _fmt(ag["chrf_pp"]),
                     f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "–", _fmt(ag["bleu"]), _fmt(ag["ter"]),
                     f"{ag['delta_chrf_vs_copy']:+.2f}", f"{_p(ag.get('p_vs_copy_holm'))} / {_p(ag.get('p_vs_copy_ar_holm'))}"]
            if d == "leon2es":
                cells.append(_fmt(ag["comet"], 3))
            cells += [f"{ag['format_rate']['mean'] * 100:.0f}%", str(len(runs)), f"{ag['n_ok']['mean']:.0f}/{n_total}"]
            rows.append(cells)
            li = ag.get("latency_dist") if phase == "latency" else lat.get((name, d))
            rq = ag.get("request_s") or {}
            thr = (ag.get("s_per_sentence_throughput") or {}).get("mean")
            trows.append([e.get("base_model") or name, e.get("rag_arm") or "–",
                          _num(li and li["mean"]), _num(li and li["median"]), _num(li and li["p95"]),
                          _num(rq.get("mean")), _num(rq.get("median")), _num(rq.get("p95")), _num(thr),
                          str(e.get("concurrency") or e.get("batch_size") or "–"), e.get("precision") or "–", _mem(e),
                          (_num((ag.get("reasoning_per_sentence") or {}).get("mean"), 0) + f" {ag.get('reasoning_unit') or ''}").strip()
                          if (ag.get("reasoning_per_sentence") or {}).get("mean") else "–",
                          str(ag.get("truncated") or 0)])
            st = ag.get("stability")
            if st:
                srows.append([e.get("base_model") or name, e.get("rag_arm") or "–", str(len(runs)),
                              _num(ag["chrf_pp"]["std"]), _num(st["chrf_pp_range"]), f"{st['identical_rate'] * 100:.1f}%"])
            csv_rows.append({
                "direction": d, "model": e.get("base_model") or name, "rag_arm": e.get("rag_arm") or "", "system": name,
                "kind": e.get("kind"), "backend": e.get("backend"), "runs": len(runs),
                "chrf_pp_mean": ag["chrf_pp"]["mean"], "chrf_pp_std": ag["chrf_pp"]["std"],
                "chrf_pp_ci95_low": ci[0] if ci else None, "chrf_pp_ci95_high": ci[1] if ci else None,
                "bleu_mean": ag["bleu"]["mean"], "bleu_std": ag["bleu"]["std"],
                "ter_mean": ag["ter"]["mean"], "ter_std": ag["ter"]["std"], "comet_mean": ag["comet"]["mean"],
                "delta_chrf_vs_copy": ag["delta_chrf_vs_copy"], "p_vs_copy_bs_holm": ag.get("p_vs_copy_holm"),
                "p_vs_copy_ar_holm": ag.get("p_vs_copy_ar_holm"), "format_rate": ag["format_rate"]["mean"],
                "latency_mean_s": li and li["mean"], "latency_median_s": li and li["median"], "latency_p95_s": li and li["p95"],
                "request_mean_s": rq.get("mean"), "request_median_s": rq.get("median"), "request_p95_s": rq.get("p95"),
                "throughput_s_per_sentence": thr, "concurrency": e.get("concurrency"), "batch_size": e.get("batch_size"),
                "precision": e.get("precision"), "memory_gb": _mem(e),
                "identical_rate_between_runs": st["identical_rate"] if st else None,
                "reasoning_per_sentence": (ag.get("reasoning_per_sentence") or {}).get("mean"),
                "reasoning_unit": ag.get("reasoning_unit"), "truncated_at_max_new_tokens": ag.get("truncated"),
                "n_ok": ag["n_ok"]["mean"], "n_total": n_total})
        lines += ["### Calidad", ""] + _table(header, rows)
        lines += ["### Tiempos (solo mediciones)", ""] + _table(
            ["Modelo", "RAG", "Latencia media s", "mediana", "p95", "Petición media s", "mediana", "p95", "Rendim. s/or.",
             "Conc./lote", "Precisión", "Mem. GB", "Razonamiento/oración", "Cortadas"], trows)
        if srows:
            lines += ["### Estabilidad entre ejecuciones (modelos por API)", ""] + _table(
                ["Modelo", "RAG", "Ejec.", "σ chrF++", "Rango chrF++", "Oraciones idénticas en todas las ejecuciones"], srows)
    local_prec = sorted({e.get("precision") for e in data["models"].values() if e.get("precision") not in ("api", None)})
    if len(local_prec) > 1:
        lines += ["> **AVISO DE PRECISIÓN**: los modelos locales se ejecutaron con precisiones distintas "
                  f"({', '.join(local_prec)}). Las comparaciones entre ellos pueden no ser válidas.", ""]
    comps = data.get("comparisons") or []
    if comps:
        lines += ["## Contrastes de significación por pares (chrF++)", "",
                  "`Δ` = chrF++(B) − chrF++(A). `p bs` = bootstrap pareado; `p ar` = aleatorización aproximada; ambos bilaterales, "
                  f"con corrección de Holm dentro de cada tabla. `*` = p Holm < {alpha}. IC 95 % de cada sistema por bootstrap.", ""]
        for fam in ("rag_vs_base", "rag_arm_vs_arm", "model_vs_best"):
            for d in DIRECTIONS:
                rows = [c for c in comps if c["family"] == fam and c["direction"] == d]
                if not rows:
                    continue
                lines += [f"### {FAM_TITLE[fam]} — {DIR_TITLE[d]}", ""] + _table(
                    ["A", "B", "chrF++ A [IC 95 %]", "chrF++ B [IC 95 %]", "Δ", "p bs", "p bs Holm", "p ar", "p ar Holm"],
                    [[c["a"], c["b"], f"{c['chrf_a']:.2f} [{c['ci_a'][0]:.2f}, {c['ci_a'][1]:.2f}]",
                      f"{c['chrf_b']:.2f} [{c['ci_b'][0]:.2f}, {c['ci_b'][1]:.2f}]", f"{c['delta_chrf']:+.2f}",
                      _p(c["p"]), _p(c["p_holm"]) + ("*" if c["significant"] else ""),
                      _p(c["p_ar"]), _p(c["p_ar_holm"]) + ("*" if c["significant_ar"] else "")] for c in rows])
    lines += ["## Notas", "",
              "- `Latencia` procede de la fase `latency` (lote 1, sin concurrencia, conjunto de criba): es la latencia interactiva. "
              "`Petición` es la duración de cada petición (o lote) tal como se ejecutó esta fase, con la concurrencia o el lote "
              "indicados; en las APIs no incluye las esperas por límite de ritmo. `Rendim. s/or.` son segundos de reloj por oración.",
              "- `Razonamiento/oración`: tokens (APIs) o caracteres (llama.cpp) de razonamiento por oración, ya eliminados "
              "de la salida antes de puntuar. `Cortadas`: salidas que agotaron max_new_tokens.",
              "- chrF++ es la métrica principal; BLEU y TER son secundarias. COMET solo se calcula en leonés → castellano.",
              "- En los contrastes se usa la ejecución 1 de cada sistema.",
              "- `Cobertura` indica las oraciones traducidas sin error; las fallidas puntúan como cadena vacía.",
              "- NLLB-200 y M2M-100 no tienen código de lengua para el leonés: usan el del asturiano (`ast`).",
              "- Los traductores especializados no admiten referencias en el prompt: solo se evalúan sin RAG."]

    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if csv_rows:
        with open(root / "summary.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
    if comps:
        keys = ["direction", "family", "model", "a", "b", "chrf_a", "chrf_b", "delta_chrf", "p", "p_holm", "p_ar", "p_ar_holm",
                "significant", "significant_ar"]
        with open(root / "comparisons.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(comps)
    return root / "report.md"
