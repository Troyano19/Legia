"""Graficos para la memoria y la presentacion (results/<fase>/figures/*.png), a partir de metrics.json:
  1. metrica_<dir>.png        chrF++ por modelo y configuracion de RAG (barras agrupadas, con IC 95 % y linea base de copia)
  2. efecto_rag_<dir>.png     Δ chrF++ de cada brazo de RAG frente a sin RAG (* = significativo tras Holm)
  3. calidad_latencia_<dir>.png  chrF++ frente a latencia (fase `latency` si existe; si no, segundos por oracion)
  4. estabilidad_api.png      desviacion tipica de chrF++ entre ejecuciones de los modelos por API
"""
import json

from bench.config import DIRECTIONS, phase_dir
from bench.report import DIR_TITLE, _latency_table

ARM_LABEL = "sin RAG"


def _load(cfg, phase):
    return json.loads((phase_dir(cfg, phase) / "metrics.json").read_text(encoding="utf-8"))


def make_plots(cfg, phase):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    data = _load(cfg, phase)
    out = phase_dir(cfg, phase) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    lat = _latency_table(cfg) if phase != "latency" else {}
    made = []
    arms = [None] + sorted({e.get("rag_arm") for e in data["models"].values() if e.get("rag_arm")})
    colors = dict(zip(arms, ["#6b7280", "#2563eb", "#d97706", "#059669", "#7c3aed", "#db2777"]))

    def agg(base, arm, d):
        for e in data["models"].values():
            if (e.get("base_model"), e.get("rag_arm")) == (base, arm) and d in e["directions"]:
                return e, e["directions"][d]["aggregate"]
        return None, None

    for d in DIRECTIONS:
        bases = sorted({e["base_model"] for e in data["models"].values() if d in e["directions"]},
                       key=lambda b: -max(a["chrf_pp"]["mean"] for arm in arms for _, a in [agg(b, arm, d)] if a))
        if not bases:
            continue
        # 1. metrica por modelo y configuracion
        fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(bases) + 2), 4.5))
        w = 0.8 / len(arms)
        for j, arm in enumerate(arms):
            xs, ys, lo, hi = [], [], [], []
            for i, b in enumerate(bases):
                _, a = agg(b, arm, d)
                if a:
                    m, ci = a["chrf_pp"]["mean"], a.get("chrf_pp_ci95") or [a["chrf_pp"]["mean"]] * 2
                    xs.append(i + (j - (len(arms) - 1) / 2) * w)
                    ys.append(m)
                    lo.append(max(0, m - ci[0]))
                    hi.append(max(0, ci[1] - m))
            ax.bar(xs, ys, w, yerr=[lo, hi], capsize=2, label=arm or ARM_LABEL, color=colors[arm], error_kw={"lw": 0.8})
        ax.axhline(data["baseline"][d]["chrf_pp"], color="k", ls="--", lw=1, label="copia del origen")
        ax.set_xticks(range(len(bases)))
        ax.set_xticklabels(bases, rotation=25, ha="right")
        ax.set_ylabel("chrF++")
        ax.set_title(f"chrF++ por modelo y configuración de RAG — {DIR_TITLE[d]}")
        ax.legend(fontsize=8, ncol=len(arms) + 1, loc="upper center", bbox_to_anchor=(0.5, -0.28))
        fig.tight_layout()
        p = out / f"metrica_{d}.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        made.append(p)

        # 2. efecto del RAG
        comps = [c for c in data.get("comparisons", []) if c["family"] == "rag_vs_base" and c["direction"] == d]
        if comps:
            cb = sorted({c["model"] for c in comps})
            rag_arms = [a for a in arms if a]
            fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(cb) + 2), 4.5))
            w = 0.8 / max(1, len(rag_arms))
            for j, arm in enumerate(rag_arms):
                for i, b in enumerate(cb):
                    c = next((c for c in comps if c["model"] == b and c["b"].endswith(f"+rag-{arm}")), None)
                    if not c:
                        continue
                    x = i + (j - (len(rag_arms) - 1) / 2) * w
                    ax.bar(x, c["delta_chrf"], w, color=colors[arm], label=arm if i == 0 else None)
                    if c.get("significant"):
                        ax.text(x, c["delta_chrf"], "*", ha="center", va="bottom" if c["delta_chrf"] >= 0 else "top")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks(range(len(cb)))
            ax.set_xticklabels(cb, rotation=25, ha="right")
            ax.set_ylabel("Δ chrF++ (con RAG − sin RAG)")
            ax.set_title(f"Efecto del RAG por fuente — {DIR_TITLE[d]}  (* p Holm < {data['alpha']})")
            h, l = ax.get_legend_handles_labels()
            uniq = dict(zip(l, h))
            ax.legend(uniq.values(), uniq.keys(), fontsize=8)
            fig.tight_layout()
            p = out / f"efecto_rag_{d}.png"
            fig.savefig(p, dpi=200)
            plt.close(fig)
            made.append(p)

        # 3. calidad frente a latencia
        pts = []
        for name, e in data["models"].items():
            if d not in e["directions"]:
                continue
            a = e["directions"][d]["aggregate"]
            li = a.get("latency_dist") if phase == "latency" else lat.get((name, d))
            x = li["mean"] if li else (a.get("s_per_sentence_throughput") or {}).get("mean")
            if x:
                pts.append((x, a["chrf_pp"]["mean"], e.get("base_model"), e.get("rag_arm")))
        if pts:
            interactive = bool(lat) or phase == "latency"
            fig, ax = plt.subplots(figsize=(7.5, 5))
            for arm in arms:
                sel = [p_ for p_ in pts if p_[3] == arm]
                if sel:
                    ax.scatter([p_[0] for p_ in sel], [p_[1] for p_ in sel], color=colors[arm], label=arm or ARM_LABEL, s=36)
            for x, y, b, arm in pts:
                if arm is None:
                    ax.annotate(b, (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
            ax.set_xscale("log")
            ax.set_xlabel("Latencia media por oración (s, fase `latency`)" if interactive else "Segundos de reloj por oración (rendimiento)")
            ax.set_ylabel("chrF++")
            ax.set_title(f"Calidad frente a tiempo — {DIR_TITLE[d]}")
            ax.legend(fontsize=8)
            fig.tight_layout()
            p = out / f"calidad_latencia_{d}.png"
            fig.savefig(p, dpi=200)
            plt.close(fig)
            made.append(p)

    # 4. estabilidad de los modelos por API
    rows = [(f"{e['base_model']}\n{e.get('rag_arm') or ARM_LABEL}", d, v["aggregate"])
            for e in data["models"].values() for d, v in e["directions"].items() if v["aggregate"].get("stability")]
    if rows:
        labels = sorted({r[0] for r in rows})
        fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(labels) + 2), 4.5))
        for j, d in enumerate(DIRECTIONS):
            ys = [next((a["chrf_pp"]["std"] or 0 for l, dd, a in rows if l == lab and dd == d), 0) for lab in labels]
            ax.bar(np.arange(len(labels)) + (j - 0.5) * 0.4, ys, 0.4, label=DIR_TITLE[d])
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7, rotation=25, ha="right")
        ax.set_ylabel("Desviación típica de chrF++ entre ejecuciones")
        ax.set_title("Estabilidad de los modelos por API (3 ejecuciones)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = out / "estabilidad_api.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        made.append(p)
    return made
