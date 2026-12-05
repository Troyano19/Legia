"""Lanza en paralelo los carriles CPU y API dentro de Docker (cada uno es un proceso `python -m bench run`).

El carril GPU (llama-server en Windows) lo lanza scripts/run_gpu.ps1 porque el servidor vive fuera del contenedor.

Ejemplo:
  python scripts/orchestrate.py --phase evaluation --lanes cpu api                # ablacion completa (sin RAG + todos los brazos)
  python scripts/orchestrate.py --phase evaluation --lanes api --arms none ambas
Los registros van a results/logs/<fase>-<carril>.log. Todo es reanudable: si se corta, se repite el mismo comando.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["validation", "screening", "evaluation", "latency"])
    ap.add_argument("--lanes", nargs="+", choices=["cpu", "api", "gpu"], default=["cpu", "api"])
    ap.add_argument("--arms", nargs="+", default=["all"],
                    help="configuraciones de RAG: none, brazos de bench.yaml o all (por defecto all = ablacion completa)")
    ap.add_argument("--runs", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cpu-fallback", action="store_true", help="el carril gpu se ejecuta en CPU (sin llama-server)")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="argumentos adicionales para `run` (tras --)")
    a = ap.parse_args()

    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    procs = []
    for ln in a.lanes:
        cmd = [sys.executable, "-m", "bench", "run", "--phase", a.phase, "--group", ln]
        cmd += ["--arms", *a.arms]
        if a.runs:
            cmd += ["--runs", str(a.runs)]
        if a.limit:
            cmd += ["--limit", str(a.limit)]
        if ln == "gpu" and a.cpu_fallback:
            cmd.append("--cpu-fallback")
        cmd += [x for x in a.extra if x != "--"]
        log = open(ROOT / "results" / "logs" / f"{a.phase}-{ln}.log", "a", encoding="utf-8")
        print(f"[{ln}] {' '.join(cmd)}")
        procs.append((ln, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log))
    try:
        while any(p.poll() is None for _, p, _ in procs):
            time.sleep(5)
    except KeyboardInterrupt:
        for _, p, _ in procs:
            p.terminate()
    for ln, p, log in procs:
        log.close()
        print(f"[{ln}] terminado con codigo {p.returncode}")
    return max(p.returncode or 0 for _, p, _ in procs)


if __name__ == "__main__":
    sys.exit(main())
