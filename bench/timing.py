"""Lee timing.json de cada modelo (medido en esta maquina) y estima el tiempo restante. No hay cifras supuestas:
si aun no hay mediciones, lo dice."""
import json

from bench.config import DIRECTIONS, lane, load_models, phase_dir, runs_for
from bench.data import load_split


def show(cfg, phase, pairs=None):
    root = phase_dir(cfg, phase)
    n = pairs or len(load_split(cfg, phase))
    specs = {s["name"]: s for s in load_models()}
    lanes = {}
    print(f"{'modelo':34s}{'s/oracion':>10s}{'hecho':>8s}{'falta (h)':>11s}")
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        p = mdir / "timing.json"
        if not p.exists():
            continue
        t = json.loads(p.read_text())
        if mdir.name == "figures":
            continue
        base = mdir.name.split("+rag")[0]
        spec = specs.get(base)
        runs = runs_for(cfg, phase, spec) if spec else 1
        total_s, done_n = 0.0, 0
        for d in DIRECTIONS:
            r = t.get(d, {})
            done_n += sum(v["n"] for v in r.values())
            total_s += sum(v["wall_s"] for v in r.values())
        if not done_n:
            continue
        spp = total_s / done_n
        todo = max(0, len(DIRECTIONS) * runs * n - done_n)
        hours = todo * spp / 3600
        print(f"{mdir.name:34s}{spp:10.2f}{done_n:8d}{hours:11.1f}")
        if spec:
            lanes[lane(spec)] = lanes.get(lane(spec), 0) + hours
    if lanes:
        print("\nPor carril (los carriles gpu / cpu / api pueden ir en paralelo; el total es el del mas lento):")
        for k, v in lanes.items():
            print(f"  {k:4s} {v:7.1f} h")
    else:
        print("(sin mediciones: ejecuta primero `run --limit 20` para medir)")
