import os
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parent.parent))

DIRECTIONS = ("es2leon", "leon2es")
PHASES = ("validation", "screening", "evaluation", "latency")
SPLIT_OF = {"latency": "screening"}      # la fase de latencia reutiliza el conjunto de criba (batch=1, sin concurrencia)
API_BACKENDS = {"groq", "gemini"}
GPU_BACKENDS = {"llamacpp"}


def lane(spec) -> str:
    """Carril de ejecucion: gpu (llama.cpp Vulkan), api (proveedores en la nube) o cpu (resto)."""
    b = spec["backend"]
    return "gpu" if b in GPU_BACKENDS else "api" if b in API_BACKENDS else "cpu"


def runs_for(cfg, phase, spec) -> int:
    """cfg['runs'][fase] puede ser un entero o un dict {local: n, api: n}."""
    r = cfg["runs"][phase]
    if isinstance(r, dict):
        return int(r["api"] if lane(spec) == "api" else r["local"])
    return int(r)


def rag_arms(cfg) -> dict:
    """Brazos de la ablacion del RAG: {nombre: [fuentes]} (bench.yaml > rag.arms)."""
    return dict(cfg.get("rag", {}).get("arms") or {})


def arm_cfg(cfg, arm) -> dict:
    """Copia de la configuracion cuyo kb_dir apunta a la base de ese brazo (data/rag/<brazo>)."""
    arms = rag_arms(cfg)
    if arm not in arms:
        raise SystemExit(f"Brazo de RAG desconocido: {arm}. Disponibles: {sorted(arms)}")
    base = cfg.get("rag", {}).get("kb_dir", "data/rag")
    return {**cfg, "rag": {**cfg["rag"], "kb_dir": f"{base}/{arm}", "arm": arm, "sources": list(arms[arm])}}


def model_dir_name(base, arm=None) -> str:
    return f"{base}+rag-{arm}" if arm else base


def split_model_name(name):
    """'gemma-3-1b+rag-ambas' -> ('gemma-3-1b', 'ambas'); sin RAG -> (nombre, None)."""
    base, sep, arm = name.partition("+rag-")
    return base, (arm if sep else None)


def resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def profile_name():
    return os.environ.get("BENCH_PROFILE") or None


def load_config(path=None) -> dict:
    """Carga bench.yaml y aplica el perfil de maquina (env BENCH_PROFILE, p. ej. `laptop`) sobre los parametros de nivel superior."""
    path = resolve(path or "configs/bench.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    prof = profile_name()
    if prof:
        profiles = cfg.get("profiles", {})
        if prof not in profiles:
            raise SystemExit(f"BENCH_PROFILE={prof} no existe en bench.yaml (perfiles: {sorted(profiles)})")
        cfg.update(profiles[prof])
        cfg["profile"] = prof
    return cfg


def load_models(path=None) -> list[dict]:
    path = resolve(path or "configs/models.yaml")
    with open(path, encoding="utf-8") as f:
        specs = yaml.safe_load(f)["models"]
    names = [s["name"] for s in specs]
    if len(names) != len(set(names)):
        raise ValueError("Hay nombres de modelo duplicados en models.yaml")
    for s in specs:
        s.setdefault("options", {})
        s.setdefault("kind", "general")
        s.setdefault("enabled", True)
    return specs


def _is_enabled(s) -> bool:
    """enabled: true | false | auto (auto = solo si existen en Hugging Face todos los checkpoints de options.model_ids)."""
    en = s.get("enabled", True)
    if en != "auto":
        return bool(en)
    ids = list(s.get("options", {}).get("model_ids", {}).values())
    try:
        from huggingface_hub import model_info
        for mid in ids:
            model_info(mid)
        return bool(ids)
    except Exception as exc:
        print(f"[{s['name']}] descartado: no se pudo confirmar que existan {ids} en Hugging Face "
              f"({type(exc).__name__}). Si no hay red, ejecuta `check-models` mas tarde.")
        return False


def select_models(specs, names=None, group=None) -> list[dict]:
    """Filtra por nombres explicitos o por grupo (all | general | specialized | api | local)."""
    if names:
        by_name = {s["name"]: s for s in specs}  # por nombre se permite tambien un modelo desactivado
        missing = [n for n in names if n not in by_name]
        if missing:
            raise SystemExit(f"Modelos desconocidos: {missing}. Disponibles: {sorted(by_name)}")
        return [by_name[n] for n in names]
    specs = [s for s in specs if _is_enabled(s)]   # los desactivados solo se ejecutan si se piden por nombre
    api = API_BACKENDS
    group = group or "all"
    if group == "all":
        return list(specs)
    if group in ("general", "specialized"):
        return [s for s in specs if s["kind"] == group]
    if group == "api":
        return [s for s in specs if s["backend"] in api]
    if group == "local":
        return [s for s in specs if s["backend"] not in api]
    if group in ("gpu", "cpu"):
        return [s for s in specs if lane(s) == group]
    raise SystemExit(f"Grupo desconocido: {group}")


def results_root(cfg) -> Path:
    return resolve(cfg.get("results_dir", "results"))


def split_name(phase) -> str:
    return SPLIT_OF.get(phase, phase)


def phase_dir(cfg, phase) -> Path:
    return results_root(cfg) / phase