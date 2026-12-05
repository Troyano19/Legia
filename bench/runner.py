"""Ejecucion de las pruebas: reanudable, un fichero JSONL por (modelo[+rag-brazo], direccion, ejecucion).

Optimizaciones respecto al banco v2 (ninguna toca los pesos ni los parametros de generacion):
  * el modelo se carga UNA vez y se ejecutan con el todas las configuraciones de RAG pedidas (sin RAG + brazos);
  * la recuperacion del RAG se calcula una vez por oracion y brazo y se reutiliza en las repeticiones;
  * backends con concurrencia (APIs, llama-server): las peticiones se envian en flujo continuo, sin esperar a que
    termine cada lote; en las APIs se mezclan direcciones, brazos y las 3 ejecuciones en una misma cola (primero la
    ejecucion 1 de todo, luego la 2...), repartida entre todas las claves disponibles.
"""
import json
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from tqdm import tqdm

from bench import env
from bench.backends import make_backend
from bench.backends.base import QuotaExhausted
from bench.config import arm_cfg, lane, model_dir_name, phase_dir, runs_for
from bench.data import load_split, src_ref
from bench.postprocess import clean, format_ok

_META_KEYS = ("key_idx", "finish_reason", "prompt_tokens", "completion_tokens", "reasoning_tokens", "reasoning_chars", "empty_attempts")


def run_path(cfg, phase, model, direction, k) -> Path:
    return phase_dir(cfg, phase) / model / direction / f"run{k}.jsonl"


def read_records(path: Path) -> dict:
    """Ultimo registro por ID; los registros con error se tratan como pendientes."""
    recs = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    recs[r["id"]] = r
    return recs


def _pending(cfg, phase, name, direction, k, pairs):
    done = {i for i, r in read_records(run_path(cfg, phase, name, direction, k)).items() if not r.get("error")}
    return [p for p in pairs if p["id"] not in done]


def _atomic_write(path: Path, obj):
    import uuid
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")      # unico aunque haya varios contenedores (pid 1)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def _add_timing(root: Path, name: str, direction: str, k: int, wall: float, n: int):
    """timing.json: segundos de reloj acumulados por (direccion, ejecucion); sirve para estimar lo que falta."""
    if not n:
        return
    path = root / name / "timing.json"
    t = json.loads(path.read_text()) if path.exists() else {}
    e = t.setdefault(direction, {}).setdefault(f"run{k}", {"wall_s": 0.0, "n": 0})
    e["wall_s"] = round(e["wall_s"] + wall, 3)
    e["n"] += n
    e["s_per_sentence"] = round(e["wall_s"] / e["n"], 4) if e["n"] else None
    _atomic_write(path, t)


def _finish(rec, res, width):
    """Completa el registro con el resultado (GenResult o excepcion)."""
    if isinstance(res, Exception):
        rec.update(raw=None, hyp="", format_ok=False, latency_s=None, batch=width, error=f"{type(res).__name__}: {res}")
    else:
        rec.update(raw=res.text, hyp=clean(res.text), format_ok=format_ok(res.text, rec["src"]),
                   latency_s=round(res.meta.get("latency_s", 0.0), 4), batch=res.meta.get("batch", width), error=None)
        for mk in _META_KEYS:
            if res.meta.get(mk) is not None:
                rec[mk] = res.meta[mk]
    return rec


class _Group:
    """Una unidad (brazo, direccion, ejecucion) con su fichero de salida."""

    def __init__(self, cfg, phase, base, arm, direction, k, items):
        self.arm, self.direction, self.k = arm, direction, k
        self.name = model_dir_name(base, arm)
        self.path = run_path(cfg, phase, self.name, direction, k)
        self.items = sorted(items, key=lambda p: len(src_ref(p, direction)[0]))   # menos relleno en los lotes
        self.n_done = self.n_err = 0
        self._fh = None

    def write(self, rec):
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8")
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()
        self.n_done += 1
        self.n_err += bool(rec.get("error"))

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def run_phase(cfg, specs, phase, directions, runs=None, limit=None, make=make_backend, arms=(None,), retrievers=None):
    """arms: configuraciones de RAG a ejecutar con cada modelo; None = sin RAG, o el nombre de un brazo de bench.yaml > rag.arms
    (p. ej. arms=(None, "pallabreiru", "alderique", "ambas")). Los resultados de un brazo van a <modelo>+rag-<brazo>.
    retrievers: {brazo: Retriever} ya cargados (si no, se cargan de data/rag/<brazo>).
    Los traductores especializados (sin prompt) solo se ejecutan sin RAG.
    Fase `latency`: conjunto de criba, lote 1 y sin concurrencia (latencia interactiva real)."""
    pairs = load_split(cfg, phase)
    if limit:
        pairs = pairs[:limit]
    root = phase_dir(cfg, phase)
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "environment.json").exists():
        _atomic_write(root / "environment.json", env.collect())
    serial = phase == "latency"
    arms = list(arms) or [None]
    retrievers = dict(retrievers or {})

    def retriever(arm):
        if arm not in retrievers:
            from bench.rag import Retriever
            retrievers[arm] = Retriever.load(arm_cfg(cfg, arm))
        return retrievers[arm]

    summary = []
    for spec in specs:
        base = spec["name"]
        my_arms = arms
        if spec["backend"] == "hf_seq2seq" and any(a for a in arms):
            my_arms = [a for a in arms if a is None]
            print(f"[{base}] traductor especializado: no admite referencias en el prompt, solo se ejecuta sin RAG")
            if not my_arms:
                continue
        n_runs = runs or runs_for(cfg, phase, spec)
        is_api = lane(spec) == "api"
        groups = []
        for ai, arm in enumerate(my_arms):
            for d in directions:
                for k in range(1, n_runs + 1):
                    items = _pending(cfg, phase, model_dir_name(base, arm), d, k, pairs)
                    if items:
                        groups.append((ai, _Group(cfg, phase, base, arm, d, k, items)))
        if not groups:
            print(f"[{base}] completo ({', '.join(model_dir_name(base, a) for a in my_arms)}), se omite")
            continue
        # APIs: primero la ejecucion 1 de todas las configuraciones (resultado completo cuanto antes si la cuota es escasa)
        groups.sort(key=(lambda g: (g[1].k, g[0], g[1].direction)) if is_api else (lambda g: (g[0], g[1].direction, g[1].k)))
        groups = [g for _, g in groups]
        print(f"[{base}] cargando... ({sum(len(g.items) for g in groups)} traducciones pendientes en {len(groups)} bloques)")
        try:
            backend = make(spec, cfg)
            backend.load()
            if serial:
                backend.batch_size = 1
                if hasattr(backend, "concurrency"):
                    backend.concurrency = 1
        except Exception as exc:
            print(f"[{base}] ERROR al cargar: {type(exc).__name__}: {exc}")
            summary.append((base, "load_error", str(exc)))
            continue
        bs = max(1, int(getattr(backend, "batch_size", 1)))
        conc = int(getattr(backend, "concurrency", 0) or 0)
        refs_cache = {}

        def prepare(g, p):
            """Registro base + referencias del RAG (calculadas una vez por brazo, direccion y oracion)."""
            src, ref = src_ref(p, g.direction)
            rec = {"id": p["id"], "run": g.k, "src": src, "ref": ref}
            refs = None
            if g.arm:
                key = (g.arm, g.direction, p["id"])
                if key not in refs_cache:
                    t_r = time.perf_counter()
                    refs, hits = retriever(g.arm).references(src, g.direction, exclude_texts=(src, ref))
                    refs_cache[key] = (refs, {kk: len(v) for kk, v in hits.items()}, round(time.perf_counter() - t_r, 4))
                refs, refs_n, rag_s = refs_cache[key]
                rec.update(rag_s=rag_s, refs=refs, refs_n=refs_n)
            return rec, src, refs

        stopped = None
        try:
            for a in {g.arm for g in groups if g.arm}:
                retriever(a)                                # carga las bases antes de empezar (falla pronto si falta alguna)
            # Bloques de trabajo: en las APIs (concurrentes, semilla por peticion) todo va a una sola cola
            pooled = conc > 1 and getattr(backend, "seed_arg", False) and not serial
            batches = [groups] if pooled else [[g] for g in groups]
            for batch in batches:
                if stopped:
                    break
                total = sum(len(g.items) for g in batch)
                desc = f"{base} ({len(batch)} bloques)" if len(batch) > 1 else f"{batch[0].name} {batch[0].direction} run{batch[0].k}"
                t_start = time.perf_counter()
                with tqdm(total=total, desc=desc, leave=False) as bar:
                    if conc >= 1 and hasattr(backend, "concurrency"):
                        stopped = _run_stream(backend, cfg, batch, prepare, bar, max(1, backend.concurrency))
                    else:
                        stopped = _run_chunks(backend, cfg, batch[0], prepare, bar, bs)
                wall = time.perf_counter() - t_start
                done = sum(g.n_done for g in batch) or 1
                for g in batch:
                    _add_timing(root, g.name, g.direction, g.k, wall * g.n_done / done, g.n_done)
                    if g.n_done:
                        print(f"[{g.name}] {g.direction} run{g.k}: {g.n_done - g.n_err}/{len(g.items)} ok")
                        summary.append((g.name, f"{g.direction}/run{g.k}", f"{g.n_done - g.n_err}/{len(g.items)}"))
            if stopped:
                print(f"[{base}] DETENIDO: {stopped}. Lo hecho queda guardado; relanza el mismo comando cuando se renueve la cuota "
                      f"o anade mas claves en .env.")
                summary.append((base, "quota", stopped))
        finally:
            for g in groups:
                g.close()
            backend.close()
            for arm in {g.arm for g in groups}:
                name = model_dir_name(base, arm)
                sp = dict(spec, name=name)
                if arm and arm in retrievers:
                    sp.update(rag_arm=arm, rag_sources=list(retriever(arm).r.get("sources") or []),
                              rag={k: v for k, v in retriever(arm).r.items() if k != "arms"})
                meta = {"spec": sp, "base_model": base, "rag_arm": arm, "phase": phase, "backend_info": backend.info,
                        "memory": backend.memory(), "batch_size": bs, "concurrency": conc or None,
                        "precision": backend.info.get("dtype") or ("api" if is_api else None),
                        "generation": {"seed": cfg["seed"], "temperature": cfg["temperature"],
                                       "max_new_tokens": cfg["max_new_tokens"], "num_beams": cfg.get("num_beams")},
                        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                if (root / name).exists():
                    _atomic_write(root / name / "meta.json", meta)
    return summary


def _run_chunks(backend, cfg, g, prepare, bar, bs):
    """Backends por lotes (Transformers): un bloque (brazo, direccion, ejecucion) en lotes de `bs`."""
    backend.set_run(cfg["seed"] + g.k)
    for i in range(0, len(g.items), bs):
        chunk = g.items[i:i + bs]
        prepared = [prepare(g, p) for p in chunk]
        try:
            results = backend.translate_many([(src, refs) for _, src, refs in prepared], g.direction)
        except QuotaExhausted as exc:
            return str(exc)
        for (rec, _, _), res in zip(prepared, results):
            g.write(_finish(rec, res, len(chunk)))
        bar.update(len(chunk))
    return None


def _run_stream(backend, cfg, batch, prepare, bar, workers):
    """Backends concurrentes (APIs, llama-server): cola continua con `workers` peticiones en vuelo.
    Devuelve el motivo de parada (cuota agotada) o None."""
    stop = threading.Event()
    seeded = getattr(backend, "seed_arg", False)

    def work(g, src, refs):
        if stop.is_set():
            return None
        try:
            if seeded:
                return backend.translate(src, g.direction, references=refs, seed=cfg["seed"] + g.k)
            return backend.translate(src, g.direction, references=refs) if refs is not None else backend.translate(src, g.direction)
        except QuotaExhausted as exc:
            stop.set()
            return exc
        except Exception as exc:        # noqa: BLE001 - el error se anota en el registro y se reintenta al relanzar
            return exc

    def tasks():
        for g in batch:
            if not seeded:
                yield g, None            # marca de cambio de bloque (semilla por bloque)
            for p in g.items:
                yield g, p

    reason, pending = None, {}
    it = tasks()
    with ThreadPoolExecutor(workers) as ex:
        exhausted = False
        while True:
            while not exhausted and not stop.is_set() and len(pending) < workers * 2:
                try:
                    g, p = next(it)
                except StopIteration:
                    exhausted = True
                    break
                if p is None:
                    if pending:          # espera a que termine el bloque anterior antes de cambiar la semilla
                        it = _chain_first((g, None), it)
                        break
                    backend.set_run(cfg["seed"] + g.k)
                    continue
                rec, src, refs = prepare(g, p)
                pending[ex.submit(work, g, src, refs)] = (g, rec)
            if not pending:
                if exhausted or stop.is_set():
                    break
                continue
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                g, rec = pending.pop(fut)
                res = fut.result()
                if res is None:
                    continue             # no se llego a enviar (parada por cuota)
                if isinstance(res, QuotaExhausted):
                    reason = str(res)
                    continue             # la cuota no se anota como error: la oracion queda pendiente
                g.write(_finish(rec, res, workers))
                bar.update(1)
    return reason


def _chain_first(first, it):
    yield first
    yield from it
