"""Pruebas de lo nuevo del banco v3: varias claves por proveedor, ablacion del RAG por brazos (un modelo cargado una vez),
cola concurrente con las 3 ejecuciones de las APIs, contrastes (bootstrap pareado + aleatorizacion aproximada) y graficos.
Datos SINTETICOS (lengua inventada) y backends simulados."""
import itertools
import json
import threading
from pathlib import Path

import pytest

from bench import data as data_mod
from bench.backends.api import GroqBackend, KeyPool, read_keys
from bench.backends.base import GenResult, QuotaExhausted
from bench.backends.mock import MockBackend
from bench.config import arm_cfg, load_config, rag_arms
from bench.evaluate import evaluate_phase, paired_tests
from bench.report import write_report
from bench.runner import read_records, run_path, run_phase

SUBJ = ["el niño", "la niña", "el perro", "la vecina", "el abuelo", "la maestra"]
VERB = ["come", "busca", "ve", "lleva", "compra"]
OBJ = ["pan", "la casa", "un libro", "el camino", "agua"]
FAKE = [("niño", "neñu"), ("niña", "neña"), ("casa", "ḷḷar"), ("camino", "cuelmu")]


def fake(es):
    for a, b in FAKE:
        es = es.replace(a, b)
    return es


@pytest.fixture
def cfg(tmp_path):
    pf = tmp_path / "pairs.jsonl"
    with open(pf, "w", encoding="utf-8") as f:
        for i, (s, v, o) in enumerate(itertools.product(SUBJ, VERB, OBJ), 1):
            es = f"{s} {v} {o} hoy."
            f.write(json.dumps({"id": f"libro-{i:03d}", "es": es, "leon": fake(es), "revisar": False}, ensure_ascii=False) + "\n")
    c = load_config()
    c["data"].update(source="pairs", pairs_file=str(pf), splits_dir=str(tmp_path / "splits"))
    c["data"]["splits"] = {"validation": 5, "screening": 10}
    c["results_dir"] = str(tmp_path / "results")
    c["metrics"].update(bootstrap_samples=100, ar_trials=200, jobs=1)
    c["metrics"]["comet"]["enabled"] = False
    c["rag"].update(kb_dir=str(tmp_path / "rag"), embedder="hashing", stopwords_file=None)
    data_mod.prepare(c)
    return c


# ------------------------------------------------------------------ datos
def test_pairs_keep_their_ids(cfg):
    ev = data_mod.load_split(cfg, "evaluation")
    assert all(p["id"].startswith("libro-") for p in ev) and len(ev) == 150 - 15
    m = json.loads((Path(cfg["data"]["splits_dir"]) / "manifest.json").read_text())
    assert m["source"] == "pairs" and "leonés" in m["reference_variety"]


def test_default_config_is_measure_only():
    c = load_config()
    assert "thresholds" not in c and c["runs"]["evaluation"] == {"local": 1, "api": 3} and c["runs"]["screening"]["api"] == 3
    assert list(rag_arms(c)) == ["pallabreiru", "alderique", "ambas"]
    assert c["data"]["source"] == "pairs" and c["precision"] == "float32"


# ------------------------------------------------------------------ claves
class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_read_keys(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEYS", "a, b;c  a")
    monkeypatch.setenv("GROQ_API_KEY", "d")
    assert read_keys("GROQ_API_KEYS", "GROQ_API_KEY") == ["a", "b", "c", "d"]


def test_keypool_parallel_spreads_and_respects_rpm():
    ck = FakeClock()
    pool = KeyPool(["A", "B"], rpm=60, strategy="parallel", clock=ck.now, sleep=ck.sleep)     # 1 peticion/s por clave
    got = [pool.acquire()[0].client for _ in range(6)]
    assert sorted(got[:2]) == ["A", "B"] and got.count("A") == got.count("B") == 3
    assert 1.9 <= ck.t <= 2.2                                    # 6 peticiones con 2 claves a 1/s: ~2 s (no 5 s)


def test_keypool_sequential_rotates_only_when_exhausted():
    ck = FakeClock()
    pool = KeyPool(["A", "B", "C"], strategy="sequential", clock=ck.now, sleep=ck.sleep)
    k, _ = pool.acquire()
    assert [pool.acquire()[0].client for _ in range(3)] == ["A"] * 3
    pool.retire(k, "cuota diaria agotada")
    k2, _ = pool.acquire()
    assert k2.client == "B"
    pool.retire(k2, "cuota diaria agotada")
    assert pool.acquire()[0].client == "C"
    pool.retire(pool.keys[2], "cuota diaria agotada")
    with pytest.raises(QuotaExhausted, match="todas las claves agotadas"):
        pool.acquire()


def test_keypool_tpm_window():
    ck = FakeClock()
    pool = KeyPool(["A"], tpm=100, clock=ck.now, sleep=ck.sleep)
    pool.acquire(60)
    pool.acquire(60)                                             # no cabe en la ventana: espera a que caduque la primera
    assert ck.t >= 59


class _Err(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.status_code = code


class _FakeGroqClient:
    """Cliente simulado: cada clave admite `quota` peticiones y despues devuelve 429 por cuota diaria."""
    calls = {}
    lock = threading.Lock()

    def __init__(self, key, quota):
        self.key, self.quota = key, quota
        self.chat = self
        self.completions = self

    def create(self, **kw):
        if self.key == "mala":
            raise _Err("Invalid API Key", 401)
        with self.lock:
            n = self.calls[self.key] = self.calls.get(self.key, 0) + 1
        if n > self.quota:
            raise _Err("Rate limit reached ... tokens per day (TPD): Limit 100000", 429)
        text = kw["messages"][1]["content"].split("<texto>\n")[1].split("\n</texto>")[0]
        msg = type("M", (), {"content": fake(text)})
        ch = type("C", (), {"message": msg, "finish_reason": "stop"})
        return type("R", (), {"choices": [ch], "usage": type("U", (), {"prompt_tokens": 10, "completion_tokens": 5}),
                              "system_fingerprint": "fp", "seed": kw["seed"]})


def groq_factory(quota):
    def make(spec, cfg):
        be = GroqBackend(spec, cfg)
        be._make_client = lambda key: _FakeGroqClient(key, quota)
        return be
    return make


API_SPEC = {"name": "api-m", "kind": "general", "backend": "groq", "model_id": "x", "options": {}}


@pytest.mark.parametrize("strategy", ["parallel", "sequential"])
def test_api_rotates_keys_until_all_exhausted_then_resumes(cfg, monkeypatch, strategy):
    _FakeGroqClient.calls = {}
    cfg["api"]["key_strategy"] = strategy
    monkeypatch.setenv("GROQ_API_KEYS", "k1,mala,k2")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    # 10 oraciones x 2 direcciones x 3 ejecuciones = 60 peticiones; 2 claves validas x 25 = 50 -> faltan 10
    summ = run_phase(cfg, [API_SPEC], "screening", ["es2leon", "leon2es"], make=groq_factory(25))
    assert any(s[1] == "quota" for s in summ)
    done = {(d, k): read_records(run_path(cfg, "screening", "api-m", d, k)) for d in ("es2leon", "leon2es") for k in (1, 2, 3)}
    n = sum(len(v) for v in done.values())
    assert n == 50 and not any(r["error"] for v in done.values() for r in v.values())     # la cuota no se anota como error
    assert len(done[("es2leon", 1)]) == len(done[("leon2es", 1)]) == 10                    # primero la ejecucion 1 de todo
    assert {r["key_idx"] for v in done.values() for r in v.values()} == {1, 3}             # la clave invalida se descarta
    meta = json.loads((Path(cfg["results_dir"]) / "screening" / "api-m" / "meta.json").read_text())
    assert meta["backend_info"]["n_keys"] == 3 and [k["alive"] for k in meta["backend_info"]["keys"]] == [False] * 3
    assert "k1" not in json.dumps(meta)                                                    # las claves no se guardan
    # "dia siguiente": cuota renovada -> se completa lo que faltaba, sin repetir lo hecho
    _FakeGroqClient.calls = {}
    run_phase(cfg, [API_SPEC], "screening", ["es2leon", "leon2es"], make=groq_factory(1000))
    assert sum(_FakeGroqClient.calls.values()) == 10
    assert all(len(read_records(run_path(cfg, "screening", "api-m", d, k))) == 10 for d, k in done)
    r3 = read_records(run_path(cfg, "screening", "api-m", "es2leon", 3))
    assert all(r["run"] == 3 and r["prompt_tokens"] == 10 for r in r3.values())


# ------------------------------------------------------------------ ablacion del RAG
def _lex(tmp_path, name, rows):
    p = tmp_path / f"{name}.tsv"
    p.write_text("es\tleon\n" + "".join(f"{a}\t{b}\n" for a, b in rows), encoding="utf-8")
    return p


@pytest.fixture
def arms(cfg, tmp_path):
    """Dos fuentes sinteticas complementarias: A sabe niño/niña, B sabe casa/camino; `ambas` las une."""
    from bench.rag import kb
    cfg["rag"]["arms"] = {"a": ["a"], "b": ["b"], "ambas": ["a", "b"]}
    fa = _lex(tmp_path, "a", [("niño", "neñu"), ("niña", "neña")])
    fb = _lex(tmp_path, "b", [("casa", "ḷḷar"), ("camino", "cuelmu")])
    kb.ingest(arm_cfg(cfg, "a"), [fa], "lexicon", "A", "CC0")
    kb.ingest(arm_cfg(cfg, "b"), [fb], "lexicon", "B", "CC0")
    kb.ingest(arm_cfg(cfg, "ambas"), [fa, fb], "lexicon", "A+B", "CC0")
    return cfg


class RefMock(MockBackend):
    """Simula un modelo que aplica el vocabulario que recibe en <referencia> (lineas 'x → y')."""
    loads = 0

    def load(self):
        super().load()
        RefMock.loads += 1

    def translate(self, text, direction, references=None, seed=None):
        out = text
        for line in (references or "").splitlines():
            if "→" in line:
                a, b = line.lstrip("- ").split(" → ")
                out = out.replace(a.split(" (")[0], b.split(" / ")[0].split(" (")[0])
        return GenResult(out, {"latency_s": 0.001})


def test_ablation_arms_single_load_and_report(arms):
    cfg = arms
    RefMock.loads = 0
    spec = [{"name": "m", "kind": "general", "backend": "mock", "options": {}},
            {"name": "nllb", "kind": "specialized", "backend": "hf_seq2seq", "options": {}}]
    make = lambda s, c: RefMock(s, c)
    run_phase(cfg, spec[:1], "evaluation", ["es2leon"], make=make, arms=[None, "a", "b", "ambas"])
    assert RefMock.loads == 1                                         # el modelo se carga UNA vez para las 4 configuraciones
    root = Path(cfg["results_dir"]) / "evaluation"
    assert sorted(p.name for p in root.iterdir() if p.is_dir()) == ["m", "m+rag-a", "m+rag-ambas", "m+rag-b"]
    meta = json.loads((root / "m+rag-a" / "meta.json").read_text())
    assert meta["rag_arm"] == "a" and meta["spec"]["rag_sources"] == ["a"] and meta["generation"]["max_new_tokens"] == cfg["max_new_tokens"]
    assert json.loads((root / "m" / "meta.json").read_text())["rag_arm"] is None
    res = evaluate_phase(cfg, "evaluation")
    chrf = {n: e["directions"]["es2leon"]["aggregate"]["chrf_pp"]["mean"] for n, e in res["models"].items()}
    assert chrf["m+rag-ambas"] > max(chrf["m+rag-a"], chrf["m+rag-b"]) > min(chrf["m+rag-a"], chrf["m+rag-b"]) > chrf["m"]
    by = {(c["family"], c["a"], c["b"]): c for c in res["comparisons"]}
    assert {k[0] for k in by} == {"rag_vs_base", "rag_arm_vs_arm"}
    c = by[("rag_vs_base", "m", "m+rag-ambas")]
    assert c["delta_chrf"] > 0 and c["significant"] and c["significant_ar"]            # Δ = con RAG − sin RAG
    assert ("rag_arm_vs_arm", "m+rag-a", "m+rag-ambas") in by and ("rag_arm_vs_arm", "m+rag-a", "m+rag-b") in by
    ag = res["models"]["m"]["directions"]["es2leon"]["aggregate"]
    assert ag["chrf_pp"]["std"] is None and ag["n_runs"] == 1 and "stability" not in ag  # local: 1 ejecucion, sin ±
    assert "thresholds" not in json.dumps(res) and "flags" not in ag
    rep = write_report(cfg, "evaluation").read_text(encoding="utf-8")
    assert "±" not in rep.split("### Calidad")[1].split("### Tiempos")[0]
    assert "Ablación entre fuentes" in rep and "con RAG − sin RAG" in rep and "p ar Holm" in rep
    assert (root / "comparisons.csv").exists() and "rag_arm" in (root / "summary.csv").read_text()
    # reanudable: nada pendiente -> no se vuelve a cargar el modelo
    run_phase(cfg, spec[:1], "evaluation", ["es2leon"], make=make, arms=[None, "a", "b", "ambas"])
    assert RefMock.loads == 1


def test_references_computed_once_per_sentence_for_three_api_runs(arms):
    cfg = arms
    calls = []
    from bench.rag import Retriever
    r = Retriever.load(arm_cfg(cfg, "ambas"))
    orig = r.references
    r.references = lambda *a, **k: (calls.append(a[0]), orig(*a, **k))[1]
    spec = {"name": "apimock", "kind": "general", "backend": "mock",
            "options": {"concurrency": 4, "seed_arg": True, "jitter": {2: [["hoy", "güei"]]}}}
    run_phase(cfg, [spec], "screening", ["es2leon"], runs=3, arms=[None, "ambas"], retrievers={"ambas": r})
    assert len(calls) == 10                                            # 10 oraciones, no 30
    for name in ("apimock", "apimock+rag-ambas"):
        assert all(len(read_records(run_path(cfg, "screening", name, "es2leon", k))) == 10 for k in (1, 2, 3))
    res = evaluate_phase(cfg, "screening")
    ag = res["models"]["apimock"]["directions"]["es2leon"]["aggregate"]
    assert ag["n_runs"] == 3 and ag["chrf_pp"]["std"] > 0 and ag["stability"]["identical_rate"] == 0.0     # la ejecucion 2 difiere
    assert ag["request_s"]["p95"] is not None and ag["latency_s"]["mean"] is None                          # con concurrencia no es latencia
    rep = write_report(cfg, "screening").read_text(encoding="utf-8")
    assert "Estabilidad entre ejecuciones" in rep and "±" in rep


# ------------------------------------------------------------------ estadistica y graficos
def test_paired_tests_both_methods():
    refs = [f"el gato come pescado numero {i} en la casa grande" for i in range(80)]
    bad = [r.replace("pescado", "xxxxxxx").replace("casa", "yyyy") for r in refs]
    t = paired_tests(refs, bad, refs, 200, 500)
    assert t["delta"] < 0 and t["p_bs"] < 0.05 and t["p_ar"] < 0.05 and t["ci_b"][0] < t["chrf_b"] < t["ci_b"][1]
    same = paired_tests(refs, list(refs), refs, 200, 500)
    assert same["p_bs"] == same["p_ar"] == 1.0 and same["delta"] == 0.0


def test_plots(arms):
    pytest.importorskip("matplotlib")
    from bench.plots import make_plots
    cfg = arms
    api = {"name": "apimock", "kind": "general", "backend": "mock", "options": {"concurrency": 2, "seed_arg": True, "jitter": {3: [["hoy", "güei"]]}}}
    run_phase(cfg, [{"name": "m", "kind": "general", "backend": "mock", "options": {}}], "evaluation", ["es2leon", "leon2es"],
              make=lambda s, c: RefMock(s, c), arms=[None, "a", "ambas"])
    run_phase(cfg, [api], "evaluation", ["es2leon", "leon2es"], runs=3, limit=20)
    evaluate_phase(cfg, "evaluation")
    names = sorted(p.name for p in make_plots(cfg, "evaluation"))
    assert names == ["calidad_latencia_es2leon.png", "calidad_latencia_leon2es.png", "efecto_rag_es2leon.png", "efecto_rag_leon2es.png",
                     "estabilidad_api.png", "metrica_es2leon.png", "metrica_leon2es.png"]


def test_models_have_reasoning_on_and_slots_fit():
    """Razonamiento activado donde se permite, sin fijar nivel; ctx por hueco >= max_new_tokens + margen."""
    from bench.config import load_models
    c = load_config()
    need = c["max_new_tokens"] + c["min_slot_ctx_margin"]
    for s in load_models():
        o = s["options"]
        assert "thinking_level" not in o and "reasoning_effort" not in o
        if "chat_template_kwargs" in o:
            assert o["chat_template_kwargs"].get("enable_thinking") is not False
        for prof in ("llama", "llama_laptop"):
            if prof in o:
                assert o[prof]["ctx"] // o[prof]["np"] >= need, (s["name"], prof)


def test_per_key_limits_paid_key_gets_most_traffic(monkeypatch):
    from bench.backends.api import read_key_specs
    monkeypatch.setenv("GROQ_API_KEYS", "pago|rpm=600|tpm=100000|conc=32, g1, g2")
    specs = read_key_specs("GROQ_API_KEYS")
    assert specs == [("pago", {"rpm": 600, "tpm": 100000, "conc": 32}), ("g1", {}), ("g2", {})]
    ck = FakeClock()
    pool = KeyPool([k for k, _ in specs], rpm=30, strategy="parallel", clock=ck.now, sleep=ck.sleep, limits=[o for _, o in specs])
    got = [pool.acquire()[0].client for _ in range(60)]
    assert got.count("pago") > 50 and ck.t < 6          # 600 rpm + 2 x 30 rpm: ~60 peticiones en ~5,5 s
    monkeypatch.setenv("GROQ_API_KEYS", "x|velocidad=3")
    with pytest.raises(ValueError):
        read_key_specs("GROQ_API_KEYS")


def test_tpm_uses_real_tokens():
    ck = FakeClock()
    pool = KeyPool(["A"], tpm=1000, clock=ck.now, sleep=ck.sleep)
    k, e = pool.acquire(10)
    pool.record_tokens(e, 990)                          # la respuesta real gasto 990 (p. ej. razonamiento)
    pool.acquire(10)
    pool.acquire(10)                                    # 990 + 10 llena la ventana: espera a que caduque
    assert ck.t >= 59


def test_api_backend_concurrency_from_key_limits(cfg, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEYS", "pago|rpm=1000,g1,g2")
    be = groq_factory(10**6)(API_SPEC, cfg)
    be.load()
    assert be.concurrency == 67 + 4 + 4 and be.pool.keys[0].conc == 67
    assert be.info["n_keys"] == 3
