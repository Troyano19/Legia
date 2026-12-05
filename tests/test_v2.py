"""Pruebas de lo nuevo del banco v2: FLORES+, llama.cpp (servidor simulado), lotes, cuota, bootstrap por pares, latencia."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from bench import data as data_mod
from bench.backends.base import Backend, GenResult, QuotaExhausted
from bench.config import load_config
from bench.evaluate import evaluate_phase, holm, paired_compare
from bench.report import write_report
from bench.runner import run_phase


# ------------------------------------------------------------------ FLORES+ sintetico
def make_flores(root: Path, layout="parquet", n_dev=60, n_test=80):
    import pyarrow as pa
    import pyarrow.parquet as pq
    for split, n in (("dev", n_dev), ("devtest", n_test)):
        for code, tag in (("spa_Latn", "es"), ("ast_Latn", "ast")):
            rows = {"id": list(range(1, n + 1)), "text": [f"{tag} frase {split} {i} del niño." for i in range(1, n + 1)]}
            if layout == "parquet":
                d = root / "data" / split
                d.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.table(rows), d / f"{code}.parquet")
            else:   # formato original de FLORES-200: un fichero por lengua y particion
                d = root / split
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{code}.{split}").write_text("\n".join(rows["text"]) + "\n", encoding="utf-8")


@pytest.fixture
def fcfg(tmp_path):
    cfg = load_config()
    cfg["data"]["source"] = "flores_plus"
    cfg["data"]["flores"]["local_dir"] = str(tmp_path / "flores")
    cfg["data"]["splits_dir"] = str(tmp_path / "splits")
    cfg["results_dir"] = str(tmp_path / "results")
    cfg["metrics"]["bootstrap_samples"] = 100
    cfg["metrics"]["comet"]["enabled"] = False
    return cfg


@pytest.mark.parametrize("layout", ["parquet", "plain"])
def test_flores_prepare(fcfg, tmp_path, layout):
    make_flores(tmp_path / "flores", layout)
    m = data_mod.prepare(fcfg)
    assert m["sizes"] == {"validation": 5, "screening": 30, "evaluation": 80}
    ev = data_mod.load_split(fcfg, "evaluation")
    assert ev[0]["es"].startswith("es frase devtest") and ev[0]["leon"].startswith("ast frase devtest")
    ids = [{p["id"] for p in data_mod.load_split(fcfg, s)} for s in ("validation", "screening", "evaluation")]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert {p["id"] for p in data_mod.load_split(fcfg, "latency")} == ids[1]            # latency = criba
    assert all(i.startswith("dev-") for i in ids[0] | ids[1]) and all(i.startswith("devtest-") for i in ids[2])
    first = [p["id"] for p in data_mod.load_split(fcfg, "screening")]
    data_mod.prepare(fcfg)
    assert first == [p["id"] for p in data_mod.load_split(fcfg, "screening")]           # determinista
    assert len(m["file_sha256"]["devtest"]) == 2


def test_flores_misaligned_raises(fcfg, tmp_path):
    make_flores(tmp_path / "flores", n_test=80)
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.table({"id": [1, 2], "text": ["a", "b"]}), tmp_path / "flores" / "data" / "devtest" / "ast_Latn.parquet")
    with pytest.raises(SystemExit):
        data_mod.prepare(fcfg)


# ------------------------------------------------------------------ servidor llama.cpp simulado
class FakeLlama(BaseHTTPRequestHandler):
    model = "fake-f32.gguf"
    calls = 0
    n_ctx = 5120
    think = False
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self._send({"status": "ok"})
        if self.path == "/props":
            return self._send({"model_path": f"/x/{self.model}", "total_slots": 4,
                               "default_generation_settings": {"n_ctx": FakeLlama.n_ctx}})
        self._send({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with FakeLlama.lock:
            FakeLlama.calls += 1
        user = body["messages"][-1]["content"]
        text = user.split("<texto>\n")[1].split("\n</texto>")[0]
        FakeLlama.last = body
        out = text.replace("niño", "neñu")
        if FakeLlama.think:
            out = "<think>razono un poco sobre la frase</think>\n" + out
        self._send({"choices": [{"message": {"content": out}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 3, "prompt_tokens": 10}})


@pytest.fixture
def server():
    FakeLlama.calls = 0
    srv = HTTPServer(("127.0.0.1", 0), FakeLlama)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def write_gguf(path: Path, dtype):
    import numpy as np
    from gguf import GGUFWriter
    w = GGUFWriter(str(path), "llama")
    w.add_tensor("w", np.zeros((4, 4), dtype=dtype))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def llama_spec(url, gguf, **extra):
    return {"name": "m", "kind": "general", "backend": "llamacpp", "model_id": "x/y",
            "options": {"server": url, "gguf": str(gguf), "concurrency": 3, "chat": True, **extra}}


def test_llamacpp_backend_f32(fcfg, tmp_path, server):
    import numpy as np
    from bench.backends.llamacpp import LlamaCppBackend
    g = tmp_path / "fake-f32.gguf"
    write_gguf(g, np.float32)
    b = LlamaCppBackend(llama_spec(server, g, chat_template_kwargs={"enable_thinking": False}), fcfg)
    b.load()
    assert b.info["dtype"] == "float32" and b.info["gguf_tensor_types"] == {"F32": 1}
    out = b.translate_many([(f"el niño {i}", None) for i in range(7)] + [("el niño", "niño = neñu")], "es2leon")
    assert [r.text for r in out[:3]] == ["el neñu 0", "el neñu 1", "el neñu 2"] and out[-1].text == "el neñu"
    last = FakeLlama.last
    assert last["temperature"] == 0 and last["top_k"] == 1 and "seed" in last
    assert last["chat_template_kwargs"] == {"enable_thinking": False}
    assert last["max_tokens"] == fcfg["max_new_tokens"]


def test_llamacpp_reasoning_and_slot_context(fcfg, tmp_path, server):
    """Razonamiento activado: se elimina de la salida y se registra; el hueco debe admitir max_new_tokens + prompt."""
    import numpy as np
    from bench.backends.llamacpp import LlamaCppBackend
    from bench.postprocess import clean
    g = tmp_path / "fake-f32.gguf"
    write_gguf(g, np.float32)
    FakeLlama.think = True
    try:
        b = LlamaCppBackend(llama_spec(server, g, chat_template_kwargs={"enable_thinking": True}), fcfg)
        b.load()
        r = b.translate("el niño", "es2leon")
        assert clean(r.text) == "el neñu" and r.meta["reasoning_chars"] > 0
        FakeLlama.n_ctx = 2048
        with pytest.raises(RuntimeError, match="contexto"):
            LlamaCppBackend(llama_spec(server, g), fcfg).load()
    finally:
        FakeLlama.think, FakeLlama.n_ctx = False, 5120


def test_llamacpp_rejects_non_f32_and_wrong_model(fcfg, tmp_path, server):
    import numpy as np
    from bench.backends.llamacpp import LlamaCppBackend
    g16 = tmp_path / "fake-f32.gguf"
    write_gguf(g16, np.float16)
    with pytest.raises(RuntimeError, match="no es F32"):
        LlamaCppBackend(llama_spec(server, g16), fcfg).load()
    g = tmp_path / "otro-f32.gguf"
    write_gguf(g, np.float32)
    with pytest.raises(RuntimeError, match="tiene cargado"):
        LlamaCppBackend(llama_spec(server, g), fcfg).load()


def test_llamacpp_server_down(fcfg, tmp_path):
    import numpy as np
    from bench.backends.llamacpp import LlamaCppBackend
    g = tmp_path / "fake-f32.gguf"
    write_gguf(g, np.float32)
    with pytest.raises(RuntimeError, match="No se alcanza llama-server"):
        LlamaCppBackend(llama_spec("http://127.0.0.1:9", g), fcfg).load()


# ------------------------------------------------------------------ runner: lotes, cuota, latencia, timing
class BatchMock(Backend):
    """Registra los tamanos de lote que recibe el ejecutor."""
    seen = []
    quota_after = None

    def load(self):
        self.batch_size = self.opts.get("bs", 4)
        self.info = {"dtype": "float32"}
        self.n = 0

    def translate_many(self, items, direction):
        BatchMock.seen.append(len(items))
        out = []
        for text, refs in items:
            self.n += 1
            if self.opts.get("quota_after") and self.n > self.opts["quota_after"]:
                raise QuotaExhausted("cuota diaria agotada")
            out.append(GenResult(text.replace("niño", "neñu"), {"latency_s": 0.01}))
        return out


def mk(make_dir, **opts):
    return {"name": "bm", "kind": "general", "backend": "mock", "options": opts}


@pytest.fixture
def prepared(fcfg, tmp_path):
    make_flores(tmp_path / "flores")
    data_mod.prepare(fcfg)
    return fcfg


def test_batching_timing_and_resume(prepared):
    BatchMock.seen = []
    make = lambda spec, cfg: BatchMock(spec, cfg)
    run_phase(prepared, [mk(None, bs=4)], "screening", ["es2leon"], runs=1, make=make)
    assert BatchMock.seen == [4] * 7 + [2]                                  # 30 oraciones en lotes de 4
    root = Path(prepared["results_dir"]) / "screening" / "bm"
    t = json.loads((root / "timing.json").read_text())
    assert t["es2leon"]["run1"]["n"] == 30 and t["es2leon"]["run1"]["s_per_sentence"] is not None
    meta = json.loads((root / "meta.json").read_text())
    assert meta["precision"] == "float32" and meta["batch_size"] == 4
    recs = [json.loads(line) for line in open(root / "es2leon" / "run1.jsonl")]
    assert len(recs) == 30 and all(r["batch"] in (4, 2) for r in recs)
    BatchMock.seen = []
    run_phase(prepared, [mk(None, bs=4)], "screening", ["es2leon"], runs=1, make=make)
    assert BatchMock.seen == []                                             # reanudable: nada pendiente


def test_quota_stops_without_errors_and_resumes(prepared):
    make = lambda spec, cfg: BatchMock(spec, cfg)
    run_phase(prepared, [mk(None, bs=1, quota_after=12)], "screening", ["es2leon"], runs=1, make=make)
    p = Path(prepared["results_dir"]) / "screening" / "bm" / "es2leon" / "run1.jsonl"
    recs = [json.loads(line) for line in open(p)]
    assert len(recs) == 12 and not any(r["error"] for r in recs)            # la cuota no se anota como error
    run_phase(prepared, [mk(None, bs=1)], "screening", ["es2leon"], runs=1, make=make)
    recs = [json.loads(line) for line in open(p)]
    assert len(recs) == 30 and len({r["id"] for r in recs}) == 30


def test_latency_phase_is_serial(prepared):
    BatchMock.seen = []
    make = lambda spec, cfg: BatchMock(spec, cfg)
    run_phase(prepared, [mk(None, bs=8)], "latency", ["es2leon"], make=make)
    assert set(BatchMock.seen) == {1}
    run_phase(prepared, [mk(None, bs=8)], "evaluation", ["es2leon"], runs=1, make=make)
    r_lat = evaluate_phase(prepared, "latency")
    r_ev = evaluate_phase(prepared, "evaluation")
    assert r_lat["models"]["bm"]["directions"]["es2leon"]["aggregate"]["latency_s"]["mean"] is not None
    assert r_ev["models"]["bm"]["directions"]["es2leon"]["aggregate"]["latency_s"]["mean"] is None   # con lotes no es latencia
    rep = write_report(prepared, "evaluation").read_text(encoding="utf-8")
    assert "Latencia media s" in rep and "Rendim. s/or." in rep


# ------------------------------------------------------------------ estadistica
def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([None, 0.5]) == [None, 0.5]


def test_paired_compare_detects_difference():
    refs = [f"el gato come pescado numero {i} en la casa grande" for i in range(80)]
    good = list(refs)
    bad = [r.replace("pescado", "xxxxxxx").replace("casa", "yyyy") for r in refs]
    a, b, p = paired_compare(good, bad, refs, 200)
    assert a > b and p < 0.05
    a, b, p = paired_compare(good, list(good), refs, 200)
    assert p is None or p > 0.5


def test_rag_vs_base_and_model_vs_best_comparisons(prepared):
    cfg = prepared
    fix = [["es ", "ast "]]
    good = {"name": "good", "kind": "general", "backend": "mock", "options": {"replace": {"es2leon": fix}}}
    base = {"name": "base", "kind": "general", "backend": "mock", "options": {"refs_replace": {"es2leon": fix}}}

    class R:                     # recuperador simulado: siempre devuelve contexto
        r = {}

        class emb:
            name = "hashing"

        def references(self, text, direction, exclude_texts=()):
            return "x = y", {"lexicon": ["x"]}

    run_phase(cfg, [good, base], "evaluation", ["es2leon"], runs=1)
    run_phase(cfg, [base], "evaluation", ["es2leon"], runs=1, arms=["t"], retrievers={"t": R()})   # con contexto la copia mejora
    res = evaluate_phase(cfg, "evaluation")
    by = {(c["family"], c["a"], c["b"]): c for c in res["comparisons"]}
    rag = by[("rag_vs_base", "base", "base+rag-t")]
    assert rag["delta_chrf"] > 0 and rag["significant"] and rag["p_holm"] < 0.05
    mv = by[("model_vs_best", "good", "base")]
    assert mv["delta_chrf"] < 0 and mv["significant"]
    rep = write_report(cfg, "evaluation").read_text(encoding="utf-8")
    assert "bootstrap pareado" in rep and "aleatorización aproximada" in rep and "base+rag-t" in rep
    assert rag["p_ar"] is not None and rag["significant_ar"] and rag["ci_b"][0] <= rag["chrf_b"] <= rag["ci_b"][1]


def test_laptop_profile(monkeypatch):
    from bench import gguf
    from bench.config import load_config, load_models, select_models
    spec = select_models(load_models(), ["gemma-3-1b"])[0]
    monkeypatch.delenv("BENCH_PROFILE", raising=False)
    base = gguf.serve_args(spec)
    assert base[base.index("-ngl") + 1] == "999" and load_config().get("profile") is None
    monkeypatch.setenv("BENCH_PROFILE", "laptop")
    cfg = load_config()
    assert cfg["profile"] == "laptop" and cfg["cpu_threads"] == 6 and cfg["server_threads"] == 6 and cfg["precision"] == "float32"
    lap = gguf.serve_args(spec)
    assert lap[lap.index("-ngl") + 1] == "20"
    assert all("llama_laptop" in s["options"] for s in load_models() if s["backend"] == "llamacpp")
    monkeypatch.setenv("BENCH_PROFILE", "no-existe")
    with pytest.raises(SystemExit):
        load_config()
