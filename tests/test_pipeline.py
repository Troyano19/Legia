"""Pruebas del banco de pruebas con datos SINTETICOS y backends simulados.

Los pares de estas pruebas NO son leones real: usan una lengua inventada (sustituciones de palabras)
solo para comprobar que el pipeline (datos -> ejecucion -> metricas -> informe) funciona.
"""
import itertools
import json

import pytest
import yaml

from bench import data as data_mod
from bench.config import load_config
from bench.evaluate import evaluate_phase
from bench.postprocess import clean, format_ok
from bench.prompts import build_messages, build_plain
from bench.report import write_report
from bench.runner import run_phase

SUBJ = ["el niño", "la niña", "el perro", "la vecina", "el abuelo", "la maestra"]
VERB = ["come", "busca", "ve", "lleva", "compra"]
OBJ = ["pan", "la casa", "un libro", "el camino", "agua"]
FAKE = [("niño", "neñu"), ("niña", "neña"), ("casa", "ḷḷar"), ("camino", "cuelmu")]


def synth_pairs():
    pairs = []
    for s, v, o in itertools.product(SUBJ, VERB, OBJ):
        es = f"{s} {v} {o} hoy."
        leon = es
        for a, b in FAKE:
            leon = leon.replace(a, b)
        pairs.append((es, leon))
    return pairs


@pytest.fixture
def cfg(tmp_path):
    pairs_file = tmp_path / "pairs.tsv"
    with open(pairs_file, "w", encoding="utf-8") as f:
        f.write("es\tleon\n")
        for es, leon in synth_pairs():
            f.write(f"{es}\t{leon}\n")
        f.write("duplicada\tduplicada\nduplicada\tduplicada\n")  # identica + duplicada
        f.write("\t\n")                                          # vacia
    cfg = load_config()
    cfg["data"].update(source="pairs", pairs_file=str(pairs_file), splits_dir=str(tmp_path / "splits"), drop_identical=True)
    cfg["data"]["splits"] = {"validation": 5, "screening": 10}
    cfg["results_dir"] = str(tmp_path / "results")
    cfg["metrics"]["bootstrap_samples"] = 100
    cfg["metrics"]["comet"]["enabled"] = False
    return cfg


def mock(name, **opts):
    return {"name": name, "kind": "general", "backend": "mock", "options": opts}


def test_prompt_template_is_single():
    """La plantilla es unica: las instrucciones NO cambian entre sin RAG y con RAG (correccion de la tutora)."""
    s, u = build_messages("Hola", "es2leon", None)
    assert s.startswith("Actúa como un traductor experto en castellano y en leonés.")
    assert "formas propias del leonés" in s and "Devuelve únicamente la traducción" in s
    assert u.splitlines() == ["<texto>", "Hola", "</texto>", "Traducción al leonés:"]
    s2, u2 = build_messages("Ola", "leon2es", None)
    assert "formas propias del leonés" not in s2 and "al castellano" in s2 and u2.endswith("Traducción al castellano:")
    sr, ur = build_messages("Hola", "es2leon", None, references="x = y")
    assert sr == s                                              # mismas instrucciones con y sin RAG
    assert ur == "<referencia>\nx = y\n</referencia>\n" + u     # solo se anade el bloque de referencia
    assert build_messages("Hola", "es2leon", None, references=None)[1] == u
    assert "norma X" in build_messages("Hola", "es2leon", "norma X")[0] and "norma X" not in build_messages("Ola", "leon2es", "norma X")[0]
    assert build_plain("Hola", "es2leon").startswith(s.splitlines()[0])


def test_postprocess():
    assert clean("<think>a\nb</think>\nHola") == "Hola"
    assert clean("razono...</think> Hola") == "Hola"
    assert clean("<think>sin cierre") == ""
    assert format_ok("Hola mundo.", "Ola mundu.")
    assert not format_ok("Aquí tienes la traducción:\nHola", "Ola")
    assert not format_ok('"Hola"', "Ola")
    assert not format_ok("", "Ola")
    assert format_ok("La traducción es difícil.", "La traducción ye difícil.")  # el marcador esta en el origen


def test_prepare_deterministic_and_disjoint(cfg):
    m1 = data_mod.prepare(cfg)
    assert m1["filtered"]["identical"] >= 1 and m1["filtered"]["duplicates"] == 1 and m1["filtered"]["empty"] == 1
    assert m1["valid_pairs"] == m1["filtered"]["input"] - sum(v for k, v in m1["filtered"].items() if k != "input")
    sp = {k: data_mod.load_split(cfg, k) for k in ("validation", "screening", "evaluation")}
    ids = [set(p["id"] for p in v) for v in sp.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(sp["validation"]) == 5 and len(sp["screening"]) == 10
    data_mod.prepare(cfg)
    assert [p["id"] for p in data_mod.load_split(cfg, "screening")] == [p["id"] for p in sp["screening"]]


def full_run(cfg, specs, phase="evaluation", runs=2):
    data_mod.prepare(cfg)
    run_phase(cfg, specs, phase, ["es2leon", "leon2es"], runs=runs)
    return evaluate_phase(cfg, phase)


def test_end_to_end_metrics(cfg):
    rules = {"es2leon": [list(x) for x in FAKE], "leon2es": [[b, a] for a, b in FAKE]}
    specs = [mock("copy"), mock("translator", replace=rules), mock("chatty", mode="chatty", replace=rules),
             mock("thinker", mode="think", replace=rules)]
    res = full_run(cfg, specs)
    for d in ("es2leon", "leon2es"):
        ag = {n: m["directions"][d]["aggregate"] for n, m in res["models"].items()}
        assert abs(ag["copy"]["delta_chrf_vs_copy"]) < 1e-6 and not ag["copy"]["beats_copy"]
        assert ag["translator"]["chrf_pp"]["mean"] > 99 and ag["translator"]["beats_copy"]
        assert ag["translator"]["format_rate"]["mean"] == 1.0
        assert ag["chatty"]["format_rate"]["mean"] == 0.0
        assert ag["chatty"]["chrf_pp"]["mean"] < ag["translator"]["chrf_pp"]["mean"]
        assert ag["thinker"]["chrf_pp"]["mean"] > 99          # <think> eliminado antes de puntuar
        assert ag["translator"]["chrf_pp"]["std"] == 0.0
    report = write_report(cfg, "evaluation").read_text(encoding="utf-8")
    assert "Castellano → Leonés" in report and "translator" in report


def test_resume_retries_only_failures(cfg):
    data_mod.prepare(cfg)
    flaky = mock("flaky", fail_first=3)
    run_phase(cfg, [flaky], "screening", ["es2leon"], runs=1)
    path = next((__import__("pathlib").Path(cfg["results_dir"]) / "screening" / "flaky" / "es2leon").glob("run1.jsonl"))
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert sum(1 for r in recs if r["error"]) == 3 and len(recs) == 10
    run_phase(cfg, [mock("flaky")], "screening", ["es2leon"], runs=1)       # reanuda
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert len(recs) == 13                                                  # solo se reintentan los 3 fallidos
    res = evaluate_phase(cfg, "screening")
    assert res["models"]["flaky"]["directions"]["es2leon"]["aggregate"]["n_ok"]["mean"] == 10
    run_phase(cfg, [mock("flaky")], "screening", ["es2leon"], runs=1)
    assert len(open(path, encoding="utf-8").readlines()) == 13              # idempotente


def test_models_yaml_is_valid(monkeypatch):
    import bench.config as C
    monkeypatch.setattr(C, "_is_enabled", lambda s: s.get("enabled", True) is True)   # sin red: Opus-MT (auto) descartado
    specs = C.load_models()
    assert len([s for s in specs if s["kind"] == "general"]) == 8
    assert {s["name"] for s in C.select_models(specs)} == {
        "gemini-3.1-flash-lite", "gpt-oss-120b", "lfm2-350m", "gemma-3-1b", "llama-3.2-1b", "qwen3-1.7b",
        "nllb-200-1.3b", "m2m-100-1.2b"}
    assert "llama-3.1-8b-instant" not in " ".join(s["name"] for s in specs)
    assert {s["backend"] for s in specs} <= {"llamacpp", "hf_causal", "hf_seq2seq", "groq", "gemini"}
    assert [s["name"] for s in C.select_models(specs, group="api")] == ["gemini-3.1-flash-lite", "gpt-oss-120b"]
    assert len(C.select_models(specs, group="gpu")) == 4 and len(C.select_models(specs, group="cpu")) == 2
    assert all(s["options"]["gguf"].endswith("-f32.gguf") for s in specs if s["backend"] == "llamacpp")
    yaml.safe_dump(specs)
