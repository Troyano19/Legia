"""Pruebas del RAG con datos SINTETICOS (lengua inventada) y el embedder 'hashing' (sin descargas)."""
import itertools
import json

import pytest

from bench import data as data_mod
from bench.config import load_config
from bench.evaluate import evaluate_phase
from bench.rag import Retriever, kb
from bench.rag.leak import LeakGuard
from bench.rag.retriever import format_references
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
    pf = tmp_path / "pairs.tsv"
    with open(pf, "w", encoding="utf-8") as f:
        f.write("es\tleon\n")
        for s, v, o in itertools.product(SUBJ, VERB, OBJ):
            es = f"{s} {v} {o} hoy."
            f.write(f"{es}\t{fake(es)}\n")
    c = load_config()
    c["data"].update(source="pairs", pairs_file=str(pf), splits_dir=str(tmp_path / "splits"))
    c["data"]["splits"] = {"validation": 5, "screening": 10}
    c["results_dir"] = str(tmp_path / "results")
    c["metrics"]["bootstrap_samples"] = 100
    c["metrics"]["comet"]["enabled"] = False
    c["rag"] = {"kb_dir": str(tmp_path / "rag"), "embedder": "hashing"}
    data_mod.prepare(c)
    return c


@pytest.fixture
def kb_files(tmp_path, cfg):
    # Pares NUEVOS (distintos de los subconjuntos) mas dos filas que SI estan en evaluation (deben filtrarse)
    ev = data_mod.load_split(cfg, "evaluation")
    pairs = tmp_path / "kb_pairs.tsv"
    with open(pairs, "w", encoding="utf-8") as f:
        f.write("es\tleon\n")
        for s, o in itertools.product(["el vecino", "la niña", "el niño"], ["una puerta", "el camino largo", "la casa grande"]):
            es = f"{s} abre {o} mañana."
            f.write(f"{es}\t{fake(es)}\n")
        f.write(f"{ev[0]['es']}\t{ev[0]['leon']}\n")                      # fuga exacta
        f.write(f"{ev[1]['es']} ya\t{ev[1]['leon']} ya\n")                # casi duplicado
    lex = tmp_path / "kb_lex.tsv"
    lex.write_text("es\tleon\tpos\nniño; chaval\tneñu\tnom.\ncasa\tḷḷar\tnom.\ncamino real\tcuelmu reḷ\tnom.\n", encoding="utf-8")
    notes = tmp_path / "kb_notes.txt"
    notes.write_text("La terminación -o del castellano suele ser -u en la lengua inventada.\n\n"
                     "El grupo inicial l- se palataliza en ḷḷ- en posición inicial de palabra.", encoding="utf-8")
    return pairs, lex, notes


def build_kb(cfg, kb_files):
    pairs, lex, notes = kb_files
    s1 = kb.ingest(cfg, [pairs], "pair", "Sintetico", "CC0")
    s2 = kb.ingest(cfg, [lex], "lexicon", "Sintetico", "CC0")
    s3 = kb.ingest(cfg, [notes], "text", "Sintetico", "CC0", lang="es")
    return s1, s2, s3


def test_leak_guard():
    g = LeakGuard(["El niño come pan en la casa grande hoy."])
    assert g.is_leak("el niño come pan en la casa grande hoy!")             # exacto tras normalizar
    assert g.is_leak("Mañana el niño come pan en la casa grande hoy.")      # casi duplicado
    assert not g.is_leak("La vecina abre una puerta mañana.")
    assert not g.is_leak("niño")                                            # frase corta: solo igualdad exacta


def test_ingest_filters_leaks_and_duplicates(cfg, kb_files):
    s1, s2, s3 = build_kb(cfg, kb_files)
    assert s1["leak_removed"] == 2 and s1["added"] == 9
    assert s2["added"] == 3 and s3["added"] == 1   # dos parrafos cortos caben en un fragmento
    again = kb.ingest(cfg, [kb_files[0]], "pair", "Sintetico", "CC0")
    assert again["added"] == 0 and again["duplicates"] == 9
    st = kb.stats(cfg)
    assert st["by_type"] == {"pair": 9, "lexicon": 3, "text": 1}
    assert all("Sintetico [CC0]" in k for k in st["by_source"])


def test_retrieval_hybrid_lexicon_notes(cfg, kb_files):
    build_kb(cfg, kb_files)
    r = Retriever.load(cfg)
    res = r.retrieve("el niño abre una puerta pronto.", "es2leon")
    assert res["pairs"] and "abre una puerta" in res["pairs"][0]["es"]
    assert {l["form"]: l["answer"] for l in res["lexicon"]}["niño"] == "neñu"
    assert res["notes"]
    # leon2es: se consulta por el lado leones y el vocabulario se invierte
    res2 = r.retrieve("la ḷḷar grande", "leon2es")
    assert res2["lexicon"][0]["answer"] == "casa"
    refs, _ = r.references("el niño abre una puerta pronto.", "es2leon")
    assert refs.startswith("Ejemplos de traducciones (castellano → leonés):") and "Vocabulario:" in refs
    assert len(refs) <= 1800


def test_exclude_identical_and_empty(cfg, kb_files):
    build_kb(cfg, kb_files)
    r = Retriever.load(cfg)
    q = "el vecino abre una puerta mañana."          # esta en la KB: no debe devolverse a si misma
    res = r.retrieve(q, "es2leon", exclude_texts=(q,))
    assert all(e["es"] != q for e in res["pairs"])
    assert format_references({"pairs": [], "lexicon": [], "notes": []}, "es2leon") is None


def test_run_with_rag(cfg, kb_files):
    build_kb(cfg, kb_files)
    r = Retriever.load(cfg)
    specs = [{"name": "m", "kind": "general", "backend": "mock",
              "options": {"mode": "copy", "refs_replace": {"es2leon": [("niño", "neñu"), ("niña", "neña"), ("casa", "ḷḷar"), ("camino", "cuelmu")]}}},
             {"name": "nllb", "kind": "specialized", "backend": "hf_seq2seq", "options": {}}]
    run_phase(cfg, specs, "screening", ["es2leon"], runs=1, arms=["x"], retrievers={"x": r})
    recs = read_records(run_path(cfg, "screening", "m+rag-x", "es2leon", 1))
    assert len(recs) == 10
    rec = next(iter(recs.values()))
    assert rec["error"] is None and rec["refs"] and rec["rag_s"] >= 0 and set(rec["refs_n"]) == {"pairs", "lexicon", "notes"}
    assert not run_path(cfg, "screening", "nllb+rag-x", "es2leon", 1).exists()      # especializados omitidos
    # sin RAG el mismo mock no recibe referencias: sus salidas no cambian
    run_phase(cfg, specs[:1], "screening", ["es2leon"], runs=1)
    plain = read_records(run_path(cfg, "screening", "m", "es2leon", 1))
    assert all(plain[i]["hyp"] == plain[i]["src"] for i in plain)
    # el evaluador trata m y m+rag como modelos distintos
    res = evaluate_phase(cfg, "screening", with_comet=False)
    m = res["models"] if isinstance(res, dict) else json.load(open(cfg["results_dir"] + "/screening/metrics.json"))["models"]
    assert "m" in m and "m+rag-x" in m
    assert m["m+rag-x"]["directions"]["es2leon"]["aggregate"]["chrf_pp"]["mean"] > m["m"]["directions"]["es2leon"]["aggregate"]["chrf_pp"]["mean"]


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


def test_import_documents_and_variety_filter(cfg, tmp_path):
    wik = tmp_path / "wik.jsonl"
    _write_jsonl(wik, [{"id": "w1", "documento": "Leonés: Febreiru (sustantivo). Significado (inglés): February. Etimología: Latin.",
                        "metadatos": {"tipo": "lexico", "variedad": "leonés", "fuente": "Wiktionary (en), CC BY-SA 4.0",
                                      "leones": "Febreiru", "categoria": "sustantivo"}}])
    ape = tmp_path / "ape.jsonl"
    _write_jsonl(ape, [
        {"id": "a1", "documento": "x", "metadatos": {"tipo": "lexico", "variedad": "asturiano", "fuente": "Apertium (GPL-3.0)",
                                                      "castellano": "ganglioma", "asturiano": "ganglioma", "categoria": "sustantivo"}},
        {"id": "a2", "documento": "x", "metadatos": {"tipo": "lexico", "variedad": "asturiano", "fuente": "Apertium (GPL-3.0)",
                                                      "castellano": ", en especial", "asturiano": ", cuantimás", "categoria": "adverbio"}}])
    nor = tmp_path / "nor.jsonl"
    _write_jsonl(nor, [
        {"id": "n1", "documento": "Normes — Índiz de verbos\nEl verbo asturiano «aparrar» se conjuga como «falar».",
         "metadatos": {"tipo": "norma", "subtipo": "indice_verbos", "variedad": "asturiano", "fuente": "© Academia de la Llingua Asturiana — Normes"}},
        {"id": "n2", "documento": "Normes — regla: la «h» ye muda.",
         "metadatos": {"tipo": "norma", "subtipo": "regla", "variedad": "asturiano", "fuente": "© Academia de la Llingua Asturiana — Normes"}}])
    s_w = kb.ingest(cfg, [wik], "auto")
    s_a = kb.ingest(cfg, [ape], "auto")
    s_n = kb.ingest(cfg, [nor], "auto")
    assert s_w["added"] == 1 and s_a["added"] == 1 and s_a["identical_dropped"] == 1
    assert s_n["added"] == 1 and s_n["verb_index_dropped"] == 1
    ents = {e["src_id"]: e for e in kb.load_entries(cfg)}
    assert ents["w1"]["gloss"] == "February" and ents["w1"]["license"] == "CC BY-SA 4.0" and ents["w1"]["variety"] == "leonés"
    assert ents["a2"]["es"] == "en especial" and ents["a2"]["leon"] == "cuantimás" and ents["a2"]["license"] == "GPL-3.0"
    assert "derechos reservados" in ents["n2"]["license"]
    # leon2es con glosa en ingles (solo Wiktionary)
    r = Retriever.load(cfg)
    res = r.retrieve("El mes de Febreiru es frío.", "leon2es")
    assert res["lexicon"][0]["answer"].startswith("February")
    # es2leon: la entrada de Apertium aparece solo si no se filtra la variedad
    assert any(l["answer"] == "cuantimás" for l in r.retrieve("Vino, en especial, por la tarde.", "es2leon")["lexicon"])
    cfg["rag"]["include_varieties"] = ["leonés"]
    r2 = Retriever.load(cfg)
    assert not r2.retrieve("Vino, en especial, por la tarde.", "es2leon")["lexicon"]
    assert r2.retrieve("El mes de Febreiru es frío.", "leon2es")["lexicon"]
    assert kb.stats(cfg)["by_variety"] == {"leonés": 1, "asturiano": 2}


def test_rag_tag_separates_variants(cfg, kb_files):
    build_kb(cfg, kb_files)
    spec = [{"name": "m", "kind": "general", "backend": "mock", "options": {}}]
    cfg["rag"]["k_notes"] = 0
    r0 = Retriever.load(cfg)
    run_phase(cfg, spec, "screening", ["es2leon"], runs=1, arms=["nonotes"], retrievers={"nonotes": r0}, limit=3)
    cfg["rag"]["k_notes"] = 2
    r2 = Retriever.load(cfg)
    run_phase(cfg, spec, "screening", ["es2leon"], runs=1, arms=["notes"], retrievers={"notes": r2}, limit=3)
    a = read_records(run_path(cfg, "screening", "m+rag-nonotes", "es2leon", 1))
    b = read_records(run_path(cfg, "screening", "m+rag-notes", "es2leon", 1))
    assert len(a) == len(b) == 3
    assert all(r["refs_n"]["notes"] == 0 for r in a.values()) and any(r["refs_n"]["notes"] > 0 for r in b.values())


def test_wiktionary_translated_and_multi_entries(cfg, tmp_path):
    f = tmp_path / "wik_es.jsonl"
    meta = {"tipo": "lexico", "variedad": "leonés", "fuente": "Wiktionary (en), CC BY-SA 4.0 — glosas traducidas"}
    _write_jsonl(f, [
        {"id": "w1", "documento": "x", "metadatos": {**meta, "leones": "augua", "castellano": "agua", "categoria": "sustantivo", "glosa_en": "water", "es_variante": False}},
        {"id": "w2", "documento": "x", "metadatos": {**meta, "leones": "agüa", "castellano": "agua", "categoria": "sustantivo", "glosa_en": "water", "es_variante": True, "nota": "variante regional: Cepeda"}},
        {"id": "w3", "documento": "x", "metadatos": {**meta, "leones": "albidrare", "castellano": "pensar; imaginar", "categoria": "verbo", "es_variante": False}},
        {"id": "w4", "documento": "x", "metadatos": {**meta, "leones": "camentare", "castellano": "pensar", "categoria": "verbo", "es_variante": False}}])
    assert kb.ingest(cfg, [f], "auto")["added"] == 4
    r = Retriever.load(cfg)
    lex = r.retrieve("Necesito agua y pensar un poco.", "es2leon")["lexicon"]
    ans = {l["form"]: l["answer"] for l in lex}
    assert ans["agua"] == "augua"                                   # la variante no aparece en es2leon
    assert set(ans["pensar"].split(" / ")) == {"albidrare", "camentare"}
    back = r.retrieve("Hay agüa aquí.", "leon2es")["lexicon"]       # pero si se busca en leon2es
    assert back[0]["answer"] == "agua"


# ---------------------------------------------------------------- lexico normalizado
def _eq(es, tipo="equivalente", conf="alta", fuentes=("pallabreiru",), orden=0, propio=False, identico=False):
    return {"es": es, "tipo": tipo, "conf": conf, "fuentes": list(fuentes), "orden": orden, "propio": propio, "identico": identico}


def _rec(i, lema, eqs, variedad="leonés", defs=(), **kw):
    return {"id": f"lex-{i}", "schema": "lexico-norm-1", "variedad": variedad, "lema": lema, "formas": [], "fem": None,
            "genero": None, "categoria": kw.get("categoria"), "nota": None, "equivalentes": eqs,
            "definiciones": [{"texto": d, "truncada": False, "fuentes": ["pallabreiru"]} for d in defs],
            "conf": "alta", "prio": 200, "fuentes": ["pallabreiru"], "orig": []}


def test_lexnorm_classify():
    from bench.rag import lexnorm
    assert lexnorm.classify("llobu", "lobo")[:2] == ("equivalente", "alta")
    t, c = lexnorm.classify("taba", "persona que cuida de las vacas en el monte")
    assert t == "glosa" and c == "baja"
    t, c = lexnorm.classify("¡oñe!", "¡hombre!")
    assert t == "expresion"
    t, c = lexnorm.classify("a la fuina", "a la carrera")
    assert t in ("locucion", "equivalente") and c in ("alta", "media")


@pytest.fixture
def norm_cfg(cfg, tmp_path):
    f = tmp_path / "lexico_normalizado.jsonl"
    recs = [
        _rec(1, "llobu", [_eq("lobo", fuentes=("alderique", "pallabreiru"))]),
        _rec(2, "llobu", [_eq("lobo", fuentes=("apertium",))], variedad="asturiano"),
        _rec(3, "home", [_eq("hombre"), _eq("¡hombre!", tipo="expresion", orden=1)]),
        _rec(4, "oñe", [_eq("¡hombre!", tipo="expresion")]),
        _rec(5, "taba", [], defs=["juego de niños con un hueso"]),
        _rec(6, "pouza", [_eq("fosa", orden=0), _eq("sepultura", orden=1)], defs=["charca de agua"]),
        _rec(7, "comere", [_eq("comer", tipo="equivalente", conf="baja", fuentes=("pallabreiru",))]),
        _rec(8, "vaca", [_eq("vaca", identico=True)]),
        _rec(9, "augua", [_eq("agua")]),
        _rec(10, "aldea", [_eq("persona que vive en el campo", tipo="glosa", conf="baja")]),
    ]
    _write_jsonl(f, recs)
    cfg["_norm_file"] = str(f)
    return cfg


def test_normalized_ingest_and_ranking(norm_cfg):
    cfg = norm_cfg
    s = kb.ingest(cfg, [cfg["_norm_file"]], "auto")
    assert s["added"] >= 8
    r = Retriever.load(cfg)
    es = r.retrieve("El lobo bebe agua.", "es2leon")["lexicon"]
    ans = {l["form"]: l["answer"] for l in es}
    assert ans["lobo"].split(" / ")[0] == "llobu"                       # leones antes que asturiano; fuentes concordantes
    assert ans["agua"] == "augua"
    # la interjeccion no se usa como equivalente de "hombre" y la glosa baja no se ofrece como traduccion
    assert "oñe" not in (r.retrieve("Un hombre.", "es2leon")["lexicon"][0]["answer"])
    assert not r.retrieve("La aldea es grande.", "es2leon")["lexicon"] or \
        all("aldea" != l["form"] for l in r.retrieve("La aldea es grande.", "es2leon")["lexicon"])


def test_normalized_definitions_only_leon2es(norm_cfg):
    cfg = norm_cfg
    kb.ingest(cfg, [cfg["_norm_file"]], "auto")
    r = Retriever.load(cfg)
    out = r.retrieve("La taba estaba en la pouza.", "leon2es")
    kinds = {l["form"]: l for l in out["lexicon"]}
    assert kinds["taba"].get("kind") == "def" or "definition" in json.dumps(kinds["taba"]).lower() or kinds["taba"]["answer"]
    assert kinds["pouza"]["answer"].startswith("fosa")                  # hay equivalente: manda sobre la definicion
    refs = format_references(out, "leon2es")
    assert "no son traducciones literales" in refs
    # en es2leon nunca se ofrecen definiciones como traduccion
    assert not any(l.get("kind") == "def" for l in r.retrieve("el juego de niños", "es2leon")["lexicon"])


def test_normalized_options_and_lemma(norm_cfg):
    cfg = norm_cfg
    kb.ingest(cfg, [cfg["_norm_file"]], "auto")
    cfg["rag"]["lex_defs"] = False
    r = Retriever.load(cfg)
    out = r.retrieve("La taba estaba aquí.", "leon2es")["lexicon"]
    assert all(l["form"] != "taba" for l in out)                        # sin definiciones
    cfg["rag"]["lex_defs"] = True
    cfg["rag"]["lex_min_conf"] = "alta"
    r = Retriever.load(cfg)
    out = r.retrieve("Quiero comer.", "es2leon")["lexicon"]
    assert all(l["answer"] != "comere" for l in out)                    # confianza baja filtrada
    # un par identico (vaca) no debe activar la lematizacion hacia otra palabra
    cfg["rag"]["lex_min_conf"] = "media"
    r = Retriever.load(cfg)
    out = r.retrieve("La vaca come.", "es2leon")["lexicon"]
    assert all(l["form"] != "vaca" for l in out)
