"""
Archivo de configuración de la linea de comandos para poder llamar a las distintas funciones del banco de pruebas
"""

import argparse

from bench import data as data_mod
from bench.config import DIRECTIONS, PHASES, load_config, load_models, select_models


def _add_selection(p):
    p.add_argument("--models", nargs="+", help="nombres de modelo (ver list-models)")
    p.add_argument("--group", choices=["all", "general", "specialized", "api", "local", "gpu", "cpu"], default="all")
    p.add_argument("--models-file", help="YAML alternativo de modelos")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bench", description="Banco de pruebas de LEGIA (leones <-> castellano)")
    ap.add_argument("--config", help="YAML de configuracion (por defecto configs/bench.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare-data", help="genera validation/screening/evaluation (pares de El Prencipicu por defecto)")
    p.add_argument("--pairs-file", help="TSV/CSV/JSONL de pares (es, leon[, id]); por defecto data.pairs_file de bench.yaml")
    p.add_argument("--source-dir", help="carpeta con los ficheros FLORES+ ya descargados (spa_Latn / ast_Latn)")

    p = sub.add_parser("prepare-gguf", help="convierte el checkpoint original a GGUF F32 (para llama.cpp)")
    _add_selection(p)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("gguf-info", help="comprueba que el GGUF es F32 puro")
    _add_selection(p)

    p = sub.add_parser("serve-cmd", help="imprime los argumentos de llama-server de un modelo")
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--threads", type=int, help="hilos de llama-server (por defecto server_threads de bench.yaml)")
    p.add_argument("--models-file")

    p = sub.add_parser("timing", help="rendimiento medido (timing.json) y estimacion de lo que falta")
    p.add_argument("--phase", choices=PHASES, default="evaluation")
    p.add_argument("--pairs", type=int, help="oraciones por direccion y ejecucion (por defecto, tamano del conjunto)")

    p = sub.add_parser("list-models", help="lista los modelos configurados")
    p.add_argument("--models-file")

    p = sub.add_parser("check-models", help="comprueba que los checkpoints de Hugging Face existen")
    _add_selection(p)

    p = sub.add_parser("show-prompt", help="muestra el prompt que recibira un modelo")
    p.add_argument("--arm", help="brazo del RAG: anade al prompt el bloque <referencia> recuperado para el texto")
    p.add_argument("--direction", choices=DIRECTIONS, default="es2leon")
    p.add_argument("--text", default="Texto de ejemplo.")

    p = sub.add_parser("run", help="ejecuta las traducciones (reanudable)")
    p.add_argument("--phase", choices=PHASES, required=True)
    p.add_argument("--directions", nargs="+", choices=DIRECTIONS, default=list(DIRECTIONS))
    p.add_argument("--runs", type=int, help="sobrescribe las ejecuciones de la fase")
    p.add_argument("--limit", type=int, help="solo las N primeras oraciones (pruebas rapidas)")
    p.add_argument("--cpu-fallback", action="store_true",
                   help="ejecuta los modelos llamacpp con Transformers en CPU (float32) si no hay llama-server")
    p.add_argument("--arms", nargs="+", metavar="BRAZO",
                   help="configuraciones de RAG a ejecutar con cada modelo, cargandolo una sola vez: `none` (sin RAG) y/o brazos de "
                        "bench.yaml > rag.arms; `all` = none + todos los brazos (ablacion completa). Por defecto: none")
    p.add_argument("--rag", action="store_true", help="atajo de --arms con todos los brazos de RAG (sin `none`)")
    _add_selection(p)

    p = sub.add_parser("rag-ingest", help="anade pares, vocabulario o notas a la base de conocimiento")
    p.add_argument("files", nargs="+")
    p.add_argument("--type", choices=["pair", "lexicon", "text", "auto"], required=True,
                   help="auto = JSONL con esquema {id, documento, metadatos} (Wiktionary, Apertium, normas)")
    p.add_argument("--source", help="nombre de la fuente (obligatorio salvo --type auto)")
    p.add_argument("--license", help="licencia o estado de permiso (obligatorio salvo --type auto)")
    p.add_argument("--variety", help="variedad lingüistica de los datos (p. ej. leonés, asturiano)")
    p.add_argument("--keep-identical", action="store_true", help="auto: conservar pares con castellano == asturiano")
    p.add_argument("--keep-verb-index", action="store_true", help="auto: conservar el indice de verbos de las normas")
    p.add_argument("--lang", choices=["es", "leon"], help="idioma de los textos (solo --type text)")
    p.add_argument("--arm", help="brazo del RAG al que se anade (data/rag/<brazo>); sin el, la base comun data/rag")
    p.add_argument("--keep-eval", action="store_true", help="NO filtrar frases de validation/screening/evaluation (no recomendado)")

    p = sub.add_parser("rag-setup", help="construye el lexico y la base de CADA brazo de la ablacion (bench.yaml > rag.arms)")
    p.add_argument("--alderique", default="data/fuentes/diccionario_leones_completo.json")
    p.add_argument("--pallabreiru", default="data/fuentes/pallabreiru_leones.json")
    p.add_argument("--wiktionary", help="solo si algun brazo lo usa")
    p.add_argument("--apertium", help="solo si algun brazo lo usa")

    p = sub.add_parser("keys", help="muestra cuantas claves de API hay configuradas (sin imprimirlas)")
    p.add_argument("--check", action="store_true", help="lanza una peticion minima con cada clave para comprobar que funciona")
    _add_selection(p)

    p = sub.add_parser("rag-lexicon", help="normaliza fuentes de vocabulario en un unico JSONL (todas opcionales)")
    p.add_argument("--wiktionary", help="wiktionary_leones_es.jsonl")
    p.add_argument("--alderique", help="diccionario_leones_completo.json")
    p.add_argument("--pallabreiru", help="pallabreiru_leones.json")
    p.add_argument("--apertium", help="apertium_spa_ast.jsonl (opcional; asturiano)")
    p.add_argument("--out", required=True, help="lexico_normalizado.jsonl de salida")
    p.add_argument("--review", type=int, default=0, metavar="N", help="ademas escribe <out>.revision.tsv con N entradas al azar para revisarlas a mano")

    sub.add_parser("rag-build", help="(re)construye el indice ChromaDB")
    sub.add_parser("rag-stats", help="resumen de la base de conocimiento")

    p = sub.add_parser("rag-search", help="muestra la informacion que se recuperaria para una frase")
    p.add_argument("--arm", help="brazo del RAG (por defecto, todos)")
    p.add_argument("--direction", choices=DIRECTIONS, default="es2leon")
    p.add_argument("--text", required=True)

    p = sub.add_parser("evaluate", help="calcula metricas y genera report.md / summary.csv")
    p.add_argument("--phase", choices=PHASES, required=True)
    p.add_argument("--models", nargs="+")
    p.add_argument("--no-comet", action="store_true")

    p = sub.add_parser("report", help="regenera report.md desde metrics.json")
    p.add_argument("--phase", choices=PHASES, required=True)

    p = sub.add_parser("plots", help="genera los graficos (results/<fase>/figures) desde metrics.json")
    p.add_argument("--phase", choices=PHASES, required=True)

    p = sub.add_parser("show-arms", help="lista los brazos de RAG configurados y el estado de sus bases")

    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "prepare-data":
        m = data_mod.prepare(cfg, args.pairs_file, args.source_dir)
        print(f"Pares validos: {m['valid_pairs']} (descartados: {m['filtered']})")
        print(f"Subconjuntos: {m['sizes']}")
    elif args.cmd == "prepare-gguf":
        from bench import gguf as gg
        for s in select_models(load_models(args.models_file), args.models, args.group):
            if s["backend"] == "llamacpp":
                gg.prepare(s, args.force)
        gg.print_info([s for s in select_models(load_models(args.models_file), args.models, args.group) if s["backend"] == "llamacpp"])
    elif args.cmd == "gguf-info":
        from bench import gguf as gg
        gg.print_info([s for s in select_models(load_models(args.models_file), args.models, args.group) if s["backend"] == "llamacpp"])
    elif args.cmd == "serve-cmd":
        from bench import gguf as gg
        spec = select_models(load_models(args.models_file), [args.model])[0]
        print(" ".join(f'"{a}"' if " " in a else a for a in gg.serve_args(spec, port=args.port, threads=args.threads or cfg.get("server_threads", 2))))
    elif args.cmd == "timing":
        from bench.timing import show
        show(cfg, args.phase, args.pairs)
    elif args.cmd == "list-models":
        for s in load_models(args.models_file):
            tag = "" if s["enabled"] is True else f"  [enabled={s['enabled']}]"
            print(f"{s['name']:32s} {s['kind']:12s} {s['backend']:11s} {s.get('model_id') or s['options'].get('model_ids')}{tag}")
    elif args.cmd == "check-models":
        from huggingface_hub import model_info
        specs = select_models(load_models(args.models_file), args.models, args.group)
        for s in specs:
            ids = [s["model_id"]] if s.get("model_id") else list(s["options"].get("model_ids", {}).values())
            if s["backend"] not in ("hf_causal", "hf_seq2seq", "llamacpp"):
                print(f"[API ] {s['name']}: {ids[0]} (verificar en la documentacion del proveedor)")
                continue
            for mid in ids:
                try:
                    info = model_info(mid)
                    gated = "gated" if getattr(info, "gated", False) else "abierto"
                    print(f"[ OK ] {s['name']}: {mid} ({gated})")
                except Exception as exc:
                    print(f"[FAIL] {s['name']}: {mid} -> {type(exc).__name__}")
    elif args.cmd == "show-prompt":
        from bench.prompts import build_messages
        refs = None
        if args.arm:
            from bench.config import arm_cfg
            from bench.rag import Retriever
            refs, _ = Retriever.load(arm_cfg(cfg, args.arm)).references(args.text, args.direction)
        system, user = build_messages(args.text, args.direction, cfg.get("orthographic_norm"), refs)
        print("--- sistema ---\n" + system + "\n--- usuario ---\n" + user)
    elif args.cmd == "run":
        from bench.runner import run_phase
        specs = select_models(load_models(args.models_file), args.models, args.group)
        if args.cpu_fallback:
            specs = [{**s, "backend": "hf_causal"} if s["backend"] == "llamacpp" else s for s in specs]
        from bench.config import rag_arms
        known = list(rag_arms(cfg))
        want = list(args.arms or [])
        if args.rag:
            want += known
        if "all" in want:
            want = ["none"] + known
        want = list(dict.fromkeys(want)) or ["none"]
        bad = [a for a in want if a != "none" and a not in known]
        if bad:
            raise SystemExit(f"Brazos de RAG desconocidos: {bad}. Disponibles: none, all, {', '.join(known)}")
        run_phase(cfg, specs, args.phase, args.directions, runs=args.runs, limit=args.limit,
                  arms=[None if a == "none" else a for a in want])
    elif args.cmd == "rag-ingest":
        from bench.rag import kb
        if args.arm:
            from bench.config import arm_cfg
            cfg = arm_cfg(cfg, args.arm)
        st = kb.ingest(cfg, args.files, args.type, args.source, args.license, args.lang, not args.keep_eval,
                       args.variety, args.keep_identical, args.keep_verb_index)
        print(st)
        print("El indice se reconstruye solo al ejecutar con ese brazo.")
    elif args.cmd == "rag-lexicon":
        import json as _json
        from collections import Counter as _C
        from bench.rag import lexnorm
        st = _C()
        stop = lexnorm.load_stopwords(cfg.get("rag", {}).get("stopwords_file") and __import__("bench.config", fromlist=["resolve"]).resolve(cfg["rag"]["stopwords_file"]))
        recs = lexnorm.build(args.wiktionary, args.alderique, args.pallabreiru, args.apertium, st, stop)
        lexnorm.write(recs, args.out)
        rep = lexnorm.report(recs)
        rep["entrada"] = dict(st)
        print(_json.dumps(rep, indent=2, ensure_ascii=False))
        from pathlib import Path
        _p = Path(args.out)
        _p.with_suffix(".report.json").write_text(_json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.review:
            print(f"Hoja de revision: {lexnorm.write_review(recs, _p.with_suffix('.revision.tsv'), args.review)}")
        print("Siguiente paso: rag-ingest", args.out, "--type auto")
    elif args.cmd == "rag-setup":
        import json as _json
        from bench.rag import setup as rag_setup
        rep = rag_setup.setup(cfg, {"alderique": args.alderique, "pallabreiru": args.pallabreiru,
                                    "wiktionary": args.wiktionary, "apertium": args.apertium})
        for arm, r in rep["arms"].items():
            lx = r["lexico"]
            print(f"{arm:12s} fuentes={'+'.join(r['sources']):22s} lemas={lx['registros']:6d} equivalentes={lx['equivalentes']:6d} "
                  f"definiciones={lx['definiciones']:6d} descartes={_json.dumps({k: v for k, v in r['entrada_y_descartes'].items() if 'gramatical' in k or 'fuga' in k})}")
        print("Informe completo (para la memoria): data/rag/setup_report.json")
    elif args.cmd == "show-arms":
        from bench.config import arm_cfg, rag_arms
        from bench.rag import kb
        for arm, srcs in rag_arms(cfg).items():
            stc = kb.stats(arm_cfg(cfg, arm))
            print(f"{arm:12s} fuentes={'+'.join(srcs):22s} entradas={stc['total']}" + ("" if stc["total"] else "   <- vacia: ejecuta rag-setup"))
    elif args.cmd == "keys":
        from bench.backends.api import GeminiBackend, GroqBackend, read_keys
        for cls in (GeminiBackend, GroqBackend):
            print(f"{cls.provider:7s}: {len(read_keys(*cls.key_vars))} clave(s)  (variables: {', '.join(cls.key_vars)})")
        if args.check:
            from bench.backends import make_backend
            for sp in select_models(load_models(args.models_file), args.models, "api"):
                be = make_backend({**sp, "options": {**sp["options"], "key_strategy": "sequential"}}, cfg)
                be.load()
                be.max_retries = 1
                for key in list(be.pool.keys):
                    for other in be.pool.keys:
                        other.alive = other is key
                    try:
                        be.translate("Hola.", "es2leon")
                        res = "OK" if key.alive else f"retirada: {key.reason}"
                    except Exception as exc:   # noqa: BLE001
                        res = f"{type(exc).__name__}: {str(exc)[:120]}"
                    print(f"  {sp['name']:26s} clave {key.idx}: {res}")
    elif args.cmd == "rag-build":
        from bench.config import arm_cfg, rag_arms
        from bench.rag import Retriever
        for arm in rag_arms(cfg):
            Retriever.load(arm_cfg(cfg, arm), rebuild=True)
        print("Indices construidos.")
    elif args.cmd == "rag-stats":
        import json as _json
        from bench.config import arm_cfg, rag_arms
        from bench.rag import kb
        print(_json.dumps({arm: kb.stats(arm_cfg(cfg, arm)) for arm in rag_arms(cfg)}, indent=2, ensure_ascii=False))
    elif args.cmd == "rag-search":
        from bench.config import arm_cfg, rag_arms
        from bench.rag import Retriever
        for arm in ([args.arm] if args.arm else list(rag_arms(cfg))):
            refs, hits = Retriever.load(arm_cfg(cfg, arm)).references(args.text, args.direction)
            print(f"=== {arm} ===\n{refs or '(sin resultados)'}")
    elif args.cmd == "evaluate":
        from bench.evaluate import evaluate_phase
        from bench.report import write_report
        evaluate_phase(cfg, args.phase, models=args.models, with_comet=not args.no_comet)
        print(f"Informe: {write_report(cfg, args.phase)}")
        try:
            from bench.plots import make_plots
            print(f"Graficos: {len(make_plots(cfg, args.phase))} en results/{args.phase}/figures")
        except ImportError:
            print("(matplotlib no esta instalado: sin graficos)")
    elif args.cmd == "report":
        from bench.report import write_report
        print(f"Informe: {write_report(cfg, args.phase)}")
    elif args.cmd == "plots":
        from bench.plots import make_plots
        for pth in make_plots(cfg, args.phase):
            print(pth)