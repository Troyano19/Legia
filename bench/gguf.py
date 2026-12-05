"""Preparacion de los GGUF F32 y arranque de llama-server (GPU Vulkan).

Flujo:
  1. prepare-gguf   (en Docker)    : descarga el checkpoint ORIGINAL de Hugging Face y lo convierte a GGUF F32 (sin cuantizar).
  2. serve-cmd      (en Docker)    : imprime la orden de llama-server para un modelo.
  3. llama-server   (en Windows)   : `scripts/run_gpu.ps1` arranca el servidor de cada modelo y lanza el banco contra el.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from bench.config import resolve

CONVERTER = os.environ.get("LLAMA_CPP_CONVERT", "/opt/llama.cpp/convert_hf_to_gguf.py")


def gguf_path(spec) -> Path:
    g = spec["options"].get("gguf")
    if not g:
        raise SystemExit(f"{spec['name']} no tiene options.gguf")
    return resolve(g)


def prepare(spec, force=False) -> Path:
    """Descarga el modelo original y lo convierte a GGUF F32. No cuantiza: todos los pesos se guardan en float32."""
    from huggingface_hub import snapshot_download
    out = gguf_path(spec)
    if out.exists() and not force:
        print(f"[{spec['name']}] ya existe {out.name}")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    snap = snapshot_download(repo_id=spec["model_id"], token=token,
                             allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*"])
    if not Path(CONVERTER).exists():
        raise SystemExit(f"No encuentro el conversor {CONVERTER}. En la imagen Docker se instala en /opt/llama.cpp; "
                         f"fuera de ella define LLAMA_CPP_CONVERT.")
    cmd = [sys.executable, CONVERTER, snap, "--outtype", "f32", "--outfile", str(out)]
    print("[prepare-gguf]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out


def info(spec) -> dict:
    """Tipos de tensor, arquitectura y tamano del GGUF (para demostrar que es F32 puro)."""
    from gguf import GGUFReader
    p = gguf_path(spec)
    if not p.exists():
        return {"name": spec["name"], "file": p.name, "error": "no existe: ejecuta prepare-gguf", "pure_f32": False}
    r = GGUFReader(str(p))
    counts = {}
    for t in r.tensors:
        counts[t.tensor_type.name] = counts.get(t.tensor_type.name, 0) + 1
    arch = None
    f = r.fields.get("general.architecture")
    if f is not None:
        arch = bytes(f.parts[f.data[0]]).decode("utf-8")
    return {"name": spec["name"], "file": p.name, "size_gb": round(p.stat().st_size / 1e9, 3), "architecture": arch,
            "tensor_types": counts, "pure_f32": set(counts) == {"F32"}}


def serve_args(spec, host="0.0.0.0", port=8080, threads=2) -> list[str]:
    """Argumentos de llama-server. Contexto total = ctx (cada hueco -np recibe ctx/np).
    La ruta del GGUF va RELATIVA a la raiz del proyecto: el script la ejecuta con ese directorio de trabajo."""
    from bench.config import profile_name
    ll = dict(spec["options"].get("llama", {}))
    prof = profile_name()
    if prof:                                                  # p. ej. options.llama_laptop: {ngl: 14}
        ll.update(spec["options"].get(f"llama_{prof}", {}))
    g = spec["options"]["gguf"]
    np_ = int(ll.get("np", 1))
    args = ["-m", str(g), "--host", host, "--port", str(port), "-ngl", str(ll.get("ngl", 999)),
            "-np", str(np_), "-c", str(ll.get("ctx", 2048 * np_)), "-t", str(threads), "--jinja", "--no-webui"]
    if ll.get("flash_attn"):
        args += ["-fa", "on"]
    return args + [str(x) for x in ll.get("extra", [])]


def print_info(specs):
    print(json.dumps([info(s) for s in specs], indent=2, ensure_ascii=False))
