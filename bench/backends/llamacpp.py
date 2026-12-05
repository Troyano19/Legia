"""Backend de llama.cpp (llama-server). Es el camino para usar la GPU AMD (Radeon RX 590) con Vulkan.

El servidor se ejecuta en el anfitrion (Windows) con el binario `llama-server` de la compilacion Vulkan;
el banco de pruebas, dentro de Docker, habla con el por HTTP (API compatible con OpenAI).

options:
  server:      URL del servidor (por defecto env LLAMA_SERVER_URL o http://host.docker.internal:8080)
  gguf:        ruta del GGUF (relativa a la raiz del proyecto). Se usa para comprobar la precision y que el servidor
               tiene cargado ESE fichero.
  concurrency: peticiones simultaneas (= huecos -np del servidor)
  chat_template_kwargs: p. ej. {enable_thinking: false} (Qwen3)
  allow_non_f32: true para admitir un GGUF que no sea F32 (por defecto se rechaza: todos los modelos deben tener la misma precision)
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.backends.base import Backend, GenResult
from bench.config import resolve
from bench.prompts import build_messages, build_plain


def gguf_precision(path: Path) -> dict:
    """Tipos de tensor del GGUF: {'F32': n, ...}. Requiere el paquete `gguf`."""
    from gguf import GGUFReader
    counts = {}
    for t in GGUFReader(str(path)).tensors:
        name = t.tensor_type.name
        counts[name] = counts.get(name, 0) + 1
    return counts


class LlamaCppBackend(Backend):
    def load(self):
        import os

        import requests
        self._rq = requests
        self.url = (self.opts.get("server") or os.environ.get("LLAMA_SERVER_URL")
                    or "http://host.docker.internal:8080").rstrip("/")
        self.batch_size = self.concurrency = int(self.opts.get("concurrency", 1))
        self.seed = self.cfg["seed"]
        gguf = resolve(self.opts["gguf"]) if self.opts.get("gguf") else None
        prec = None
        if gguf is not None:
            if not gguf.exists():
                raise RuntimeError(f"No existe {gguf}. Genera el GGUF con `prepare-gguf --models {self.spec['name']}`.")
            prec = gguf_precision(gguf)
            if set(prec) != {"F32"} and not self.opts.get("allow_non_f32"):
                raise RuntimeError(f"{gguf.name} no es F32 puro ({prec}). Todos los modelos deben usar la misma precision; "
                                   f"regeneralo con `prepare-gguf` (o usa allow_non_f32 bajo tu responsabilidad).")
        try:
            health = self._rq.get(f"{self.url}/health", timeout=10)
            health.raise_for_status()
            props = self._rq.get(f"{self.url}/props", timeout=10).json()
        except Exception as exc:
            raise RuntimeError(f"No se alcanza llama-server en {self.url} ({type(exc).__name__}: {exc}). "
                               f"Arrancalo con `scripts/run_gpu.ps1` o con `serve-cmd`.") from exc
        served = Path(str(props.get("model_path") or props.get("model_alias") or "")).name
        if gguf is not None and served and served != gguf.name:
            raise RuntimeError(f"El servidor tiene cargado '{served}' pero {self.spec['name']} necesita '{gguf.name}'. "
                               f"Reinicia llama-server con el modelo correcto.")
        gs = props.get("default_generation_settings", {})
        self.info = {
            "model_id": self.spec.get("model_id"), "backend": "llama.cpp", "server": self.url,
            "gguf": gguf.name if gguf else served, "gguf_tensor_types": prec, "dtype": "float32" if prec and set(prec) == {"F32"} else str(prec),
            "device": "gpu-vulkan (llama.cpp)", "n_ctx_slot": gs.get("n_ctx"),
            "total_slots": props.get("total_slots"), "build_info": props.get("build_info"),
        }
        need = int(self.cfg["max_new_tokens"]) + int(self.cfg.get("min_slot_ctx_margin", 1024))
        if gs.get("n_ctx") and gs["n_ctx"] < need:
            raise RuntimeError(f"Cada hueco de llama-server tiene {gs['n_ctx']} tokens de contexto y hacen falta {need} "
                               f"(max_new_tokens + prompt): arrancalo con -c {need * int(props.get('total_slots') or 1)} "
                               f"(ctx en models.yaml), o la generacion se cortaria antes que en los demas modelos")
        if self.concurrency > (props.get("total_slots") or self.concurrency):
            raise RuntimeError(f"concurrency={self.concurrency} supera los huecos del servidor ({props.get('total_slots')}); "
                               f"arrancalo con -np {self.concurrency}")
        self._warmup()

    def _payload(self, text, direction, references, max_tokens=None):
        norm = self.cfg.get("orthographic_norm")
        if self.opts.get("chat", True):
            system, user = build_messages(text, direction, norm, references)
            body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if self.opts.get("chat_template_kwargs"):
                body["chat_template_kwargs"] = self.opts["chat_template_kwargs"]
            path = "/v1/chat/completions"
        else:
            body = {"prompt": build_plain(text, direction, norm, references)}
            path = "/v1/completions"
        body.update(max_tokens=max_tokens or self.cfg["max_new_tokens"], temperature=0, top_k=1, top_p=1.0,
                    seed=self.seed, stream=False, cache_prompt=True)
        return path, body

    def _warmup(self):
        try:
            self.translate("Hola.", "es2leon")
        except Exception:
            pass

    def translate(self, text, direction, references=None):
        path, body = self._payload(text, direction, references)
        t0 = time.perf_counter()
        r = self._rq.post(self.url + path, json=body, timeout=(10, self.opts.get("timeout_s", 7200)))
        latency = time.perf_counter() - t0
        if r.status_code != 200:
            raise RuntimeError(f"llama-server {r.status_code}: {r.text[:300]}")
        j = r.json()
        ch = j["choices"][0]
        raw = ch["message"]["content"] if "message" in ch else ch["text"]
        if raw is None:
            raw = ""
        msg = ch.get("message") or {}
        reasoning = msg.get("reasoning_content") or ""          # llama-server separa el razonamiento si la plantilla lo marca
        if not reasoning and "</think>" in raw:
            reasoning = raw.split("</think>", 1)[0]
        return GenResult(raw, {"latency_s": latency, "finish_reason": ch.get("finish_reason"),
                               "reasoning_chars": len(reasoning) or None,
                               "completion_tokens": (j.get("usage") or {}).get("completion_tokens"),
                               "prompt_tokens": (j.get("usage") or {}).get("prompt_tokens")})

    def translate_many(self, items, direction):
        def one(it):
            text, refs = it
            try:
                return self.translate(text, direction, references=refs)
            except Exception as exc:
                return exc
        if self.concurrency <= 1:
            return [one(it) for it in items]
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(one, items))

    def memory(self):
        return {}      # la memoria la gestiona el proceso llama-server (no visible desde el contenedor)
