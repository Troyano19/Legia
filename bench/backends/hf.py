"""Backends locales con Hugging Face Transformers (LLM causales y traductores especializados)."""
import gc
import time

from bench.backends.base import Backend, GenResult
from bench.prompts import build_messages, build_plain


def _torch():
    import torch
    return torch


def _device_info():
    torch = _torch()
    return "cuda" if torch.cuda.is_available() else "cpu"


def _memory_snapshot() -> dict:
    out = {}
    torch = _torch()
    if torch.cuda.is_available():
        out["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    try:
        import psutil
        out["rss_gb"] = round(psutil.Process().memory_info().rss / 1e9, 3)
    except Exception:
        pass
    return out


def _free():
    gc.collect()
    torch = _torch()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class HFCausalBackend(Backend):
    def load(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        torch = _torch()
        self._set_seed = set_seed
        mid = self.spec["model_id"]
        device = _device_info()
        kwargs = {}
        quant = self.opts.get("quantization")
        if quant:
            if device != "cuda":
                raise RuntimeError(f"{self.spec['name']}: la cuantizacion {quant} requiere GPU CUDA")
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=quant == "4bit", load_in_8bit=quant == "8bit",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        # Precision uniforme: float32 en todos los modelos (bf16/fp16 -> fp32 no pierde informacion).
        # cfg["precision"] = "float32" (por defecto) | "native" (la del checkpoint; no se garantiza comparabilidad)
        want = self.cfg.get("precision", "float32")
        kwargs["dtype"] = torch.float32 if want == "float32" else "auto"
        if device == "cuda":
            kwargs["device_map"] = "auto"
        torch.set_num_threads(int(self.cfg.get("cpu_threads") or torch.get_num_threads()))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(mid)
        self.model = AutoModelForCausalLM.from_pretrained(mid, **kwargs).eval()
        if device == "cpu":
            self.model.to("cpu")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.chat = bool(self.opts.get("chat", True)) and bool(getattr(self.tok, "chat_template", None))
        self.tok.padding_side = "left"
        self.batch_size = int(self.opts.get("batch_size", self.cfg.get("cpu_batch", 4)))
        self.info = {
            "model_id": mid,
            "revision": getattr(self.model.config, "_commit_hash", None),
            "device": device,
            "dtype": str(self.model.dtype).replace("torch.", ""),
            "quantization": quant,
            "chat_template": self.chat,
            "load_time_s": round(time.perf_counter() - t0, 1),
        }
        self.info.update({f"after_load_{k}": v for k, v in _memory_snapshot().items()})
        self.seed = self.cfg["seed"]
        self._warmup()

    def _warmup(self):
        try:
            self._generate("Hola.", "es2leon", max_new_tokens=4)
        except Exception:
            pass
        torch = _torch()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _render(self, text, direction, references=None):
        norm = self.cfg.get("orthographic_norm")
        if not self.chat:
            return build_plain(text, direction, norm, references), False
        system, user = build_messages(text, direction, norm, references)
        kw = self.opts.get("chat_template_kwargs", {})
        try:
            prompt = self.tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True, **kw,
            )
        except Exception:
            prompt = self.tok.apply_chat_template(
                [{"role": "user", "content": f"{system}\n\n{user}"}],
                tokenize=False, add_generation_prompt=True, **kw,
            )
        return prompt, True

    def _generate(self, text, direction, max_new_tokens=None, references=None):
        torch = _torch()
        prompt, templated = self._render(text, direction, references)
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=not templated)
        max_in = self.opts.get("max_input_tokens")
        if max_in and enc["input_ids"].shape[1] > max_in:
            enc = {k: v[:, -max_in:] for k, v in enc.items()}
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        self._set_seed(self.seed)
        gen_kwargs = {"max_new_tokens": max_new_tokens or self.cfg["max_new_tokens"], "pad_token_id": self.tok.pad_token_id}
        if self.cfg.get("temperature", 0) == 0:
            gen_kwargs["do_sample"] = False
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None
        else:
            gen_kwargs.update(do_sample=True, temperature=self.cfg["temperature"])
        with torch.inference_mode():
            out = self.model.generate(**enc, **gen_kwargs)
        new = out[0, enc["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True)

    def translate_many(self, items, direction):
        """Generacion por lotes con relleno a la izquierda. En fp32 el relleno puede alterar el ultimo decimal
        de los logits; para latencia real se usa la fase `latency` (lote 1)."""
        torch = _torch()
        if len(items) == 1 or self.batch_size <= 1:
            return super().translate_many(items, direction)
        prompts = []
        for text, refs in items:
            p, templated = self._render(text, direction, refs)
            prompts.append(p)
        try:
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=not templated)
            max_in = self.opts.get("max_input_tokens")
            if max_in and enc["input_ids"].shape[1] > max_in:
                enc = {k: v[:, -max_in:] for k, v in enc.items()}
            enc = {k: v.to(self.model.device) for k, v in enc.items()}
            self._set_seed(self.seed)
            gk = {"max_new_tokens": self.cfg["max_new_tokens"], "pad_token_id": self.tok.pad_token_id, "do_sample": False,
                  "temperature": None, "top_p": None, "top_k": None}
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self.model.generate(**enc, **gk)
            wall = time.perf_counter() - t0
            n_in = enc["input_ids"].shape[1]
            return [GenResult(self.tok.decode(out[i, n_in:], skip_special_tokens=True),
                              {"latency_s": wall, "batch": len(items)}) for i in range(len(items))]
        except Exception:
            return super().translate_many(items, direction)    # ante un fallo del lote (p. ej. memoria) se reintenta uno a uno

    def translate(self, text, direction, references=None):
        torch = _torch()
        t0 = time.perf_counter()
        raw = self._generate(text, direction, references=references)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return GenResult(raw, {"latency_s": time.perf_counter() - t0})

    def memory(self):
        return _memory_snapshot()

    def close(self):
        self.model = None
        self.tok = None
        _free()


class HFSeq2SeqBackend(Backend):
    """NLLB-200, M2M-100 y Opus-MT (Marian, un checkpoint por direccion)."""

    def load(self):
        self.family = self.opts["family"]
        self.model = None
        self.tok = None
        self._loaded = None
        self.seed = self.cfg["seed"]
        from transformers import set_seed
        self._set_seed = set_seed
        torch = _torch()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.batch_size = int(self.opts.get("batch_size", self.cfg.get("cpu_batch", 4)))
        self.info = {"model_id": self.spec.get("model_id") or self.opts.get("model_ids"), "device": _device_info()}

    def _model_id(self, direction):
        if self.family == "marian":
            return self.opts["model_ids"][direction]
        return self.spec["model_id"]

    def _ensure(self, direction):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        mid = self._model_id(direction)
        if self._loaded == mid:
            return
        self.model = self.tok = None
        _free()
        t0 = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(mid)
        torch = _torch()
        want = self.cfg.get("precision", "float32")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(mid, dtype=torch.float32 if want == "float32" else "auto").eval()
        torch.set_num_threads(int(self.cfg.get("cpu_threads") or torch.get_num_threads()))
        self.info["dtype"] = str(self.model.dtype).replace("torch.", "")
        if _device_info() == "cuda":
            self.model.to("cuda")
        self._loaded = mid
        self.info.setdefault("revisions", {})[mid] = getattr(self.model.config, "_commit_hash", None)
        self.info.setdefault("load_time_s", {})[mid] = round(time.perf_counter() - t0, 1)
        self.info.update({f"after_load_{k}": v for k, v in _memory_snapshot().items()})

    def _encode(self, texts, direction):
        gen = {"num_beams": self.cfg.get("num_beams", 5), "max_new_tokens": self.cfg["max_new_tokens"]}
        if self.family in ("nllb", "m2m"):
            src, tgt = self.opts["lang_codes"][direction]
            self.tok.src_lang = src
            enc = self.tok(texts, return_tensors="pt", padding=True)
            gen["forced_bos_token_id"] = (self.tok.convert_tokens_to_ids(tgt) if self.family == "nllb"
                                          else self.tok.get_lang_id(tgt))
        else:
            # Opus-MT multilingue necesitaria el token de lengua destino al inicio (>>ast<<); los pares dedicados no
            prefix = self.opts.get("prefixes", {}).get(direction, "")
            enc = self.tok([prefix + t for t in texts], return_tensors="pt", padding=True)
        return enc, gen

    def translate_many(self, items, direction):          # los traductores especializados no admiten referencias
        torch = _torch()
        self._ensure(direction)
        texts = [t for t, _ in items]
        enc, gen = self._encode(texts, direction)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        self._set_seed(self.seed)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**enc, **gen)
        wall = time.perf_counter() - t0
        return [GenResult(self.tok.decode(out[i], skip_special_tokens=True), {"latency_s": wall, "batch": len(items)})
                for i in range(len(items))]

    def translate(self, text, direction, references=None):
        r = self.translate_many([(text, None)], direction)[0]
        return r

    def memory(self):
        return _memory_snapshot()

    def close(self):
        self.model = self.tok = None
        _free()