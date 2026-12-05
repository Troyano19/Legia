"""Backends de API: Groq y Google Gemini, con VARIAS CLAVES por proveedor.

Claves (en .env, separadas por comas; tambien valen las variables de una sola clave del banco anterior):
    GEMINI_API_KEYS=clave1,clave2,...     (o GOOGLE_API_KEYS / GOOGLE_API_KEY / GEMINI_API_KEY)
    GROQ_API_KEYS=clave1,clave2,...       (o GROQ_API_KEY)

Cada clave lleva su propio control de ritmo (rpm y tpm de models.yaml). Cuando una clave agota su cuota DIARIA
(o es rechazada por invalida) se retira y las peticiones siguen con las demas; el modelo solo se detiene
(QuotaExhausted, sin registrar errores) cuando no queda ninguna. Lo hecho queda guardado y se reanuda relanzando.

Limites POR CLAVE (claves de pago con mas cuota): se anaden a la clave con `|`:
    GROQ_API_KEYS=gsk_pago|rpm=1000|tpm=1000000|conc=64,gsk_gratis1,gsk_gratis2
    rpm / tpm  sustituyen a los de models.yaml para esa clave; conc = peticiones simultaneas de esa clave
    (si no se indica y la clave tiene rpm propio: conc = rpm/15, entre 4 y 128, suficiente con ~4 s por peticion).
Las claves sin `|...` usan los limites de models.yaml. Al reparto le da igual mezclar: cada clave va a su ritmo.

api.key_strategy (bench.yaml):
    parallel    reparte las peticiones entre todas las claves vivas (mas rapido: suma los limites por minuto)
    sequential  usa una clave hasta agotarla y entonces pasa a la siguiente
Las claves nunca se escriben en los resultados: solo su posicion (key_idx).
"""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from bench.backends.base import Backend, GenResult, QuotaExhausted
from bench.prompts import build_messages


def read_key_specs(*names) -> list[tuple[str, dict]]:
    """Lee claves de las variables indicadas (separadas por comas, punto y coma o espacios), sin duplicados.
    Cada clave puede llevar limites propios: `clave|rpm=1000|tpm=500000|conc=64`. Devuelve [(clave, {rpm, tpm, conc})]."""
    out, seen = [], set()
    for n in names:
        for item in (os.environ.get(n) or "").replace(";", ",").replace(" ", ",").split(","):
            parts = [x.strip() for x in item.strip().split("|")]
            k = parts[0]
            if not k or k in seen:
                continue
            ov = {}
            for kv in parts[1:]:
                name, _, val = kv.partition("=")
                name = name.strip().lower()
                if name not in ("rpm", "tpm", "conc") or not val.strip():
                    raise ValueError(f"Limite de clave no valido en {n}: '{kv}' (usa rpm=, tpm= o conc=)")
                ov[name] = int(float(val))
            seen.add(k)
            out.append((k, ov))
    return out


def read_keys(*names) -> list[str]:
    return [k for k, _ in read_key_specs(*names)]


class _Key:
    __slots__ = ("idx", "client", "alive", "reason", "next_ok", "tok_log", "n_ok", "gap", "tpm", "conc", "custom")

    def __init__(self, idx, client, rpm=None, tpm=None, conc=None, custom=False):
        self.idx, self.client = idx, client
        self.gap = 60.0 / rpm if rpm else 0.0
        self.tpm, self.conc, self.custom = tpm, conc, custom
        self.alive, self.reason = True, None
        self.next_ok = 0.0          # instante (monotonic) a partir del cual puede lanzar otra peticion
        self.tok_log = []           # [[t, tokens]] de los ultimos 60 s (se corrige con los tokens reales al responder)
        self.n_ok = 0


class KeyPool:
    """Reparto de peticiones entre claves con limite por clave. Seguro entre hilos."""

    def __init__(self, clients, rpm=None, tpm=None, strategy="parallel", clock=time.monotonic, sleep=time.sleep, limits=None):
        """limits: lista paralela a clients con {rpm, tpm, conc} propios de cada clave (vacio = los generales)."""
        if not clients:
            raise RuntimeError("No hay ninguna clave de API")
        limits = limits or [{}] * len(clients)
        self.keys = [_Key(i, c, lim.get("rpm", rpm), lim.get("tpm", tpm), lim.get("conc"), bool(lim))
                     for i, (c, lim) in enumerate(zip(clients, limits), 1)]
        self.strategy = strategy
        if strategy == "sequential":                    # la clave mas rapida primero
            self.keys.sort(key=lambda k: k.gap)
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()

    # ---- estado
    def alive(self):
        return [k for k in self.keys if k.alive]

    def retire(self, key, reason):
        with self._lock:
            if key.alive:
                key.alive, key.reason = False, reason
                left = sum(k.alive for k in self.keys)
                print(f"[claves] clave {key.idx}/{len(self.keys)} retirada ({reason}); quedan {left}")

    def cooldown(self, key, seconds):
        with self._lock:
            key.next_ok = max(key.next_ok, self._clock() + seconds)

    def summary(self):
        return [{"key_idx": k.idx, "alive": k.alive, "reason": k.reason, "requests_ok": k.n_ok,
                 "rpm": round(60 / k.gap) if k.gap else None, "tpm": k.tpm, "custom_limits": k.custom} for k in self.keys]

    # ---- reparto
    def _ready_at(self, key, est_tokens, now):
        t = key.next_ok
        if key.tpm:
            key.tok_log = [e for e in key.tok_log if now - e[0] < 60]
            used = sum(e[1] for e in key.tok_log)
            if key.tok_log and used + est_tokens > key.tpm:
                t = max(t, key.tok_log[0][0] + 60)      # hasta que caduque la peticion mas antigua de la ventana
        return t

    def acquire(self, est_tokens=0):
        """Bloquea hasta que una clave pueda lanzar una peticion y la reserva. QuotaExhausted si no queda ninguna.
        Devuelve la clave; su ultima entrada de tok_log (si hay tpm) se corrige luego con record_tokens()."""
        while True:
            with self._lock:
                live = self.alive()
                if not live:
                    reasons = "; ".join(f"clave {k.idx}: {k.reason}" for k in self.keys)
                    raise QuotaExhausted(f"todas las claves agotadas ({reasons})")
                cands = live[:1] if self.strategy == "sequential" else live
                now = self._clock()
                key = min(cands, key=lambda k: (self._ready_at(k, est_tokens, now), k.gap, k.n_ok))
                wait = self._ready_at(key, est_tokens, now) - now
                if wait <= 0:
                    key.next_ok = now + key.gap
                    entry = None
                    if key.tpm:
                        entry = [now, est_tokens]
                        key.tok_log.append(entry)
                    return key, entry
            self._sleep(min(max(wait, 0.005), 2.0))

    def record_tokens(self, entry, tokens):
        """Sustituye la estimacion por los tokens reales (entrada + salida + razonamiento) para el control de tpm."""
        if entry is not None and tokens:
            with self._lock:
                entry[1] = int(tokens)


class _ApiBackend(Backend):
    provider = ""
    key_vars = ()
    seed_arg = True

    def _make_client(self, key):
        raise NotImplementedError

    def load(self):
        specs = read_key_specs(*self.key_vars)
        if not specs:
            raise RuntimeError(f"Falta la clave de {self.provider}: define {self.key_vars[0]} en .env (ver .env.example)")
        acfg = self.cfg.get("api", {})
        self.max_retries = int(acfg.get("max_retries", 6))
        strategy = self.opts.get("key_strategy", acfg.get("key_strategy", "parallel"))
        self.pool = KeyPool([self._make_client(k) for k, _ in specs], self.opts.get("rpm"), self.opts.get("tpm"), strategy,
                            limits=[ov for _, ov in specs])
        per_key = int(self.opts.get("concurrency", acfg.get("concurrency_per_key", 4)))
        for k in self.pool.keys:
            if not k.conc:
                k.conc = min(128, max(4, round(60 / k.gap / 15))) if (k.custom and k.gap) else per_key
        conc = [k.conc for k in self.pool.keys]
        self.concurrency = sum(conc) if strategy == "parallel" else max(conc)
        keys = specs
        self.batch_size = self.concurrency
        self.seed = self.cfg["seed"]
        self.info = {"model_id": self.spec["model_id"], "provider": self.provider, "n_keys": len(keys),
                     "key_strategy": strategy, "concurrency": self.concurrency,
                     "rpm_per_key": self.opts.get("rpm"), "tpm_per_key": self.opts.get("tpm")}

    # ---- clasificacion de errores
    @staticmethod
    def _is_daily_quota(exc) -> bool:
        """429 por cuota DIARIA (Groq: 'per day', Gemini: 'PerDay'); los limites por minuto se reintentan."""
        msg = str(exc).lower().replace(" ", "").replace("_", "")
        return any(k in msg for k in ("perday", "(rpd)", "(tpd)", "dailylimit"))

    @staticmethod
    def _code(exc):
        return getattr(exc, "status_code", None) or getattr(exc, "code", None)

    @classmethod
    def _is_bad_key(cls, exc) -> bool:
        msg = str(exc).lower()
        return cls._code(exc) in (401, 403) or "api key not valid" in msg or "invalid api key" in msg or "api_key_invalid" in msg

    @classmethod
    def _retryable(cls, exc) -> bool:
        name = type(exc).__name__.lower()
        return cls._code(exc) in (408, 409, 429, 500, 502, 503, 504) or "ratelimit" in name or "timeout" in name

    def _call(self, fn, est_tokens=0):
        """Ejecuta fn(cliente) con reparto de claves y reintentos. Devuelve (respuesta, segundos de la llamada, key_idx).
        El tiempo es SOLO el de la llamada que tuvo exito (no incluye esperas por limite de ritmo ni reintentos)."""
        delay, attempt = 5.0, 0
        while True:
            key, entry = self.pool.acquire(est_tokens)        # QuotaExhausted si no quedan claves
            t0 = time.perf_counter()
            try:
                resp = fn(key.client)
                key.n_ok += 1
                self.pool.record_tokens(entry, self._used_tokens(resp))
                return resp, time.perf_counter() - t0, key.idx
            except Exception as exc:
                if self._is_daily_quota(exc):
                    self.pool.retire(key, "cuota diaria agotada")
                    continue                            # pasa a la siguiente clave sin gastar reintentos
                if self._is_bad_key(exc):
                    self.pool.retire(key, f"clave rechazada ({self._code(exc)})")
                    continue
                attempt += 1
                if attempt >= self.max_retries or not self._retryable(exc):
                    raise
                self.pool.cooldown(key, delay)          # p. ej. 429 por minuto: esa clave descansa; las demas siguen
                if len(self.pool.alive()) <= 1 or self.pool.strategy == "sequential":
                    time.sleep(min(delay, 2.0))
                delay = min(delay * 2, 120)

    @staticmethod
    def _used_tokens(resp):
        u = getattr(resp, "usage", None)
        if u is not None:
            return getattr(u, "total_tokens", None)
        um = getattr(resp, "usage_metadata", None)
        return getattr(um, "total_token_count", None) if um is not None else None

    def translate(self, text, direction, references=None, seed=None):
        raise NotImplementedError

    def translate_many(self, items, direction):
        def one(it):
            text, refs = it
            try:
                return self.translate(text, direction, references=refs)
            except QuotaExhausted as exc:
                return exc
            except Exception as exc:
                return exc
        if self.concurrency <= 1 or len(items) == 1:
            res = [one(it) for it in items]
        else:
            with ThreadPoolExecutor(self.concurrency) as ex:
                res = list(ex.map(one, items))
        for r in res:
            if isinstance(r, QuotaExhausted):
                raise r
        return res

    def close(self):
        self.info["keys"] = self.pool.summary() if hasattr(self, "pool") else None


class GroqBackend(_ApiBackend):
    provider = "groq"
    key_vars = ("GROQ_API_KEYS", "GROQ_API_KEY")

    def _make_client(self, key):
        from groq import Groq
        return Groq(api_key=key, max_retries=0)       # los reintentos y la rotacion los gestiona el banco

    def translate(self, text, direction, references=None, seed=None):
        system, user = build_messages(text, direction, self.cfg.get("orthographic_norm"), references)
        extra = {}
        effort = self.opts.get("reasoning_effort")      # sin fijar: nivel por defecto del modelo
        if effort:
            extra["reasoning_effort"] = effort
        est = int((len(system) + len(user)) / 3.2 + len(text) / 2.5 + 40)     # entrada + salida estimadas
        empty_retries = int(self.opts.get("empty_retries", 2))
        seed = self.seed if seed is None else seed
        for attempt in range(empty_retries + 1):
            resp, latency, kidx = self._call(lambda c: c.chat.completions.create(
                model=self.spec["model_id"],
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=self.cfg["temperature"],
                max_completion_tokens=self.cfg["max_new_tokens"],
                seed=seed,
                **extra,
            ), est)
            choice = resp.choices[0]
            content = (choice.message.content or "").strip()
            if content:
                break
        if not content:
            # Se registra como error (se reintenta al relanzar) en vez de guardar una salida vacia
            raise RuntimeError(f"Respuesta vacia tras {empty_retries + 1} intentos "
                               f"(finish_reason={choice.finish_reason}, "
                               f"completion_tokens={getattr(resp.usage, 'completion_tokens', None)})")
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "completion_tokens_details", None)
        return GenResult(choice.message.content or "", {
            "reasoning_tokens": getattr(details, "reasoning_tokens", None),
            "latency_s": latency, "key_idx": kidx, "system_fingerprint": getattr(resp, "system_fingerprint", None),
            "finish_reason": choice.finish_reason, "empty_attempts": attempt,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None)})


class GeminiBackend(_ApiBackend):
    provider = "google"
    key_vars = ("GEMINI_API_KEYS", "GOOGLE_API_KEYS", "GOOGLE_API_KEY", "GEMINI_API_KEY")

    def _make_client(self, key):
        from google import genai
        return genai.Client(api_key=key)

    def translate(self, text, direction, references=None, seed=None):
        from google.genai import types

        system, user = build_messages(text, direction, self.cfg.get("orthographic_norm"), references)
        kwargs = dict(
            system_instruction=system,
            temperature=self.cfg["temperature"],
            max_output_tokens=self.cfg["max_new_tokens"],
            seed=self.seed if seed is None else seed,
        )
        level = self.opts.get("thinking_level")
        if level:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)
        config = types.GenerateContentConfig(**kwargs)
        est = int((len(system) + len(user)) / 3.2 + len(text) / 2.5 + 40)
        resp, latency, kidx = self._call(lambda c: c.models.generate_content(
            model=self.spec["model_id"], contents=user, config=config), est)
        if resp.text is None:
            raise RuntimeError(f"Respuesta vacia o bloqueada: {getattr(resp, 'prompt_feedback', None)}")
        um = getattr(resp, "usage_metadata", None)
        return GenResult(resp.text, {"latency_s": latency, "key_idx": kidx,
                                     "prompt_tokens": getattr(um, "prompt_token_count", None),
                                     "completion_tokens": getattr(um, "candidates_token_count", None),
                                     "reasoning_tokens": getattr(um, "thoughts_token_count", None)})
