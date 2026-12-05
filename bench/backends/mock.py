"""Backend de prueba (sin modelos): sirve para verificar el pipeline sin descargar nada.

options.mode:    copy (devuelve el origen) | chatty (anade una explicacion) | think (con <think>)
options.replace: {es2leon: [[a, b], ...], leon2es: [...]} sustituciones que simulan un traductor
options.fail_first: n -> las n primeras llamadas fallan (para probar la reanudacion)
options.concurrency: n -> se ejecuta por la cola concurrente del ejecutor (como las APIs y llama-server)
options.seed_arg: true -> admite seed por peticion (como las APIs: mezcla direcciones y ejecuciones en una cola)
options.jitter: {run: [[a, b], ...]} sustituciones extra segun la ejecucion (simula la variacion entre ejecuciones de una API)
"""
import time

from bench.backends.base import Backend, GenResult


class MockBackend(Backend):
    def load(self):
        self.info = {"model_id": "mock", "mode": self.opts.get("mode", "copy")}
        self._calls = 0
        if self.opts.get("concurrency"):
            self.concurrency = self.batch_size = int(self.opts["concurrency"])
        self.seed_arg = bool(self.opts.get("seed_arg"))
        self.seed = self.cfg["seed"]

    def translate(self, text, direction, references=None, seed=None):
        self._calls += 1
        run = (self.seed if seed is None else seed) - self.cfg["seed"]
        if self._calls <= self.opts.get("fail_first", 0):
            raise RuntimeError("fallo simulado")
        t0 = time.perf_counter()
        out = text
        for a, b in self.opts.get("replace", {}).get(direction, []):
            out = out.replace(a, b)
        if references:   # simula que el contexto recuperado mejora la traduccion
            for a, b in self.opts.get("refs_replace", {}).get(direction, []):
                out = out.replace(a, b)
        for a, b in self.opts.get("jitter", {}).get(run, []):
            out = out.replace(a, b)
        mode = self.opts.get("mode", "copy")
        if mode == "chatty":
            out = f"Aquí tienes la traducción:\n{out}"
        elif mode == "think":
            out = f"<think>pensando...</think>\n{out}"
        return GenResult(out, {"latency_s": time.perf_counter() - t0})
