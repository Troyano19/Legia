from dataclasses import dataclass, field


@dataclass
class GenResult:
    text: str
    meta: dict = field(default_factory=dict)


class QuotaExhausted(RuntimeError):
    """Cuota diaria del proveedor agotada: el ejecutor detiene el modelo sin registrar errores (se reanuda otro dia)."""


class Backend:
    """Interfaz comun. `translate` recibe el texto de origen y la direccion (es2leon | leon2es)."""

    def __init__(self, spec: dict, cfg: dict):
        self.spec = spec
        self.cfg = cfg
        self.opts = spec.get("options", {})
        self.info: dict = {}      # metadatos del modelo cargado (revision, dispositivo, memoria...)

    def load(self) -> None:
        pass

    def set_run(self, seed: int) -> None:
        self.seed = seed

    def translate(self, text: str, direction: str, references: str | None = None) -> GenResult:
        raise NotImplementedError

    seed_arg = False        # True si translate() admite seed=... (permite mezclar ejecuciones en paralelo: APIs)
    batch_size = 1          # elementos que el ejecutor entrega de golpe a translate_many

    def translate_many(self, items, direction):
        """items: [(texto, referencias|None)]. Devuelve, por elemento, GenResult o la excepcion capturada.
        Por defecto es secuencial; los backends con lotes o concurrencia lo sobrescriben."""
        out = []
        for text, refs in items:
            try:
                out.append(self.translate(text, direction, references=refs) if refs is not None else self.translate(text, direction))
            except QuotaExhausted:
                raise
            except Exception as exc:
                out.append(exc)
        return out

    def memory(self) -> dict:
        return {}

    def close(self) -> None:
        pass

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, *exc):
        self.close()
