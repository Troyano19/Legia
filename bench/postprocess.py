"""Limpieza minima de la salida y comprobacion del formato de salida (TFG 3.2.2 y 3.7.1).

Solo se elimina el razonamiento <think>; cualquier otro texto anadido por el modelo se conserva
para que penalice las metricas, como indica el TFG, y se contabiliza en `format_ok`.
"""
import re

_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.S)
_BAD_MARKERS = re.compile(
    r"(traducci[oó]n|translation|nota:|note:|explicaci[oó]n|aqu[ií] (tienes|est[aá])|</?texto>|```)", re.I
)
_QUOTES = "\"“”«»'"


def strip_think(raw: str) -> str:
    text = raw or ""
    if "</think>" in text and "<think>" not in text:
        # Algunas plantillas anaden <think> al prompt: la salida solo trae el cierre.
        text = text.rsplit("</think>", 1)[1]
    text = _THINK_CLOSED.sub("", text)
    if "<think>" in text:
        # Razonamiento truncado sin cierre: no hay traduccion.
        text = text.split("<think>", 1)[0]
    return text.strip()


def clean(raw: str) -> str:
    """Texto que se puntua: salida sin razonamiento ni espacios sobrantes."""
    return strip_think(raw)


def format_ok(raw: str, src: str) -> bool:
    """True si la salida contiene unicamente la traduccion (sin explicaciones, comillas ni etiquetas)."""
    text = clean(raw)
    if not text:
        return False
    if _BAD_MARKERS.search(text) and not _BAD_MARKERS.search(src):
        return False
    if len(text) > 1 and text[0] in _QUOTES and text[-1] in _QUOTES and not (src[:1] in _QUOTES):
        return False
    if text.count("\n") > src.count("\n"):
        return False
    return True
