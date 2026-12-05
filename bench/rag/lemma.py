"""Lematizacion OPCIONAL (simplemma) para encontrar en el vocabulario formas conjugadas o en plural.

es   : bebe -> beber, nacian -> nacer          (castellano)
leon : llobos -> llobu, falaba -> falar -> falare   (se usa el modelo asturiano de simplemma y se adapta el infinitivo
       leones -are/-ere/-ire). Es una aproximacion: solo se consulta cuando la forma exacta no esta en el vocabulario.
Si simplemma no esta instalado, devuelve siempre ().
"""
import re
from functools import lru_cache

try:
    import simplemma
except Exception:          # noqa: BLE001 - dependencia opcional
    simplemma = None

_INF = re.compile(r"^(.{2,})(ar|er|ir)$")


def available() -> bool:
    return simplemma is not None


@lru_cache(maxsize=100000)
def candidates(word: str, lang: str) -> tuple:
    """Posibles lemas de `word` ('es' o 'leon'), sin incluir la propia forma."""
    if simplemma is None or not word:
        return ()
    try:
        lem = simplemma.lemmatize(word, lang="es" if lang == "es" else "ast")
    except Exception:      # noqa: BLE001
        return ()
    lem = (lem or "").lower()
    out = []
    if lem and lem != word:
        if lang != "es" and _INF.match(lem):
            out.append(lem + "e")          # falar -> falare
        out.append(lem)
    return tuple(dict.fromkeys(out))
