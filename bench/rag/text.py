"""Normalizacion y tokenizacion comunes a la ingesta, el filtro anti-fuga y la recuperacion."""
import re
import unicodedata

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def fold(s: str) -> str:
    """Minusculas, NFC->NFD sin diacriticos (ñ y ḷ se tratan como n y l) para comparar."""
    s = unicodedata.normalize("NFD", (s or "").lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def norm_sentence(s: str) -> str:
    """Forma canonica de una oracion para detectar duplicados exactos."""
    return " ".join(_WORD.findall(fold(s)))


def word_pairs(s: str) -> list[tuple[str, str]]:
    """(token normalizado, token original) para mostrar la forma tal como aparece en la frase."""
    out = []
    for w in _WORD.findall(s or ""):
        t = fold(w)
        if len(t) > 1 or t in ("y", "a", "o", "e", "u"):
            out.append((t, w))
    return out


def tokens(s: str) -> list[str]:
    return [t for t, _ in word_pairs(s)]


def ngrams(toks: list[str], n: int) -> set:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def lex_pairs(s: str) -> list[tuple[str, str]]:
    """Como word_pairs pero CONSERVANDO los acentos (bebe != bebé), para el vocabulario."""
    return [(unicodedata.normalize("NFC", w.lower()), w) for w in _WORD.findall(s or "")]


def lex_norm(s: str) -> str:
    return " ".join(t for t, _ in lex_pairs(s))
