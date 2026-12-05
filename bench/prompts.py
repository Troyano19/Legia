"""Plantilla de prompt UNICA del banco (TFG, secciones 3.4 y 3.5).

La plantilla es la misma con y sin RAG y para todos los modelos: las instrucciones (mensaje de sistema) no cambian
entre configuraciones. La unica diferencia es que, con RAG, el mensaje de usuario incluye el bloque
<referencia>...</referencia> con el vocabulario recuperado (si para esa oracion no se recupera nada, no hay bloque).
Entre direcciones solo cambian el idioma de destino y el paso de formas propias del leones (y la norma, si se define).
"""

LANG_NAME = {"es": "castellano", "leon": "leonés"}
SRC_TGT = {"es2leon": ("es", "leon"), "leon2es": ("leon", "es")}


def _langs(direction: str):
    src, tgt = SRC_TGT[direction]
    return LANG_NAME[src], LANG_NAME[tgt], tgt


def build_instructions(direction: str, orthographic_norm: str | None = None) -> str:
    """Instrucciones (mensaje de sistema). No dependen de si hay RAG."""
    _, tgt_name, tgt = _langs(direction)
    steps = [
        "Lee el texto delimitado entre las etiquetas <texto> y </texto>.",
        "Si antes del texto aparece información delimitada entre las etiquetas <referencia> y </referencia>, "
        "léela y empléala cuando sea aplicable.",
        f"Traduce el texto al {tgt_name} conservando su registro, su significado y su puntuación, "
        "evitando el uso de sinónimos o símiles siempre que sea posible.",
    ]
    if tgt == "leon":
        steps.append("Utiliza formas propias del leonés.")
        if orthographic_norm:
            steps.append(f"Sigue esta norma ortográfica: {orthographic_norm}")
    steps.append("Devuelve únicamente la traducción del texto. No añadas explicaciones ni notas.")
    body = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    return f"Actúa como un traductor experto en castellano y en leonés.\nSigue los siguientes pasos:\n{body}"


def build_user_block(text: str, direction: str, references: str | None = None) -> str:
    _, tgt_name, _ = _langs(direction)
    parts = []
    if references:
        parts.append(f"<referencia>\n{references}\n</referencia>")
    parts.append(f"<texto>\n{text}\n</texto>")
    parts.append(f"Traducción al {tgt_name}:")
    return "\n".join(parts)


def build_messages(text, direction, orthographic_norm=None, references=None):
    """Para modelos con plantilla de chat: (mensaje de sistema, mensaje de usuario)."""
    return build_instructions(direction, orthographic_norm), build_user_block(text, direction, references)


def build_plain(text, direction, orthographic_norm=None, references=None) -> str:
    """Para modelos sin plantilla de chat: todo en un unico bloque."""
    system, user = build_messages(text, direction, orthographic_norm, references)
    return f"{system}\n\n{user}"
