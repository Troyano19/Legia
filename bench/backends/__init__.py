def make_backend(spec: dict, cfg: dict):
    """Importa de forma perezosa para que `list-models` o los tests no requieran torch ni los SDK."""
    name = spec["backend"]
    if name == "hf_causal":
        from bench.backends.hf import HFCausalBackend
        return HFCausalBackend(spec, cfg)
    if name == "hf_seq2seq":
        from bench.backends.hf import HFSeq2SeqBackend
        return HFSeq2SeqBackend(spec, cfg)
    if name == "llamacpp":
        from bench.backends.llamacpp import LlamaCppBackend
        return LlamaCppBackend(spec, cfg)
    if name == "groq":
        from bench.backends.api import GroqBackend
        return GroqBackend(spec, cfg)
    if name == "gemini":
        from bench.backends.api import GeminiBackend
        return GeminiBackend(spec, cfg)
    if name == "mock":
        from bench.backends.mock import MockBackend
        return MockBackend(spec, cfg)
    raise ValueError(f"Backend desconocido: {name}")
