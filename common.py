"""Shared helpers: SSL certs for Py3.14, audio loading, text normalization."""
import os, io, re, certifi

for _k in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
    os.environ.setdefault(_k, certifi.where())
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import soundfile as sf

DATA_PARQUET = os.path.join(os.path.dirname(__file__),
                            "data/parquet-data/kk_kz/test-00000-of-00001.parquet")

# ---- text normalization -------------------------------------------------
# Cyrillic homoglyphs that ASR / fonts commonly confuse with Latin lookalikes,
# plus Kazakh-specific confusions (Kazakh і U+0456 vs Russian и, etc.).
_PUNCT = re.compile(r"[^\w\sЀ-ӿҠ-ӿ-]", re.UNICODE)
_WS = re.compile(r"\s+")

# Latin -> Cyrillic homoglyph map (chars that look identical)
_HOMOGLYPH = {
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "x": "х",
    "k": "к", "m": "м", "t": "т", "h": "н", "b": "в",
    "A": "А", "E": "Е", "O": "О", "P": "Р", "C": "С", "Y": "У", "X": "Х",
    "K": "К", "M": "М", "T": "Т", "H": "Н", "B": "В",
}


def norm_basic(s: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace. Hyphen kept as space."""
    s = s.lower().replace("-", " ").replace("—", " ").replace("–", " ")
    s = _PUNCT.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    return s


def norm_homoglyph(s: str) -> str:
    """norm_basic + fold Latin homoglyphs into Cyrillic (measures how many
    'errors' are really just script/lookalike mismatches, not real ASR errors)."""
    s = "".join(_HOMOGLYPH.get(ch, ch) for ch in s)
    return norm_basic(s)


# ---- data ---------------------------------------------------------------
def load_utterances(limit_minutes=12.0, max_rows=None):
    """Yield deterministic subset of FLEURS kk test totaling >= limit_minutes.
    Returns list of dicts: id, ref_raw, ref_norm, wav(np.float32 16k mono), dur_s."""
    import pyarrow.parquet as pq
    t = pq.read_table(DATA_PARQUET,
                      columns=["id", "audio", "transcription", "raw_transcription",
                               "num_samples", "gender"])
    rows = t.to_pylist()
    rows.sort(key=lambda r: r["id"])  # deterministic order
    out, total = [], 0.0
    for r in rows:
        wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)
        dur = len(wav) / sr
        out.append({
            "id": r["id"],
            "ref_norm": r["transcription"],           # FLEURS normalized ref
            "ref_raw": r["raw_transcription"],         # with case + punctuation
            "wav": wav, "sr": sr, "dur_s": dur,
            "gender": r.get("gender"),
        })
        total += dur
        if max_rows and len(out) >= max_rows:
            break
        if total >= limit_minutes * 60:
            break
    return out, total
