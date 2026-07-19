#!/usr/bin/env python3
"""Transcript oracle for the Whisper 4-bit e2e (OUR EXTENSION).

Runs python `mlx-whisper` on mlx-community/whisper-tiny-mlx-4bit — the SAME
quantized safetensors the Dart port loads — and transcribes false-turn.wav.

Apples-to-apples oracle: this port's WhisperModel (faithful to the Swift
mlx-audio decoder) is a SINGLE 30 s window, text-only greedy decoder with the
timestamp region suppressed every step. The matching mlx-whisper primitive is
the low-level `decoding.decode` over ONE padded 30 s mel window with
`without_timestamps=True` and `temperature=0` — NOT the high-level
`transcribe()`, which re-windows per segment and runs the timestamp rules
(that shifts one token — "use" vs "used" — a windowing artifact, not a numeric
one; see doc/PORT_NOTES.md). Over identical quantized weights and the same mlx
core (0.31.1), the greedy token stream is bit-identical, so the committed
`text` is an EXACT-match target for the Dart e2e.

Run:
  uv run --python 3.12 --with mlx==0.31.1 --with mlx-whisper==0.4.3 \
      --with scipy \
      tools/oracle/gen_whisper_4bit_oracle.py

Output: packages/mlx_audio/test/goldens/e2e/whisper/
whisper_tiny_4bit_falseturn.json (text + provenance, incl. the transcribe()
reference for documentation).
"""

import json
import os

import mlx.core as mx
import mlx_whisper
import numpy as np
import scipy.io.wavfile as wavfile
from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from mlx_whisper.decoding import DecodingOptions, decode
from mlx_whisper.load_models import load_model

HERE = os.path.dirname(__file__)
FIXTURES = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "fixtures")
)
OUT_DIR = os.path.normpath(
    os.path.join(
        HERE, "..", "..", "packages", "mlx_audio", "test", "goldens", "e2e", "whisper"
    )
)

REPO = "mlx-community/whisper-tiny-mlx-4bit"
WAV = os.path.join(FIXTURES, "false-turn.wav")
LANGUAGE = "en"


def _version(pkg):
    try:
        import importlib.metadata as m

        return m.version(pkg)
    except Exception:
        return "unknown"


def main():
    sr, data = wavfile.read(WAV)
    assert sr == 16000, f"expected 16 kHz, got {sr}"
    assert data.dtype == np.int16, f"expected int16, got {data.dtype}"
    audio = (data.astype(np.float32)) / 32768.0  # int16 / 32768 (port convention)

    model = load_model(REPO)

    # Single 30 s window, text-only greedy — the port's exact decode shape.
    mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES)
    mel = pad_or_trim(mel, N_FRAMES, axis=-2)
    options = DecodingOptions(
        language=LANGUAGE,
        task="transcribe",
        temperature=0.0,
        without_timestamps=True,
        fp16=False,
    )
    single_window = decode(model, mel, options).text

    # High-level transcribe() reference (documentation only): re-windows per
    # segment + timestamp rules, so it can differ by a token from the port.
    transcribe_ref = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=REPO,
        language=LANGUAGE,
        temperature=0.0,
        condition_on_previous_text=False,
    )["text"]

    out = {
        "text": single_window,
        "language": LANGUAGE,
        "_provenance": {
            "generator": "tools/oracle/gen_whisper_4bit_oracle.py",
            "repo": REPO,
            "wav": "false-turn.wav",
            "language": LANGUAGE,
            "temperature": 0.0,
            "decode": "single-30s-window greedy, without_timestamps=True "
            "(apples-to-apples with the Swift-faithful port decoder)",
            "transcribe_reference": transcribe_ref,
            "transcribe_note": "high-level transcribe() re-windows per segment "
            "+ runs timestamp rules; may differ by one windowing-artifact token "
            "from the single-window decode the port matches",
            "wav_float_convention": "int16 / 32768.0",
            "versions": {
                "mlx": mx.__version__,
                "mlx-whisper": _version("mlx-whisper"),
                "numpy": np.__version__,
                "scipy": _version("scipy"),
            },
        },
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "whisper_tiny_4bit_falseturn.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print("wrote", path)
    print("single-window oracle:", single_window)
    print("transcribe() ref    :", transcribe_ref)


if __name__ == "__main__":
    main()
