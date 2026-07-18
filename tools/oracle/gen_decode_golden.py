#!/usr/bin/env python3
"""Generate the Parakeet-TDT end-to-end greedy-decode golden for packages/mlx_audio.

Run:
  uv run --python 3.12 --with mlx==0.31.1 --with 'parakeet-mlx==0.5.2' \
      --with librosa --with scipy --with dacite --with huggingface_hub \
      tools/oracle/gen_decode_golden.py

Oracle stack (pinned, identical to gen_fixture_model.py):
  - parakeet-mlx == 0.5.2  (ParakeetTDT.decode_greedy is THE reference greedy
                            TDT loop the Swift port and this Dart port both follow)
  - mlx          == 0.31.1
  - librosa                (Swift-variant mel filterbank)

What this does
--------------
Loads the COMMITTED tiny fixture model (packages/.../fixtures/tdt_fixture) into a
real `parakeet_mlx.ParakeetTDT` via `from_config` + `load_weights`, kept at
float32 to match `ParakeetTdtModel.fromDirectory`'s default compute dtype. It
then reads the SAME committed audio the encode golden uses
(`goldens/parakeet/fixture_encode.safetensors:in_audio`), computes the
Swift-variant log-mel (== parakeet_audio.dart), and runs the real parakeet-mlx
greedy TDT decode end to end.

The golden (`goldens/parakeet/parakeet_decode_fixture.json`) records, per emitted
token: its id, its START frame (`round(start / time_ratio)`), and its DURATION in
frames (`round(duration / time_ratio)`), plus the decoded text and the
punctuation-split segments. Frames are integers, so the Dart parity check is
exact (no float-ordering fragility across the seconds conversion). The Dart
`generate()` on the same fixture + `in_audio` must reproduce these ids and frames
bit-for-bit.

Semantic note (documented for the port): parakeet-mlx's decode emits an
AlignedToken for EVERY non-blank token, whereas the Swift `decodeTDTSerial` (and
this Dart port) additionally drop `isSpecialToken` pieces from the hypothesis.
The fixture vocabulary is ["▁", "a", "b", "."] — no special pieces — so the two
semantics coincide here and the golden is valid for both.

Determinism: the fixture weights and `in_audio` are committed; parakeet-mlx
greedy decode is deterministic, so this regenerates byte-identically.
"""

import json
import os

import librosa
import mlx.core as mx
import numpy as np

from parakeet_mlx.utils import from_config

HERE = os.path.dirname(__file__)
GOLDENS = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "goldens", "parakeet")
)
FIXTURE_DIR = os.path.normpath(
    os.path.join(
        HERE, "..", "..", "packages", "mlx_audio", "test", "fixtures", "tdt_fixture"
    )
)

# mel front-end constants (Swift variant; must match the fixture config +
# parakeet_audio.dart / gen_fixture_model.py).
SR = 16000
N_FFT = 512
FEATURES = 32
WIN_LENGTH = 400
HOP_LENGTH = 160
PREEMPH = 0.97
LOG_GUARD = 2.0**-24


def swift_window():
    base = np.hanning(WIN_LENGTH)
    left = (N_FFT - WIN_LENGTH) // 2
    right = N_FFT - WIN_LENGTH - left
    return np.concatenate([np.zeros(left), base, np.zeros(right)]).astype(np.float32)


def swift_logmel(sig):
    """Independent numpy port of ParakeetAudio.logMelSpectrogram (== parakeet_audio.dart)."""
    x = sig.astype(np.float64)
    if PREEMPH > 0 and x.shape[0] > 1:
        x = np.concatenate([x[:1], x[1:] - PREEMPH * x[:-1]])

    pad = N_FFT // 2
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad)])
    window = swift_window().astype(np.float64)
    t = (len(xp) - N_FFT + HOP_LENGTH) // HOP_LENGTH
    t = max(t, 1)
    needed = (t - 1) * HOP_LENGTH + N_FFT
    if len(xp) < needed:
        xp = np.concatenate([xp, np.zeros(needed - len(xp))])
    frames = np.stack([xp[i * HOP_LENGTH:i * HOP_LENGTH + N_FFT] for i in range(t)])
    spec = np.fft.rfft(frames * window, axis=1)
    power = spec.real**2 + spec.imag**2

    fb = librosa.filters.mel(
        sr=SR, n_fft=N_FFT, n_mels=FEATURES, fmin=0, fmax=SR / 2, norm="slaney"
    )
    mel = power @ fb.T
    mel = np.log(mel + LOG_GUARD)

    mean = mel.mean(axis=0, keepdims=True)
    denom = max(mel.shape[0] - 1, 1)
    var = ((mel - mean) ** 2).sum(axis=0, keepdims=True) / denom
    std = np.sqrt(var)
    normed = (mel - mean) / (std + 1e-5)
    return normed[np.newaxis, :, :].astype(np.float32)


def main():
    # --- load the committed fixture model as a real parakeet-mlx ParakeetTDT ---
    with open(os.path.join(FIXTURE_DIR, "config.json"), "r") as f:
        config = json.load(f)
    model = from_config(config)
    model.load_weights(os.path.join(FIXTURE_DIR, "model.safetensors"))
    # Keep float32 (from_config builds fp32; the fixture safetensors are fp32) to
    # match ParakeetTdtModel.fromDirectory's default computeDtype.
    model.eval()

    # --- reuse the exact committed audio from the encode golden ---
    enc_golden = mx.load(os.path.join(GOLDENS, "fixture_encode.safetensors"))
    audio = np.array(enc_golden["in_audio"], copy=False).astype(np.float32)

    mel = swift_logmel(audio)  # [1, T, FEATURES], matches parakeet_audio.dart
    time_ratio = model.time_ratio

    # Encoder frame count (for provenance / cross-check with the encode golden).
    features, lengths = model.encoder(mx.array(mel))
    mx.eval(features, lengths)
    num_frames = int(features.shape[1])

    # --- run the real greedy TDT decode end to end ---
    results = model.generate(mx.array(mel))
    result = results[0]

    tokens = result.tokens  # decode order (sentences preserve order; sorted by start)
    token_ids = [int(t.id) for t in tokens]
    start_frames = [int(round(t.start / time_ratio)) for t in tokens]
    duration_frames = [int(round(t.duration / time_ratio)) for t in tokens]

    segments = [
        {
            "text": s.text,
            "start_frame": int(round(s.start / time_ratio)),
            "end_frame": int(round(s.end / time_ratio)),
        }
        for s in result.sentences
    ]

    golden = {
        "op": "ParakeetTdtModel.generate",
        "oracle": "parakeet_mlx.ParakeetTDT.decode_greedy (greedy, B=1)",
        "audio_source": "goldens/parakeet/fixture_encode.safetensors:in_audio",
        "compute_dtype": "float32",
        "time_ratio_seconds": time_ratio,
        "subsampling_factor": model.encoder_config.subsampling_factor,
        "hop_length": model.preprocessor_config.hop_length,
        "sample_rate": model.preprocessor_config.sample_rate,
        "num_encoder_frames": num_frames,
        "text": result.text,
        "token_ids": token_ids,
        "start_frames": start_frames,
        "duration_frames": duration_frames,
        "segments": segments,
    }

    out_path = os.path.join(GOLDENS, "parakeet_decode_fixture.json")
    with open(out_path, "w") as f:
        json.dump(golden, f, indent=2, ensure_ascii=False)
        f.write("\n")

    def _v(pkg):
        try:
            import importlib.metadata as m

            return m.version(pkg)
        except Exception:
            return "unknown"

    print(f"Wrote decode golden to {out_path}")
    print("parakeet-mlx:", _v("parakeet-mlx"), "| mlx:", mx.__version__)
    print("num_encoder_frames:", num_frames, "| emitted tokens:", len(token_ids))
    print("text:", repr(result.text))
    print("token_ids:", token_ids)
    print("start_frames:", start_frames)
    print("duration_frames:", duration_frames)


if __name__ == "__main__":
    main()
