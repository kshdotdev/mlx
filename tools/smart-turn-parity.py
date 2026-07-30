#!/usr/bin/env python3
"""Smart Turn v3.2 parity reference.

Validates the Dart port (packages/mlx_audio/lib/src/turn/) against pipecat's
official fp32 ONNX export. Copied verbatim from ectos
`scripts/smart-turn-parity.py` — the oracle the Swift port is gated against —
with ONE edit: the probs file it reads is `dart_probs.json`, the name the Dart
harness writes (the Swift writes `swift_probs.json`; the schema is identical, so
`--probs swift_probs.json` re-runs the original comparison unchanged).

Usage:
    dart run mlx_audio:turn_replay parity <wav> --out /tmp/smart-turn-parity
    python3 tools/smart-turn-parity.py /tmp/smart-turn-parity
    python3 tools/smart-turn-parity.py /tmp/smart-turn-parity --probs swift_probs.json

Requires `numpy` and `onnxruntime` (not part of the Dart toolchain — install
into a scratch venv; the reference ONNX is downloaded once into /tmp).

The harness writes raw little-endian float32 16 kHz mono windows (win_NN.f32)
plus the probs JSON. This script runs the SAME raw samples through the reference
preprocessing (pipecat's numpy port of WhisperFeatureExtractor, reimplemented
here from the verified spec) and the pinned fp32 ONNX graph, then reports
per-window |Δp|.

Pass criterion (ectos docs/question-detection.md §10): max |Δp| < 0.02.
"""

import json
import pathlib
import sys
import urllib.request

import numpy as np
import onnxruntime as ort

# Pinned reference: pipecat-ai/smart-turn-v3 @ f766f81 (fetched 2026-06-10).
# The fp32 "gpu" graph is the conversion source of the MLX weights
# (mlx-community/smart-turn-v3 config.json: source_onnx = smart-turn-v3.2-gpu.onnx).
ONNX_REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
ONNX_FILE = "smart-turn-v3.2-gpu.onnx"
ONNX_URL = (
    f"https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/{ONNX_REVISION}/{ONNX_FILE}"
)
CACHE = pathlib.Path("/tmp/smart-turn-parity-ref")

N_SAMPLES = 128_000  # 8 s @ 16 kHz
N_FFT = 400
HOP = 160
N_MELS = 80


def log_mel_features(audio: np.ndarray) -> np.ndarray:
    """pipecat _whisper_features.py equivalent: raw window -> (1, 80, 800) f32."""
    x = audio.astype(np.float32)
    if len(x) > N_SAMPLES:
        x = x[-N_SAMPLES:]
    elif len(x) < N_SAMPLES:
        x = np.concatenate([np.zeros(N_SAMPLES - len(x), dtype=np.float32), x])

    # do_normalize=True: z-norm over the whole padded buffer (pad included).
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)

    # STFT: center=True reflect pad, periodic Hann(400), hop 160, rFFT power.
    x64 = x.astype(np.float64)
    padded = np.pad(x64, N_FFT // 2, mode="reflect")
    window = np.hanning(N_FFT + 1)[:-1]  # periodic
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    stft = np.fft.rfft(frames * window, axis=1)
    power = np.abs(stft) ** 2  # (801, 201)

    mel_fb = mel_filterbank()  # (201, 80)
    mel = np.maximum(power @ mel_fb, 1e-10).T  # (80, 801)
    log_spec = np.log10(mel)[:, :-1]  # drop trailing frame -> (80, 800)
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)[np.newaxis]


def mel_filterbank() -> np.ndarray:
    """80 Slaney-scale, Slaney-normalized triangular filters over 201 rFFT bins."""
    n_freqs = N_FFT // 2 + 1
    all_freqs = np.arange(n_freqs, dtype=np.float64) * 16_000 / N_FFT

    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        mel = f / f_sp
        above = f >= min_log_hz
        mel = np.where(above, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, mel)
        return mel

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        f = m * f_sp
        above = m >= min_log_mel
        return np.where(above, min_log_hz * np.exp(logstep * (m - min_log_mel)), f)

    mel_pts = np.linspace(hz_to_mel(0.0), hz_to_mel(8000.0), N_MELS + 2)
    f_pts = mel_to_hz(mel_pts)

    fb = np.zeros((n_freqs, N_MELS))
    for j in range(N_MELS):
        low, center, high = f_pts[j], f_pts[j + 1], f_pts[j + 2]
        rising = (all_freqs >= low) & (all_freqs < center)
        falling = (all_freqs >= center) & (all_freqs <= high)
        fb[rising, j] = (all_freqs[rising] - low) / (center - low)
        fb[falling, j] = (high - all_freqs[falling]) / (high - center)
        fb[:, j] *= 2.0 / (high - low)  # slaney area norm
    return fb


def reference_model() -> ort.InferenceSession:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / ONNX_FILE
    if not path.exists():
        print(f"downloading reference ONNX ({ONNX_URL})…")
        urllib.request.urlretrieve(ONNX_URL, path)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


DEFAULT_PROBS = "dart_probs.json"


def main() -> int:
    args = sys.argv[1:]
    probs_name = DEFAULT_PROBS
    if "--probs" in args:
        index = args.index("--probs")
        if index + 1 >= len(args):
            print(__doc__)
            return 2
        probs_name = args[index + 1]
        args = args[:index] + args[index + 2 :]
    if len(args) != 1:
        print(__doc__)
        return 2
    out_dir = pathlib.Path(args[0])
    port = json.loads((out_dir / probs_name).read_text())
    label = pathlib.Path(probs_name).stem.replace("_probs", "")

    session = reference_model()
    input_name = session.get_inputs()[0].name

    max_delta = 0.0
    rows = []
    for entry in port["windows"]:
        raw = np.fromfile(out_dir / entry["file"], dtype="<f4")
        features = log_mel_features(raw)
        ref_prob = float(session.run(None, {input_name: features})[0][0, 0])
        delta = abs(ref_prob - entry["probability"])
        max_delta = max(max_delta, delta)
        rows.append((entry["file"], entry["probability"], ref_prob, delta))

    print(f"{'window':<12} {label:>8} {'onnx-ref':>9} {'|Δp|':>8}")
    for name, port_p, ref_p, delta in rows:
        flag = "  <-- DIVERGES" if delta >= 0.02 else ""
        print(f"{name:<12} {port_p:>8.4f} {ref_p:>9.4f} {delta:>8.4f}{flag}")

    print(f"\nmax |Δp| = {max_delta:.4f}  ({'PASS' if max_delta < 0.02 else 'FAIL'}, threshold 0.02)")
    return 0 if max_delta < 0.02 else 1


if __name__ == "__main__":
    sys.exit(main())
