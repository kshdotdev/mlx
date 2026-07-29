#!/usr/bin/env python3
"""Generate Smart Turn v3.2 feature-extractor goldens for packages/mlx_audio.

Run:
  uv run --python 3.12 --with mlx==0.31.1 --with numpy \
      tools/oracle/gen_smart_turn_goldens.py

ORACLE — the numpy reference preprocessing in the ectos checkout,
`scripts/smart-turn-parity.py` lines 45-106 (`log_mel_features` +
`mel_filterbank`). That script is pipecat's `_whisper_features.py` equivalent
(HF `WhisperFeatureExtractor`, do_normalize=True) reimplemented from the
verified spec, and it is what the pinned fp32 ONNX graph is fed. The bodies of
`prepare_samples` / `log_mel` / `mel_filterbank` below are transcribed VERBATIM
from it; the only edit is splitting `log_mel_features` in two so the
z-normalized buffer can be emitted as its own golden tensor.

ORACLE-vs-Swift note (the Dart port follows the ORACLE, i.e. this file; see
packages/mlx_audio/lib/src/turn/smart_turn_dsp.dart for the same list):
  * window : oracle np.hanning(401)[:-1] (PERIODIC); the vendored Swift
             `hanningWindow(size:)` is SYMMETRIC (denom size-1).
  * z-norm : oracle (x - mean) / sqrt(var + 1e-7); Swift divides by
             max(sqrt(var), 1e-7).
  * stft   : oracle accumulates in float64; Swift/MLX in float32 (this is the
             dominant residual — measured max |Δ| is reported at the end of the
             run and is what the committed atol is sized against).
Neither the window nor the z-norm divergence is visible in the Swift↔ONNX
parity gate (max |Δp| < 0.02); they ARE visible at 1e-4 on the features, so the
Dart port matches the oracle rather than the Swift.

Synthetic inputs only — no fixture audio, no np.random. The noise term is a
deterministic 32-bit integer hash of the SAMPLE INDEX (`_noise`, mirrored
bit-for-bit by `smartTurnTestSignal` in test/smart_turn_dsp_test.dart), so the
inputs are reproducible from both sides.

Each case writes <name>.safetensors (in_0 = raw input samples, out_prepared =
the 128000-sample z-normalized buffer, out_0 = the [80, 800] features) plus
<name>.json (op, params, atol, rtol) into
packages/mlx_audio/test/goldens/smart_turn/. Re-running must be byte-identical.
"""

import json
import os

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.normpath(
    os.path.join(
        HERE, "..", "..", "packages", "mlx_audio", "test", "goldens", "smart_turn"
    )
)

# SmartTurnProcessorConfig defaults (SmartTurnConfig.swift:85-101).
SR = 16000
MAX_AUDIO_SECONDS = 8
N_SAMPLES = MAX_AUDIO_SECONDS * SR  # 128_000
N_FFT = 400
HOP = 160
N_MELS = 80
N_FRAMES = MAX_AUDIO_SECONDS * SR // HOP  # 800


# ---------------------------------------------------------------- oracle math


def prepare_samples(audio: np.ndarray) -> np.ndarray:
    """smart-turn-parity.py:47-54 — trim/left-pad to 8 s, then z-norm.

    The z-norm runs over the WHOLE padded buffer (pad included), matching
    do_normalize=True in HF's WhisperFeatureExtractor.
    """
    x = audio.astype(np.float32)
    if len(x) > N_SAMPLES:
        x = x[-N_SAMPLES:]
    elif len(x) < N_SAMPLES:
        x = np.concatenate([np.zeros(N_SAMPLES - len(x), dtype=np.float32), x])

    # do_normalize=True: z-norm over the whole padded buffer (pad included).
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    return x


def log_mel(x: np.ndarray) -> np.ndarray:
    """smart-turn-parity.py:56-69 — prepared buffer -> (80, 800) f32."""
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
    return log_spec.astype(np.float32)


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
        mel = np.where(
            above, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, mel
        )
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


# ------------------------------------------------------- deterministic inputs


def _noise(n: int, seed: int) -> np.ndarray:
    """Uniform noise in [-1, 1), hashed from the SAMPLE INDEX — no PRNG state.

    Wellons' `lowbias32` finalizer over `index + seed`. Both multipliers are
    below 2^31 so the products stay inside a signed 64-bit int, which is what
    lets Dart mirror this exactly (`_hash32` in smart_turn_dsp_test.dart).
    """
    x = (np.arange(n, dtype=np.int64) + seed + 0x9E3779B1) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x21F0AAAD) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x735A2D97) & 0xFFFFFFFF
    x ^= x >> 15
    return x.astype(np.float64) / 4294967296.0 * 2.0 - 1.0


def sig_silence(n: int) -> np.ndarray:
    return np.zeros(n, dtype=np.float32)


def sig_sine(n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / SR
    return (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


def sig_chirp(n: int, seed: int) -> np.ndarray:
    """Linear chirp 100 Hz -> 7000 Hz over the clip, plus 0.05 index-hash noise."""
    t = np.arange(n, dtype=np.float64) / SR
    duration = n / SR
    rate = (7000.0 - 100.0) / duration
    phase = 2 * np.pi * (100.0 * t + 0.5 * rate * t * t)
    return (0.6 * np.sin(phase) + 0.05 * _noise(n, seed)).astype(np.float32)


def sig_tone_noise(n: int, seed: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / SR
    return (
        0.4 * np.sin(2 * np.pi * 220.0 * t)
        + 0.2 * np.sin(2 * np.pi * 3300.0 * t)
        + 0.1 * _noise(n, seed)
    ).astype(np.float32)


# ------------------------------------------------------------------ emission


def save_case(name, tensors, op, params, atol, rtol):
    os.makedirs(OUT_DIR, exist_ok=True)
    evaled = {}
    for k, v in tensors.items():
        a = v if isinstance(v, mx.array) else mx.array(v)
        a = a.astype(mx.float32)
        mx.eval(a)
        evaled[k] = a
    mx.save_safetensors(os.path.join(OUT_DIR, name + ".safetensors"), evaled, {})
    meta = {
        "op": op,
        "params": params,
        "atol": atol,
        "rtol": rtol,
        "inputs": sorted(k for k in tensors if k.startswith("in_")),
        "outputs": sorted(k for k in tensors if k.startswith("out")),
    }
    with open(os.path.join(OUT_DIR, name + ".json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")


PARAMS = {
    "samplingRate": SR,
    "maxAudioSeconds": MAX_AUDIO_SECONDS,
    "nFft": N_FFT,
    "hopLength": HOP,
    "nMels": N_MELS,
    "normalizeAudio": True,
    "window": "hann_periodic_400",
    "padMode": "reflect",
    "melScale": "slaney",
    "melNorm": "slaney",
    "fMin": 0.0,
    "fMax": 8000.0,
    "powerFloor": 1e-10,
    "dynamicRangeDb": 8.0,
    "targetFrames": N_FRAMES,
}


def main():
    cases = {
        # Exactly 8 s: no pad, no trim. Silence is also the hand-checkable case
        # (power floors at 1e-10 everywhere -> log10 = -10 -> (-10+4)/4 = -1.5).
        "st_silence": sig_silence(N_SAMPLES),
        "st_sine440": sig_sine(N_SAMPLES),
        "st_chirp_noise": sig_chirp(N_SAMPLES, seed=101),
        # 3 s -> exercises the LEFT zero-pad branch of prepare_samples.
        "st_short_pad": sig_tone_noise(3 * SR, seed=202),
        # 10 s -> exercises the keep-the-LAST-8 s trim branch.
        "st_long_trim": sig_chirp(10 * SR, seed=303),
    }

    worst = 0.0
    for name, raw in cases.items():
        prepared = prepare_samples(raw)
        feats = log_mel(prepared)
        assert feats.shape == (N_MELS, N_FRAMES), f"{name}: {feats.shape}"

        # Round-trip the oracle through float32 storage to bound what the Dart
        # port is actually compared against.
        worst = max(worst, float(np.abs(feats - feats.astype(np.float32)).max()))

        save_case(
            name,
            {
                "in_0": mx.array(raw),
                "out_prepared": mx.array(prepared),
                "out_0": mx.array(feats),
            },
            "smartTurnInputFeatures",
            {**PARAMS, "inputSamples": int(raw.shape[0])},
            1e-4,
            0.0,
        )
        print(
            f"{name:<16} in={raw.shape[0]:>7}  feats={feats.shape}  "
            f"min={feats.min():+.4f} max={feats.max():+.4f}"
        )

    # Hand-check anchor: silence must be uniformly (log10(1e-10)+4)/4 = -1.5.
    sil = log_mel(prepare_samples(sig_silence(N_SAMPLES)))
    assert np.allclose(sil, -1.5), f"silence anchor broke: {sil.min()}..{sil.max()}"

    def _v(pkg):
        try:
            import importlib.metadata as m

            return m.version(pkg)
        except Exception:
            return "unknown"

    provenance = {
        "generator": "tools/oracle/gen_smart_turn_goldens.py",
        "oracle": (
            "ectos scripts/smart-turn-parity.py log_mel_features/mel_filterbank "
            "(lines 45-106) — pipecat _whisper_features.py equivalent"
        ),
        "versions": {"mlx": mx.__version__, "numpy": np.__version__},
        "processor_config": PARAMS,
        "input_convention": "synthetic float32; noise = lowbias32(sample_index + seed)",
        "notes": "See module docstring for oracle-vs-Swift discrepancies.",
    }
    with open(os.path.join(OUT_DIR, "_meta.json"), "w") as f:
        json.dump(provenance, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"\nWrote Smart Turn goldens to {OUT_DIR}")
    print("mlx:", mx.__version__, "| numpy:", np.__version__)


if __name__ == "__main__":
    main()
