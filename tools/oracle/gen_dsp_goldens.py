#!/usr/bin/env python3
"""Generate L2 DSP / log-mel goldens for packages/mlx_audio from the oracle.

Run:
  uv run --python 3.12 --with mlx==0.31.1 --with 'parakeet-mlx==0.5.2' \
      tools/oracle/gen_dsp_goldens.py

Oracle stack (pinned — defaults drift between versions, so every PreprocessArgs
field is set explicitly below):
  - parakeet-mlx == 0.5.2   (parakeet_mlx.audio.get_logmel is the log-mel oracle)
  - mlx          == 0.31.1  (matches the vendored MLX core wrapped by packages/mlx)
  - librosa                 (parakeet's filterbank IS librosa.filters.mel(norm=slaney))

IMPORTANT — parakeet-mlx 0.5.2 get_logmel vs ParakeetAudio.swift disagree; the
goldens follow the ORACLE (get_logmel). Differences (see task report):
  * window     : oracle hanning(400)=np.hanning(401)[:-1] (PERIODIC); Swift symmetric.
  * pad_mode   : oracle stft default "reflect"; Swift uses .constant.
  * win pad    : oracle right-pads the window to n_fft; Swift centers it.
  * magnitude  : oracle (|Re|+|Im|)**mag_power; Swift Re**2+Im**2.
  * log guard  : oracle hardcodes log(x + 1e-5); Swift uses config.logZeroGuardValue.
  * norm ddof  : oracle mx.std (ddof=0); Swift divides by max(T-1, 1) (ddof=1).

Each case writes <name>.safetensors (keys in_0.., out_0/out named) + <name>.json
(op, params, atol, rtol) into packages/mlx_audio/test/goldens/dsp/, matching the
packages/mlx golden convention. Re-running must be byte-identical.
"""

import json
import os
import subprocess

import librosa
import mlx.core as mx
import numpy as np
import parakeet_mlx.audio as A
import scipy.io.wavfile as wavfile

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "goldens", "dsp")
)
FIXTURES = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "fixtures")
)

# parakeet-tdt-0.6b-v2 preprocessing (all fields explicit).
SR = 16000
N_FFT = 512
N_MELS = 128
WIN_LENGTH = 400  # int(0.025 * 16000)
HOP_LENGTH = 160  # int(0.010 * 16000)
PREEMPH = 0.97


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


def synthetic_signal():
    """2 s @ 16 kHz: 440 Hz + 3.1 kHz sines + 0.01 * seeded noise (float32)."""
    n = 2 * SR
    t = np.arange(n) / SR
    rng = np.random.RandomState(1234)
    sig = (
        0.5 * np.sin(2 * np.pi * 440.0 * t)
        + 0.3 * np.sin(2 * np.pi * 3100.0 * t)
        + 0.01 * rng.randn(n)
    )
    return sig.astype(np.float32)


def preprocess_args():
    return A.PreprocessArgs(
        sample_rate=SR,
        normalize="per_feature",
        window_size=0.025,
        window_stride=0.01,
        window="hann",
        features=N_MELS,
        n_fft=N_FFT,
        dither=0.0,
        pad_to=0,
        pad_value=0.0,
        preemph=PREEMPH,
        mag_power=2.0,
    )


def centered_window(base_sym_400):
    """Symmetric hann(400) centered into a length-512 window (DSP.swift/Parakeet
    makeWindow framing) — used by the standalone STFT-magnitude golden."""
    left = (N_FFT - WIN_LENGTH) // 2
    right = N_FFT - WIN_LENGTH - left
    return np.concatenate([np.zeros(left), base_sym_400, np.zeros(right)])


def swift_stft_mag(sig, window512):
    """DSP.swift STFT semantics: constant zero-pad n_fft/2, centered 512 window,
    true magnitude sqrt(Re^2+Im^2). Computed with mlx (same rfft the Dart port
    uses)."""
    pad = N_FFT // 2
    x = mx.array(sig.astype(np.float32))
    x = mx.concatenate([mx.zeros((pad,)), x, mx.zeros((pad,))])
    num_frames = 1 + (x.size - N_FFT) // HOP_LENGTH
    frames = mx.as_strided(x, (num_frames, N_FFT), (HOP_LENGTH, 1), 0)
    windowed = frames * mx.array(window512.astype(np.float32))
    spec = mx.fft.rfft(windowed, axis=1)
    return mx.abs(spec)  # magnitude, [num_frames, 257]


def main():
    # ------------------------------------------------------------------ windows
    # DSP primitives match DSP.swift/ParakeetAudio.swift conventions; the golden
    # values are the matching numpy windows. Both symmetric (denom size-1) and
    # periodic (np.*(size+1)[:-1]) are covered to catch convention bugs early.
    windows = {
        "win_hann_sym": np.hanning(WIN_LENGTH),
        "win_hann_per": np.hanning(WIN_LENGTH + 1)[:-1],
        "win_hamming_sym": np.hamming(WIN_LENGTH),
        "win_hamming_per": np.hamming(WIN_LENGTH + 1)[:-1],
        "win_blackman_sym": np.blackman(WIN_LENGTH),
        "win_bartlett_sym": np.bartlett(WIN_LENGTH),
    }
    for name, w in windows.items():
        save_case(
            name,
            {"out_0": w},
            "window",
            {"size": WIN_LENGTH, "kind": name},
            1e-6,
            1e-6,
        )

    # -------------------------------------------------------------- filterbank
    # parakeet's filterbank IS librosa.filters.mel(norm=slaney); the Swift
    # melFilters(slaney, slaney) reproduces it to ~3e-9. Golden = librosa [128,257].
    fb = librosa.filters.mel(
        sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0, fmax=SR / 2, norm="slaney"
    )
    save_case(
        "melfilters_slaney",
        {"out_0": fb},  # [n_mels, n_freqs] = [128, 257]
        "melFilters",
        {
            "sampleRate": SR,
            "nFft": N_FFT,
            "nMels": N_MELS,
            "fMin": 0.0,
            "fMax": SR / 2.0,
            "norm": "slaney",
            "melScale": "slaney",
        },
        1e-6,
        1e-6,
    )

    # -------------------------------------------------------------------- stft
    sig = synthetic_signal()
    win512 = centered_window(np.hanning(WIN_LENGTH))  # symmetric hann centered
    mag = swift_stft_mag(sig, win512)
    save_case(
        "stft_mag_synth",
        {"in_0": mx.array(sig), "out_0": mag},
        "stftMagnitude",
        {
            "nFft": N_FFT,
            "hopLength": HOP_LENGTH,
            "winLength": N_FFT,
            "window": "hann_sym_400_centered_512",
            "padMode": "constant",
            "center": True,
        },
        1e-4,
        1e-4,
    )

    # ---------------------------------------------------------------- log-mel
    args = preprocess_args()
    logmel_params = {
        "sampleRate": SR,
        "normalize": "per_feature",
        "windowSize": 0.025,
        "windowStride": 0.01,
        "window": "hann",
        "features": N_MELS,
        "nFft": N_FFT,
        "winLength": WIN_LENGTH,
        "hopLength": HOP_LENGTH,
        "dither": 0.0,
        "padTo": 0,
        "padValue": 0.0,
        "preemph": PREEMPH,
        "magPower": 2.0,
        "logGuard": 1e-5,
        "padMode": "reflect",
    }

    # (a) primary L2 parity target: false-turn.wav first 2.0 s (32000 samples).
    # Loaded via scipy.io.wavfile (int16) / 32768.0 (soundfile/NeMo convention).
    # The SAME 32000 samples are stored as in_0 so the Dart wav-decode is tested
    # against them independently of the mel.
    fs, data = wavfile.read(os.path.join(FIXTURES, "false-turn.wav"))
    assert fs == SR, f"false-turn.wav sample rate {fs} != {SR}"
    assert data.dtype == np.int16
    ft = (data[:32000].astype(np.float32)) / 32768.0
    ft_mel = A.get_logmel(mx.array(ft), args)
    # rtol=0 (actual residual ~2e-4): tighten to a pure absolute bound.
    save_case(
        "logmel_falseturn2s",
        {"in_0": mx.array(ft), "out_0": ft_mel},
        "logMelSpectrogram",
        logmel_params,
        1e-3,
        0.0,
    )

    # (a2) NON-hop-aligned length (32088 samples). Exercises the STFT last-frame
    # boundary: padded=32600, oracle frame count t=(32600-400+160)//160=202, and
    # the last frame's 512-sample read runs 72 samples past the padded buffer.
    # parakeet-mlx's mx.as_strided over-reads DETERMINISTICALLY AS ZEROS here
    # (verified: safe zero-padding reproduces get_logmel incl. the last frame to
    # ~7e-5), so the Dart port zero-pads to fit and matches on count AND values.
    ftu = (data[:32088].astype(np.float32)) / 32768.0
    ftu_mel = A.get_logmel(mx.array(ftu), args)
    assert ftu_mel.shape[1] == 202, f"expected 202 frames, got {ftu_mel.shape[1]}"
    save_case(
        "logmel_falseturn_unaligned",
        {"in_0": mx.array(ftu), "out_0": ftu_mel},
        "logMelSpectrogram",
        logmel_params,
        1e-3,
        0.0,
    )

    # (b) seeded synthetic signal.
    syn_mel = A.get_logmel(mx.array(sig), args)
    save_case(
        "logmel_synth",
        {"in_0": mx.array(sig), "out_0": syn_mel},
        "logMelSpectrogram",
        logmel_params,
        1e-3,
        0.0,
    )

    # ---------------------------------------------------------------- provenance
    def _v(pkg):
        try:
            import importlib.metadata as m

            return m.version(pkg)
        except Exception:
            return "unknown"

    provenance = {
        "generator": "tools/oracle/gen_dsp_goldens.py",
        "oracle": "parakeet_mlx.audio.get_logmel",
        "versions": {
            "parakeet-mlx": _v("parakeet-mlx"),
            "mlx": mx.__version__,
            "librosa": _v("librosa"),
            "numpy": np.__version__,
            "scipy": _v("scipy"),
        },
        "preprocess_args": logmel_params,
        "wav_float_convention": "int16 / 32768.0",
        "notes": "See module docstring for oracle-vs-Swift discrepancies.",
    }
    with open(os.path.join(OUT_DIR, "_meta.json"), "w") as f:
        json.dump(provenance, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"Wrote DSP goldens to {OUT_DIR}")
    print("parakeet-mlx:", _v("parakeet-mlx"), "| mlx:", mx.__version__)


if __name__ == "__main__":
    main()
