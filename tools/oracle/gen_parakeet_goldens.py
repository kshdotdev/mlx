#!/usr/bin/env python3
"""Generate Parakeet encoder-side module goldens for packages/mlx_audio.

Run:
  uv run --python 3.12 --with mlx==0.31.1 --with 'parakeet-mlx==0.5.2' \
      --with librosa --with scipy \
      tools/oracle/gen_parakeet_goldens.py

Oracle stack (pinned):
  - parakeet-mlx == 0.5.2  (parakeet_mlx.conformer / .attention are the reference
                            modules the Swift port and this Dart port both follow)
  - mlx          == 0.31.1 (matches the vendored MLX core wrapped by packages/mlx)
  - librosa / scipy        (Swift-variant mel golden: filterbank + wav decode)

Two kinds of goldens are written to packages/mlx_audio/test/goldens/parakeet/:

1. MODULE goldens (rel_shift, rel-pos attention, conformer block, small encoder).
   Each seeds random weights into a parakeet-mlx module, runs a forward pass, and
   saves the PARAMETERS + inputs + outputs. The Dart port registers parameters
   under the SWIFT checkpoint names; parakeet-mlx's DwStridingSubsampling stores
   its conv stack as a flat list `conv.{0,2,3,5,6,...}` whereas the Swift/Dart
   port names them `conv0` / `depthwise_layers.N` / `pointwise_layers.N`. The
   generator RENAMES those export keys (see `remap_key`) so the Dart test does a
   strict `Module.update(...)`. Every other key already matches 1:1.

   Weight-name mapping (parakeet-mlx export -> Dart registered), subsampling only:
     pre_encode.conv.0.*            -> pre_encode.conv0.*
     pre_encode.conv.{2+3i}.*       -> pre_encode.depthwise_layers.{i}.*
     pre_encode.conv.{3+3i}.*       -> pre_encode.pointwise_layers.{i}.*
     (conv.{1,4,7,...} are ReLU -> no parameters)
   All attention / feed-forward / norm / conv-block keys are identical in both.

2. SWIFT-VARIANT mel golden: an INDEPENDENT numpy implementation of
   ParakeetAudio.swift's log-mel (symmetric hann centered in n_fft, constant pad,
   Re^2+Im^2 power, slaney mel, log(x + 2^-24), per-feature ddof=1). This is
   N-version validation of parakeet_audio.dart (its primitives are already golden
   tested against the oracle; this checks the SWIFT composition).

Determinism: one `mx.random.seed(0)` + fixed case order makes every run
byte-identical, so the committed goldens double as a regression check.
"""

import json
import math
import os
import re

import librosa
import mlx.core as mx
import numpy as np
import scipy.io.wavfile as wavfile
from mlx.utils import tree_flatten, tree_unflatten

import parakeet_mlx.attention as PKATT
from parakeet_mlx.conformer import (
    ConformerArgs,
    ConformerBlock,
    Conformer,
)

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "goldens", "parakeet")
)
FIXTURES = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "fixtures")
)

# parakeet-tdt-0.6b-v2 preprocessing constants (Swift-variant mel golden).
SR = 16000
N_FFT = 512
N_MELS = 128
WIN_LENGTH = 400
HOP_LENGTH = 160
PREEMPH = 0.97
LOG_GUARD = 2.0**-24


def save_case(name, tensors, op, params, atol, rtol):
    os.makedirs(OUT_DIR, exist_ok=True)
    evaled = {}
    for k, v in tensors.items():
        a = v if isinstance(v, mx.array) else mx.array(v)
        if a.dtype not in (mx.int32, mx.int64):
            a = a.astype(mx.float32)
        else:
            a = a.astype(mx.int32)
        mx.eval(a)
        evaled[k] = a
    mx.save_safetensors(os.path.join(OUT_DIR, name + ".safetensors"), evaled, {})
    meta = {
        "op": op,
        "params": params,
        "atol": atol,
        "rtol": rtol,
        "inputs": sorted(k for k in tensors if k.startswith("in_")),
        "outputs": sorted(k for k in tensors if k.startswith("out_")),
        "weights": sorted(
            k for k in tensors
            if not k.startswith("in_") and not k.startswith("out_")
        ),
    }
    with open(os.path.join(OUT_DIR, name + ".json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")


def remap_key(key: str) -> str:
    """parakeet-mlx export name -> Swift/Dart registered name (subsampling only)."""
    m = re.match(r"^(.*?)conv\.(\d+)\.(.+)$", key)
    if not m or "pre_encode" not in m.group(1):
        return key
    prefix, idx, rest = m.group(1), int(m.group(2)), m.group(3)
    if idx == 0:
        return f"{prefix}conv0.{rest}"
    g = idx - 2
    i, kind = g // 3, g % 3
    if kind == 0:
        return f"{prefix}depthwise_layers.{i}.{rest}"
    if kind == 1:
        return f"{prefix}pointwise_layers.{i}.{rest}"
    raise ValueError(f"conv index {idx} maps to a ReLU (no parameters)")


def randomize(module):
    """Seed sane random parameters into `module`; return the parakeet-mlx-named
    flat dict actually loaded (so the caller can rename + export it)."""
    new = {}
    for k, v in tree_flatten(module.parameters()):
        if k.endswith("running_var"):
            val = mx.abs(mx.random.normal(v.shape)) * 0.1 + 0.5
        elif k.endswith("running_mean"):
            val = mx.random.normal(v.shape) * 0.05
        elif k.endswith("batch_norm.weight") or re.search(r"norm.*\.weight$", k):
            val = 1.0 + mx.random.normal(v.shape) * 0.05
        else:
            val = mx.random.normal(v.shape) * 0.1
        new[k] = val.astype(mx.float32)
    module.update(tree_unflatten(list(new.items())))
    return new


def small_args(**over):
    base = dict(
        feat_in=80,
        n_layers=2,
        d_model=128,
        n_heads=4,
        ff_expansion_factor=4,
        subsampling_factor=8,
        self_attention_model="rel_pos",
        subsampling="dw_striding",
        conv_kernel_size=9,
        subsampling_conv_channels=32,
        pos_emb_max_len=5000,
        use_bias=True,
        xscaling=False,
    )
    base.update(over)
    return ConformerArgs(**base)


def gen_rel_shift():
    """rel_shift is a pure rearrangement; a tiny deterministic tensor suffices."""
    att = PKATT.RelPositionMultiHeadAttention(n_head=2, n_feat=8)
    # [B=1, H=2, Tq=3, pos_len=5], values 1..30 so the shift is eyeball-checkable.
    x = mx.arange(1, 1 + 1 * 2 * 3 * 5, dtype=mx.float32).reshape(1, 2, 3, 5)
    out = att.rel_shift(x)
    save_case(
        "rel_shift",
        {"in_0": x, "out_0": out},
        "relShift",
        {"shape": [1, 2, 3, 5]},
        1e-6,
        1e-6,
    )


def gen_attention():
    n_head, n_feat, t = 4, 128, 8
    att = PKATT.RelPositionMultiHeadAttention(n_head=n_head, n_feat=n_feat, bias=True)
    weights = randomize(att)

    x = mx.random.normal((1, t, n_feat)).astype(mx.float32)
    pos = mx.random.normal((1, 2 * t - 1, n_feat)).astype(mx.float32)
    out = att(x, x, x, pos_emb=pos)

    tensors = {"in_0": x, "in_pos": pos, "out_0": out}
    for k, v in weights.items():
        tensors[remap_key(k)] = v
    save_case(
        "attention_relpos",
        tensors,
        "RelPositionMultiHeadAttention",
        {"n_head": n_head, "n_feat": n_feat, "bias": True, "seq_len": t},
        1e-4,
        1e-4,
    )


def gen_block():
    d_model, n_heads, t = 256, 4, 10
    args = small_args(d_model=d_model, n_heads=n_heads, conv_kernel_size=9,
                      subsampling_conv_channels=64, feat_in=128, use_bias=True)
    blk = ConformerBlock(args)
    weights = randomize(blk)
    blk.eval()  # inference: BatchNorm uses running stats (matches the Dart port)

    x = mx.random.normal((1, t, d_model)).astype(mx.float32)
    pos = mx.random.normal((1, 2 * t - 1, d_model)).astype(mx.float32)
    out = blk(x, pos_emb=pos)

    tensors = {"in_0": x, "in_pos": pos, "out_0": out}
    for k, v in weights.items():
        tensors[remap_key(k)] = v
    save_case(
        "conformer_block",
        tensors,
        "ConformerBlock",
        {
            "d_model": d_model,
            "n_heads": n_heads,
            "conv_kernel_size": 9,
            "ff_expansion_factor": 4,
            "use_bias": True,
            "self_attention_model": "rel_pos",
            "seq_len": t,
        },
        1e-4,
        1e-4,
    )


def gen_encoder():
    feat_in, d_model, t = 80, 128, 200
    args = small_args(
        feat_in=feat_in,
        n_layers=2,
        d_model=d_model,
        n_heads=4,
        subsampling_factor=8,
        subsampling_conv_channels=32,
        conv_kernel_size=9,
        use_bias=False,  # matches the real parakeet-tdt config (use_bias=false)
        xscaling=False,
    )
    enc = Conformer(args)
    weights = randomize(enc)
    enc.eval()  # inference: BatchNorm uses running stats (matches the Dart port)

    mel = mx.random.normal((1, t, feat_in)).astype(mx.float32)
    lengths = mx.array([t], dtype=mx.int32)
    out, out_lengths = enc(mel, lengths)

    tensors = {
        "in_0": mel,
        "in_lengths": lengths,
        "out_0": out,
        "out_lengths": out_lengths.astype(mx.int32),
    }
    for k, v in weights.items():
        tensors[remap_key(k)] = v
    save_case(
        "conformer_encoder",
        tensors,
        "ConformerEncoder",
        {
            "feat_in": feat_in,
            "n_layers": 2,
            "d_model": d_model,
            "n_heads": 4,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 32,
            "conv_kernel_size": 9,
            "ff_expansion_factor": 4,
            "use_bias": False,
            "self_attention_model": "rel_pos",
            "xscaling": False,
            "in_seq_len": t,
        },
        1e-3,
        1e-3,
    )


# --------------------------------------------------------------------------- mel
def swift_window():
    """ParakeetAudio.swift makeWindow: symmetric hann(WIN_LENGTH) zero-centered
    into an N_FFT-length buffer (left = (N_FFT-WIN_LENGTH)//2)."""
    base = np.hanning(WIN_LENGTH)  # numpy symmetric hann == Swift hanningWindow
    left = (N_FFT - WIN_LENGTH) // 2
    right = N_FFT - WIN_LENGTH - left
    return np.concatenate([np.zeros(left), base, np.zeros(right)]).astype(np.float32)


def swift_logmel(sig):
    """Independent numpy port of ParakeetAudio.logMelSpectrogram."""
    x = sig.astype(np.float64)
    # pre-emphasis (preemph > 0): y[0]=x[0]; y[i]=x[i]-preemph*x[i-1]
    if PREEMPH > 0 and x.shape[0] > 1:
        x = np.concatenate([x[:1], x[1:] - PREEMPH * x[:-1]])

    # STFT: constant zero-pad n_fft/2 both sides, centered symmetric window.
    pad = N_FFT // 2
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad)])
    window = swift_window().astype(np.float64)
    # frame count matches parakeet-mlx's stft (uses win_length == n_fft here).
    t = (len(xp) - N_FFT + HOP_LENGTH) // HOP_LENGTH
    t = max(t, 1)
    needed = (t - 1) * HOP_LENGTH + N_FFT
    if len(xp) < needed:
        xp = np.concatenate([xp, np.zeros(needed - len(xp))])
    frames = np.stack([xp[i * HOP_LENGTH:i * HOP_LENGTH + N_FFT] for i in range(t)])
    spec = np.fft.rfft(frames * window, axis=1)
    power = (spec.real**2 + spec.imag**2)  # Re^2 + Im^2

    fb = librosa.filters.mel(
        sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0, fmax=SR / 2, norm="slaney"
    )  # [n_mels, n_freqs]
    mel = power @ fb.T  # [t, n_mels]
    mel = np.log(mel + LOG_GUARD)

    # per-feature (over time = axis 0) normalization, ddof=1.
    mean = mel.mean(axis=0, keepdims=True)
    denom = max(mel.shape[0] - 1, 1)
    var = ((mel - mean) ** 2).sum(axis=0, keepdims=True) / denom
    std = np.sqrt(var)
    normed = (mel - mean) / (std + 1e-5)
    return normed[np.newaxis, :, :].astype(np.float32)  # [1, t, n_mels]


def gen_mel():
    fs, data = wavfile.read(os.path.join(FIXTURES, "false-turn.wav"))
    assert fs == SR and data.dtype == np.int16
    mel_params = {
        "sampleRate": SR,
        "nFft": N_FFT,
        "nMels": N_MELS,
        "winLength": WIN_LENGTH,
        "hopLength": HOP_LENGTH,
        "preemph": PREEMPH,
        "window": "hann",
        "normalize": "per_feature",
        "logZeroGuardValue": LOG_GUARD,
        "magnitude": "Re2+Im2",
        "windowCentered": True,
        "padMode": "constant",
        "ddof": 1,
    }

    ft = (data[:32000].astype(np.float32)) / 32768.0
    save_case(
        "mel_swift_falseturn2s",
        {"in_0": mx.array(ft), "out_0": mx.array(swift_logmel(ft))},
        "parakeetLogMel",
        mel_params,
        1e-3,
        0.0,
    )

    # non-hop-aligned length (exercises the STFT last-frame boundary).
    ftu = (data[:32088].astype(np.float32)) / 32768.0
    save_case(
        "mel_swift_falseturn_unaligned",
        {"in_0": mx.array(ftu), "out_0": mx.array(swift_logmel(ftu))},
        "parakeetLogMel",
        mel_params,
        1e-3,
        0.0,
    )


def main():
    mx.random.seed(0)
    gen_rel_shift()
    gen_attention()
    gen_block()
    gen_encoder()
    gen_mel()

    def _v(pkg):
        try:
            import importlib.metadata as m

            return m.version(pkg)
        except Exception:
            return "unknown"

    provenance = {
        "generator": "tools/oracle/gen_parakeet_goldens.py",
        "oracle_modules": "parakeet_mlx.conformer / parakeet_mlx.attention",
        "versions": {
            "parakeet-mlx": _v("parakeet-mlx"),
            "mlx": mx.__version__,
            "numpy": np.__version__,
            "librosa": _v("librosa"),
            "scipy": _v("scipy"),
        },
        "weight_name_mapping": {
            "note": "subsampling only; all other keys identical",
            "pre_encode.conv.0.*": "pre_encode.conv0.*",
            "pre_encode.conv.{2+3i}.*": "pre_encode.depthwise_layers.{i}.*",
            "pre_encode.conv.{3+3i}.*": "pre_encode.pointwise_layers.{i}.*",
        },
        "mel_variant": "ParakeetAudio.swift (symmetric hann centered, constant "
        "pad, Re^2+Im^2, slaney mel, log(x+2^-24), per-feature ddof=1)",
        "wav_float_convention": "int16 / 32768.0",
    }
    with open(os.path.join(OUT_DIR, "_meta.json"), "w") as f:
        json.dump(provenance, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"Wrote Parakeet goldens to {OUT_DIR}")
    print("parakeet-mlx:", _v("parakeet-mlx"), "| mlx:", mx.__version__)


if __name__ == "__main__":
    main()
