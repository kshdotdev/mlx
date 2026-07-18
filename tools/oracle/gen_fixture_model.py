#!/usr/bin/env python3
"""Generate the committed Parakeet-TDT fixture model + decoder-side goldens.

Run:
  uv run --python 3.12 --with mlx==0.31.1 --with 'parakeet-mlx==0.5.2' \
      --with librosa --with scipy \
      tools/oracle/gen_fixture_model.py

Oracle stack (pinned, identical to gen_parakeet_goldens.py):
  - parakeet-mlx == 0.5.2  (parakeet_mlx.conformer / .rnnt are the reference
                            modules the Swift port and this Dart port both follow)
  - mlx          == 0.31.1 (matches the vendored MLX core wrapped by packages/mlx)
  - librosa / scipy        (Swift-variant mel: filterbank for the encode golden)

Two artifacts are produced:

1. A COMMITTED tiny-but-complete TDT fixture model at
   packages/mlx_audio/test/fixtures/tdt_fixture/ :
     - config.json  (structurally-complete TDT config; small dims)
     - model.safetensors  (seeded weights under REAL NeMo-convention, PRE-remap
       checkpoint key names: `encoder.pre_encode.conv.{0,2,3,5,6}.*`,
       `decoder.prediction.dec_rnn.lstm.N.*`, `joint.joint_net.2.*`, ...)
   `ParakeetTdtModel.fromDirectory` must remap those keys and strict-update — so
   the fixture is the exercise of the remap path (mirrors the 0.6B checkpoint).

   Weights are seeded directly into parakeet-mlx modules; the flat parakeet-mlx
   names ARE the NeMo checkpoint names (parakeet-mlx keeps the flat `conv.N`
   subsampling list and snake-case `pos_bias_u/v`), so writing them prefixed by
   `encoder.` / `decoder.` / `joint.` yields the pre-remap checkpoint layout.

2. Decoder-side goldens in packages/mlx_audio/test/goldens/parakeet/ :
     - fixture_encode        : encode() on a seeded 1-s audio (mel -> encoder).
     - fixture_pred_step     : predict-net step on a non-blank token + seeded state.
     - fixture_pred_step_blank: predict-net step on the BLANK token (zero-embed).
     - fixture_joint         : joint logits on a seeded (enc, pred) pair.
   These carry only in_*/out_* tensors; the Dart test loads the weights from the
   committed fixture dir via fromDirectory, so the goldens stay weight-free.

B=1 note: parakeet-mlx's stacked LSTM applies a batch_first transpose that is
numerically equivalent to the Swift `NemoStackedLSTM` (and this Dart port) only
at batch size 1. Every pred-step golden is generated at B=1, matching the Phase-6
serial decode path this port targets.

Determinism: one `mx.random.seed(0)` + fixed construction order makes every run
byte-identical, so the committed fixture + goldens double as a regression check.
"""

import json
import os

import librosa
import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from parakeet_mlx.conformer import ConformerArgs, Conformer
from parakeet_mlx.rnnt import (
    PredictArgs,
    PredictNetworkArgs,
    JointArgs,
    JointNetworkArgs,
    PredictNetwork,
    JointNetwork,
)

HERE = os.path.dirname(__file__)
GOLDENS = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "goldens", "parakeet")
)
FIXTURE_DIR = os.path.normpath(
    os.path.join(
        HERE, "..", "..", "packages", "mlx_audio", "test", "fixtures", "tdt_fixture"
    )
)
# Negative-test fixture: same key set as tdt_fixture but ONE key renamed, so
# fromDirectory's strict update fails. Values are 1-element placeholders — the
# missing/unexpected-key gate in Module.update fires before any shape check, so
# only the key set matters (keeps this fixture a few KB, not ~570 KB).
BADKEY_DIR = os.path.normpath(
    os.path.join(
        HERE, "..", "..", "packages", "mlx_audio", "test", "fixtures",
        "tdt_fixture_badkey",
    )
)
BADKEY_RENAME = ("joint.pred.weight", "joint.pred.renamed_weight")

# --------------------------------------------------------------------- fixture dims
FEATURES = 32          # encoder feat_in / n_mels
D_MODEL = 64
N_HEADS = 2            # head_dim = 32
N_LAYERS = 2
FF_EXPANSION = 2
SUBSAMPLING = 8        # samplingNum = 3 -> conv0 + 2 depthwise + 2 pointwise
CONV_CHANNELS = 16
CONV_KERNEL = 9
POS_EMB_MAX_LEN = 128
USE_BIAS = False       # matches the real parakeet-tdt encoder (use_bias=false)

VOCAB = ["▁", "a", "b", "."]   # ["▁", "a", "b", "."]
VOCAB_SIZE = len(VOCAB)             # 4
DURATIONS = [0, 1, 2]
PRED_HIDDEN = 8
PRED_RNN_LAYERS = 2                 # exercise the stacked (multi-layer) LSTM
RNN_HIDDEN = 8
JOINT_HIDDEN = 8
BLANK_ID = VOCAB_SIZE              # 4 (blank_as_pad)

# mel front-end (Swift variant, matches parakeet_audio.dart / gen_parakeet_goldens)
SR = 16000
N_FFT = 512
WIN_LENGTH = 400       # window_size 0.025 * 16000
HOP_LENGTH = 160       # window_stride 0.01 * 16000
PREEMPH = 0.97
LOG_GUARD = 2.0**-24
AUDIO_LEN = 16000      # 1 second


# --------------------------------------------------------------------------- mel
def swift_window():
    """Symmetric hann(WIN_LENGTH) zero-centered into an N_FFT buffer."""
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


# ---------------------------------------------------------------------- seeding
def randomize(module):
    """Seed sane random parameters into `module`; return the parakeet-mlx-named
    flat dict actually loaded."""
    new = {}
    for k, v in tree_flatten(module.parameters()):
        if k.endswith("running_var"):
            val = mx.abs(mx.random.normal(v.shape)) * 0.1 + 0.5
        elif k.endswith("running_mean"):
            val = mx.random.normal(v.shape) * 0.05
        elif k.endswith("batch_norm.weight") or (
            "norm" in k and k.endswith(".weight")
        ):
            val = 1.0 + mx.random.normal(v.shape) * 0.05
        else:
            val = mx.random.normal(v.shape) * 0.1
        new[k] = val.astype(mx.float32)
    module.update(tree_unflatten(list(new.items())))
    return new


def conformer_args():
    return ConformerArgs(
        feat_in=FEATURES,
        n_layers=N_LAYERS,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        ff_expansion_factor=FF_EXPANSION,
        subsampling_factor=SUBSAMPLING,
        self_attention_model="rel_pos",
        subsampling="dw_striding",
        conv_kernel_size=CONV_KERNEL,
        subsampling_conv_channels=CONV_CHANNELS,
        pos_emb_max_len=POS_EMB_MAX_LEN,
        use_bias=USE_BIAS,
        xscaling=False,
    )


def predict_args():
    return PredictArgs(
        blank_as_pad=True,
        vocab_size=VOCAB_SIZE,
        prednet=PredictNetworkArgs(
            pred_hidden=PRED_HIDDEN,
            pred_rnn_layers=PRED_RNN_LAYERS,
            rnn_hidden_size=RNN_HIDDEN,
        ),
    )


def joint_args():
    return JointArgs(
        num_classes=VOCAB_SIZE,
        vocabulary=VOCAB,
        jointnet=JointNetworkArgs(
            joint_hidden=JOINT_HIDDEN,
            activation="relu",
            encoder_hidden=D_MODEL,
            pred_hidden=RNN_HIDDEN,
        ),
        num_extra_outputs=len(DURATIONS),
    )


# ------------------------------------------------------------------- golden I/O
def save_case(name, tensors, meta_extra, atol, rtol):
    os.makedirs(GOLDENS, exist_ok=True)
    evaled = {}
    for k, v in tensors.items():
        a = v if isinstance(v, mx.array) else mx.array(v)
        a = a.astype(mx.int32) if a.dtype in (mx.int32, mx.int64) else a.astype(mx.float32)
        mx.eval(a)
        evaled[k] = a
    mx.save_safetensors(os.path.join(GOLDENS, name + ".safetensors"), evaled, {})
    meta = {
        "atol": atol,
        "rtol": rtol,
        "inputs": sorted(k for k in tensors if k.startswith("in_")),
        "outputs": sorted(k for k in tensors if k.startswith("out_")),
        **meta_extra,
    }
    with open(os.path.join(GOLDENS, name + ".json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")


CONFIG_JSON = f"""{{
  "target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
  "model_defaults": {{"tdt_durations": {DURATIONS}}},
  "preprocessor": {{
    "sample_rate": {SR},
    "normalize": "per_feature",
    "window_size": 0.025,
    "window_stride": 0.01,
    "window": "hann",
    "features": {FEATURES},
    "n_fft": {N_FFT},
    "dither": 0.0
  }},
  "encoder": {{
    "feat_in": {FEATURES},
    "n_layers": {N_LAYERS},
    "d_model": {D_MODEL},
    "n_heads": {N_HEADS},
    "ff_expansion_factor": {FF_EXPANSION},
    "subsampling_factor": {SUBSAMPLING},
    "self_attention_model": "rel_pos",
    "subsampling": "dw_striding",
    "conv_kernel_size": {CONV_KERNEL},
    "subsampling_conv_channels": {CONV_CHANNELS},
    "pos_emb_max_len": {POS_EMB_MAX_LEN},
    "use_bias": {str(USE_BIAS).lower()},
    "xscaling": false
  }},
  "decoder": {{
    "blank_as_pad": true,
    "vocab_size": {VOCAB_SIZE},
    "prednet": {{
      "pred_hidden": {PRED_HIDDEN},
      "pred_rnn_layers": {PRED_RNN_LAYERS},
      "rnn_hidden_size": {RNN_HIDDEN}
    }}
  }},
  "joint": {{
    "num_classes": {VOCAB_SIZE},
    "num_extra_outputs": {len(DURATIONS)},
    "vocabulary": {json.dumps(VOCAB)},
    "jointnet": {{
      "joint_hidden": {JOINT_HIDDEN},
      "activation": "relu",
      "encoder_hidden": {D_MODEL},
      "pred_hidden": {RNN_HIDDEN}
    }}
  }},
  "decoding": {{
    "model_type": "tdt",
    "durations": {DURATIONS},
    "greedy": {{"max_symbols": 4}}
  }}
}}
"""


def main():
    mx.random.seed(0)
    os.makedirs(FIXTURE_DIR, exist_ok=True)

    # --- build + seed modules (fixed order for determinism) ---
    encoder = Conformer(conformer_args())
    enc_w = randomize(encoder)
    encoder.eval()  # inference: BatchNorm uses running stats (matches the Dart port)

    predict = PredictNetwork(predict_args())
    pred_w = randomize(predict)

    joint = JointNetwork(joint_args())
    joint_w = randomize(joint)

    # --- write fixture model.safetensors with PRE-remap checkpoint keys ---
    weights = {}
    for k, v in enc_w.items():
        weights[f"encoder.{k}"] = v.astype(mx.float32)
    for k, v in pred_w.items():
        weights[f"decoder.{k}"] = v.astype(mx.float32)
    for k, v in joint_w.items():
        weights[f"joint.{k}"] = v.astype(mx.float32)
    for a in weights.values():
        mx.eval(a)
    mx.save_safetensors(os.path.join(FIXTURE_DIR, "model.safetensors"), weights, {})
    with open(os.path.join(FIXTURE_DIR, "config.json"), "w") as f:
        f.write(CONFIG_JSON)

    # --- negative-test fixture: identical key set with ONE key renamed ---
    os.makedirs(BADKEY_DIR, exist_ok=True)
    bad_src, bad_dst = BADKEY_RENAME
    assert bad_src in weights, f"rename source {bad_src} missing from fixture keys"
    placeholders = {}
    for k in weights:
        name = bad_dst if k == bad_src else k
        placeholders[name] = mx.zeros((1,), dtype=mx.float32)
    for a in placeholders.values():
        mx.eval(a)
    mx.save_safetensors(os.path.join(BADKEY_DIR, "model.safetensors"), placeholders, {})
    with open(os.path.join(BADKEY_DIR, "config.json"), "w") as f:
        f.write(CONFIG_JSON)

    # --- 1) encode golden: seeded 1-s audio -> mel -> encoder ---
    tt = np.arange(AUDIO_LEN, dtype=np.float64) / SR
    rng = np.random.default_rng(0)
    audio = (0.1 * np.sin(2 * np.pi * 220.0 * tt)
             + 0.02 * rng.standard_normal(AUDIO_LEN)).astype(np.float32)
    mel = swift_logmel(audio)  # [1, T, FEATURES]
    T = mel.shape[1]
    enc_out, enc_len = encoder(mx.array(mel), mx.array([T], dtype=mx.int32))
    mx.eval(enc_out, enc_len)
    save_case(
        "fixture_encode",
        {
            "in_audio": mx.array(audio),
            "out_encoded": enc_out,
            "out_length": enc_len.astype(mx.int32),
        },
        {"op": "ParakeetTdtModel.encode", "in_seq_len": T},
        2e-3,
        0.0,
    )

    # --- 2) pred-net step golden (non-blank token + seeded state) ---
    in_hidden = mx.random.normal((PRED_RNN_LAYERS, 1, RNN_HIDDEN)).astype(mx.float32) * 0.3
    in_cell = mx.random.normal((PRED_RNN_LAYERS, 1, RNN_HIDDEN)).astype(mx.float32) * 0.3
    mx.eval(in_hidden, in_cell)
    tok = mx.array([[2]], dtype=mx.int32)  # 'b' (non-blank)
    pred_out, (h_out, c_out) = predict(tok, (in_hidden, in_cell))
    mx.eval(pred_out, h_out, c_out)
    save_case(
        "fixture_pred_step",
        {
            "in_token": tok,
            "in_hidden": in_hidden,
            "in_cell": in_cell,
            "out_pred": pred_out,
            "out_hidden": h_out,
            "out_cell": c_out,
        },
        {"op": "PredictNetwork.step", "token": 2, "blank_id": BLANK_ID},
        1e-4,
        1e-4,
    )

    # --- 3) pred-net step golden (BLANK token -> zero embedding) ---
    #     parakeet-mlx zeros the embedding when y is None; our Dart step masks the
    #     blank token's embedding to zero -> identical dec_rnn input.
    bh = mx.random.normal((PRED_RNN_LAYERS, 1, RNN_HIDDEN)).astype(mx.float32) * 0.3
    bc = mx.random.normal((PRED_RNN_LAYERS, 1, RNN_HIDDEN)).astype(mx.float32) * 0.3
    mx.eval(bh, bc)
    bpred, (bh_out, bc_out) = predict(None, (bh, bc))
    mx.eval(bpred, bh_out, bc_out)
    save_case(
        "fixture_pred_step_blank",
        {
            "in_token": mx.array([[BLANK_ID]], dtype=mx.int32),
            "in_hidden": bh,
            "in_cell": bc,
            "out_pred": bpred,
            "out_hidden": bh_out,
            "out_cell": bc_out,
        },
        {"op": "PredictNetwork.step", "token": BLANK_ID, "blank_id": BLANK_ID},
        1e-4,
        1e-4,
    )

    # --- 4) joint golden: seeded (enc, pred) pair -> logits ---
    in_enc = mx.random.normal((1, 1, D_MODEL)).astype(mx.float32)
    in_pred = mx.random.normal((1, 1, RNN_HIDDEN)).astype(mx.float32)
    mx.eval(in_enc, in_pred)
    logits = joint(in_enc, in_pred)
    mx.eval(logits)
    save_case(
        "fixture_joint",
        {"in_enc": in_enc, "in_pred": in_pred, "out_logits": logits},
        {"op": "JointNetwork", "num_classes": VOCAB_SIZE + 1 + len(DURATIONS)},
        1e-4,
        1e-4,
    )

    def _v(pkg):
        try:
            import importlib.metadata as m

            return m.version(pkg)
        except Exception:
            return "unknown"

    provenance = {
        "generator": "tools/oracle/gen_fixture_model.py",
        "oracle_modules": "parakeet_mlx.conformer.Conformer / parakeet_mlx.rnnt.{PredictNetwork,JointNetwork}",
        "versions": {
            "parakeet-mlx": _v("parakeet-mlx"),
            "mlx": mx.__version__,
            "numpy": np.__version__,
            "librosa": _v("librosa"),
        },
        "fixture_key_convention": "PRE-remap NeMo checkpoint names (encoder.pre_encode.conv.N, "
        "decoder.prediction.dec_rnn.lstm.N, joint.joint_net.2); fromDirectory remap is exercised",
        "batch_size_note": "pred-step goldens generated at B=1 (parakeet-mlx stacked-LSTM "
        "batch_first transpose == Swift NemoStackedLSTM only at B=1)",
    }
    with open(os.path.join(GOLDENS, "_fixture_meta.json"), "w") as f:
        json.dump(provenance, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"Wrote fixture model to {FIXTURE_DIR}")
    print(f"Wrote badkey fixture to {BADKEY_DIR}")
    print(f"Wrote decoder goldens to {GOLDENS}")
    print("parakeet-mlx:", _v("parakeet-mlx"), "| mlx:", mx.__version__)
    print("fixture keys:", len(weights), "| encode T:", T, "| enc_out:", enc_out.shape)


if __name__ == "__main__":
    main()
