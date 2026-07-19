#!/usr/bin/env python3
"""Generate the QUANTIZED (4-bit) Parakeet-TDT fixture + goldens (Swift-faithful).

Run:
  uv run --python 3.12 --with mlx==0.31.1 --with 'parakeet-mlx==0.5.2' \
      --with librosa --with scipy --with dacite --with huggingface_hub \
      tools/oracle/gen_parakeet_4bit_fixture.py

No upstream quantized Parakeet checkpoint exists, so — exactly as the Swift port
would load one — this SYNTHESISES a tiny quantized fixture from the committed
float `tdt_fixture` and goldens the parakeet-mlx forward/decode ON that quantized
model (parakeet-mlx handles the quantized modules directly via `nn.quantize`, so
its encoder/decode ARE the oracle; no hand-rolled modules needed).

What it does
------------
1. Loads the committed `tdt_fixture` into a real `parakeet_mlx.ParakeetTDT`.
2. `nn.quantize(gs=64, bits=4)` with a predicate mirroring what mx.quantize can
   pack: nn.Linear whose in-dim is a multiple of the group size. That is exactly
   the Conformer FF/attention Linears, the subsampling `out`, and `joint.enc`;
   it SKIPS `joint.pred` / `joint.joint_net` (in-dim 8) and the token embedding
   (dims 8) — they stay float, as a real mixed checkpoint would.
3. Exports the packed state (raw parakeet-mlx layout keys, uint32 weight +
   float scales/biases where quantized) to `test/fixtures/tdt_fixture_4bit/`,
   with a `config.json` = the float config + `"quantization": {group_size,bits}`.
4. Also writes `tdt_fixture_4bit_badkey/`: identical but with ONE `.scales`
   dropped (its packed `.weight` kept) — the actionable
   `validateQuantizedWeights` negative case.
5. Goldens the QUANTIZED encoder forward (allclose) and the QUANTIZED greedy TDT
   decode (exact token ids + frames) on the committed `in_audio`.

Determinism: committed fixture weights + committed audio + deterministic
mx.quantize/greedy decode -> regenerates byte-identically.
"""

import json
import os

import librosa
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from parakeet_mlx.utils import from_config

HERE = os.path.dirname(__file__)
FIXTURES = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "fixtures")
)
GOLDENS = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "goldens", "parakeet")
)
FLOAT_FIXTURE = os.path.join(FIXTURES, "tdt_fixture")
OUT_4BIT = os.path.join(FIXTURES, "tdt_fixture_4bit")
OUT_BADKEY = os.path.join(FIXTURES, "tdt_fixture_4bit_badkey")

GROUP_SIZE = 64
BITS = 4

# mel front-end constants (Swift variant; identical to gen_decode_golden.py).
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


def _quantizable(_path, module):
    # Mirror mx.quantize packability: an nn.Linear whose in-dim is a multiple of
    # the group size (and thus (in*bits) % 32 == 0 for bits in {4,8}).
    return isinstance(module, nn.Linear) and module.weight.shape[1] % GROUP_SIZE == 0


def _save_safetensors(path, flat):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mx.save_safetensors(path, {k: v for k, v in flat.items()}, {"format": "mlx"})


def main():
    with open(os.path.join(FLOAT_FIXTURE, "config.json"), "r") as f:
        config = json.load(f)

    model = from_config(config)
    model.load_weights(os.path.join(FLOAT_FIXTURE, "model.safetensors"))
    nn.quantize(model, group_size=GROUP_SIZE, bits=BITS, class_predicate=_quantizable)
    model.eval()

    flat = dict(tree_flatten(model.parameters()))
    for k in flat:
        mx.eval(flat[k])

    quantized_layers = sorted(
        k[: -len(".scales")] for k in flat if k.endswith(".scales")
    )
    print(f"quantized {len(quantized_layers)} layers:")
    for k in quantized_layers:
        print("  ", k, tuple(flat[k + ".weight"].shape), flat[k + ".weight"].dtype)

    # --- 1) the 4-bit fixture -------------------------------------------------
    quant_config = dict(config)
    quant_config["quantization"] = {"group_size": GROUP_SIZE, "bits": BITS}
    os.makedirs(OUT_4BIT, exist_ok=True)
    with open(os.path.join(OUT_4BIT, "config.json"), "w") as f:
        json.dump(quant_config, f, indent=2, ensure_ascii=False)
        f.write("\n")
    _save_safetensors(os.path.join(OUT_4BIT, "model.safetensors"), flat)

    # --- 2) the badkey fixture: drop ONE .scales, keep its packed .weight -----
    drop_layer = "encoder.pre_encode.out"
    assert drop_layer + ".scales" in flat, drop_layer
    bad = {k: v for k, v in flat.items() if k != drop_layer + ".scales"}
    os.makedirs(OUT_BADKEY, exist_ok=True)
    with open(os.path.join(OUT_BADKEY, "config.json"), "w") as f:
        json.dump(quant_config, f, indent=2, ensure_ascii=False)
        f.write("\n")
    _save_safetensors(os.path.join(OUT_BADKEY, "model.safetensors"), bad)

    # --- 3) goldens: quantized encoder forward + greedy decode ----------------
    enc_golden = mx.load(os.path.join(GOLDENS, "fixture_encode.safetensors"))
    audio = np.array(enc_golden["in_audio"], copy=False).astype(np.float32)
    mel = mx.array(swift_logmel(audio))

    features, lengths = model.encoder(mel)
    mx.eval(features, lengths)
    _save_safetensors(
        os.path.join(GOLDENS, "fixture_encode_4bit.safetensors"),
        {
            "in_audio": mx.array(audio),
            "out_encoded": features.astype(mx.float32),
            "out_length": lengths.astype(mx.int32),
        },
    )
    with open(os.path.join(GOLDENS, "fixture_encode_4bit.json"), "w") as f:
        json.dump(
            {
                "op": "ParakeetTdtModel.encode (4-bit)",
                "oracle": "parakeet_mlx Conformer.__call__ on the nn.quantize'd model",
                "params": {"group_size": GROUP_SIZE, "bits": BITS},
                "inputs": ["in_audio"],
                "outputs": ["out_encoded", "out_length"],
                "atol": 1e-3,
                "rtol": 1e-3,
            },
            f,
            indent=2,
        )
        f.write("\n")

    time_ratio = model.time_ratio
    result = model.generate(mel)[0]
    tokens = result.tokens
    decode_golden = {
        "op": "ParakeetTdtModel.generate (4-bit)",
        "oracle": "parakeet_mlx.ParakeetTDT greedy decode on the nn.quantize'd model",
        "quantization": {"group_size": GROUP_SIZE, "bits": BITS},
        "compute_dtype": "float32",
        "time_ratio_seconds": time_ratio,
        "quantized_layers": quantized_layers,
        "text": result.text,
        "token_ids": [int(t.id) for t in tokens],
        "start_frames": [int(round(t.start / time_ratio)) for t in tokens],
        "duration_frames": [int(round(t.duration / time_ratio)) for t in tokens],
    }
    with open(os.path.join(GOLDENS, "parakeet_decode_fixture_4bit.json"), "w") as f:
        json.dump(decode_golden, f, indent=2, ensure_ascii=False)
        f.write("\n")

    def _v(pkg):
        try:
            import importlib.metadata as m

            return m.version(pkg)
        except Exception:
            return "unknown"

    print("wrote", OUT_4BIT, "and", OUT_BADKEY)
    print("encoder frames:", int(features.shape[1]))
    print("decode text:", repr(result.text), "ids:", decode_golden["token_ids"])
    print("parakeet-mlx:", _v("parakeet-mlx"), "| mlx:", mx.__version__)


if __name__ == "__main__":
    main()
