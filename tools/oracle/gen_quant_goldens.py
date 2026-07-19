#!/usr/bin/env python3
"""Generate quantization goldens for packages/mlx from python mlx (the oracle).

Run:  uv run --python 3.12 --with mlx==0.31.1 tools/oracle/gen_quant_goldens.py

mlx is pinned to 0.31.1 to match the vendored MLX core (mlx-c v0.6.0 wraps core
v0.31.1; see packages/mlx/native/lib/.mlx_c_version).

Covers three surfaces, all authoritative against python mlx:
  * op level (test/goldens/ops/quant_*): mx.quantize / mx.dequantize /
    mx.quantized_matmul. The packed uint32 weight is stored so the Dart port can
    assert EXACT packing equality (deterministic affine packing), plus the
    dequantize round-trip and the quantized matmul.
  * nn layers (test/goldens/layers/qlinear_* / qembed_*): nn.QuantizedLinear /
    nn.QuantizedEmbedding forward + asLinear, built from the same float weights
    the Dart `fromLinear` / update() paths consume.
  * structural (test/goldens/layers/quant_model): a whole nn model quantized by
    nn.quantize, its packed checkpoint exported so the Dart quantizeModel +
    strict update() flow can bind and forward-match end to end.

Packed layout (verified): weight (out, in) -> wq (out, in*bits/32) uint32;
scales / biases (out, in/group_size) float32; transpose=true => x @ w.T.

Determinism: a single mx.random.seed(0) plus fixed case order makes every run
byte-identical, so the committed goldens double as a regression check.
"""

import json
import os

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

BASE = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "packages", "mlx", "test", "goldens")
)
OPS_DIR = os.path.join(BASE, "ops")
LAYERS_DIR = os.path.join(BASE, "layers")

mx.random.seed(0)


def save_case(out_dir, name, tensors, op, params, atol, rtol):
    os.makedirs(out_dir, exist_ok=True)
    evaled = {}
    for k, v in tensors.items():
        a = v if isinstance(v, mx.array) else mx.array(v)
        mx.eval(a)
        evaled[k] = a
    mx.save_safetensors(os.path.join(out_dir, name + ".safetensors"), evaled, {})
    meta = {
        "op": op,
        "params": params,
        "atol": atol,
        "rtol": rtol,
        "inputs": sorted(k for k in tensors if k.startswith("in_")),
        "outputs": sorted(k for k in tensors if k.startswith("out")),
    }
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")


def f32(*shape):
    return mx.random.normal(shape).astype(mx.float32)


# Identical mlx kernels on both sides -> effectively exact; small headroom for
# GPU reduction-order jitter.
EXACT = (1e-6, 1e-6)
ACC = (1e-4, 1e-4)

IN, OUT = 128, 64
COMBOS = [(64, 4), (64, 8), (32, 4), (32, 8)]


def main():
    # --- op level: quantize / dequantize / quantized_matmul ----------------
    for gs, bits in COMBOS:
        w = f32(OUT, IN)
        x = f32(4, IN)
        wq, scales, biases = mx.quantize(w, group_size=gs, bits=bits)
        dq = mx.dequantize(wq, scales, biases, group_size=gs, bits=bits)
        qmm = mx.quantized_matmul(
            x, wq, scales=scales, biases=biases, transpose=True,
            group_size=gs, bits=bits,
        )
        save_case(
            OPS_DIR, f"quant_g{gs}b{bits}",
            {
                "w": w, "x": x, "wq": wq, "scales": scales, "biases": biases,
                "dq": dq, "qmm": qmm,
            },
            "quantize", {"group_size": gs, "bits": bits}, *ACC,
        )

    # --- nn.QuantizedLinear : forward from float Linear (from_linear path) --
    for gs, bits in COMBOS:
        for bias in (True, False):
            lin = nn.Linear(IN, OUT, bias=bias)
            lin.weight = f32(OUT, IN)
            tensors = {"w": lin.weight}
            if bias:
                lin.bias = f32(OUT)
                tensors["bias"] = lin.bias
            ql = nn.QuantizedLinear.from_linear(lin, group_size=gs, bits=bits)
            x = f32(4, IN)
            tensors["weight"] = ql.weight  # packed uint32 (checkpoint key)
            tensors["scales"] = ql.scales
            tensors["biases"] = ql.biases
            tensors["in_0"] = x
            tensors["out_0"] = ql(x)
            save_case(
                LAYERS_DIR,
                f"qlinear_g{gs}b{bits}_{'bias' if bias else 'nobias'}",
                tensors, "QuantizedLinear",
                {"in_dims": IN, "out_dims": OUT, "group_size": gs, "bits": bits,
                 "bias": bias},
                *ACC,
            )

    # --- nn.QuantizedEmbedding : forward (lookup+dequant) + asLinear --------
    N_EMB = 48
    for gs, bits in [(64, 4), (32, 8)]:
        w = f32(N_EMB, IN)
        wq, scales, biases = mx.quantize(w, group_size=gs, bits=bits)
        qe = nn.QuantizedEmbedding(N_EMB, IN, group_size=gs, bits=bits)
        qe.weight, qe.scales, qe.biases = wq, scales, biases
        idx = mx.array([[0, 5, 47, 12], [3, 3, 1, 46]], dtype=mx.int32)
        x_lin = f32(3, IN)
        save_case(
            LAYERS_DIR, f"qembed_g{gs}b{bits}",
            {
                "in_0": idx, "w": w, "weight": wq, "scales": scales,
                "biases": biases, "in_lin": x_lin,
                "out_0": qe(idx), "out_lin": qe.as_linear(x_lin),
            },
            "QuantizedEmbedding",
            {"num_embeddings": N_EMB, "dims": IN, "group_size": gs, "bits": bits},
            *ACC,
        )

    # --- structural: quantize a whole model, export packed checkpoint -------
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin1 = nn.Linear(32, 64)
            self.lin2 = nn.Linear(64, 32, bias=False)

        def __call__(self, x):
            return self.lin2(nn.relu(self.lin1(x)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(32)
            self.blocks = [Block(), Block()]

        def __call__(self, x):
            x = self.norm(x)
            for b in self.blocks:
                x = b(x)
            return x

    net = Net()
    nn.quantize(net, group_size=32, bits=4,
                class_predicate=lambda path, m: isinstance(m, nn.Linear))
    ckpt = dict(tree_flatten(net.parameters()))
    x = f32(4, 32)
    y = net(x)
    save_case(
        LAYERS_DIR, "quant_model",
        {"in_0": x, "out_0": y, **ckpt},
        "quantizeModel",
        {"group_size": 32, "bits": 4, "checkpoint_keys": sorted(ckpt.keys())},
        *ACC,
    )

    print(f"Wrote quant goldens under {BASE}")


if __name__ == "__main__":
    main()
