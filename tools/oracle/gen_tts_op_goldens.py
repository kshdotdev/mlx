#!/usr/bin/env python3
"""Generate L1 op goldens for the TTS/Mimi additions (packages/mlx) from MLX.

Run:  uv run --python 3.12 --with mlx==0.31.1 tools/oracle/gen_tts_op_goldens.py

Kept in a SEPARATE file from gen_op_goldens.py so the existing op goldens are
never perturbed (their committed bytes depend on a fixed global-RNG draw order).
This file has its own seed and writes new cases into the same goldens/ops dir.

Covers the T1 additions: conv_transpose1d (stride / padding / output_padding /
native-groups depthwise / block-diagonal depthwise emulation), eye, tile,
repeat, elu, gelu_approx, rope, and the cross-language random-seed/normal parity
(the committed out_0 is the exact python `mx.random.seed(s); mx.random.normal`).

Determinism: fixed seed + fixed case order → byte-identical re-runs. The random
parity cases reset the global seed, so they run LAST (after all input draws).

Sidecar format matches gen_op_goldens.py: {op, params, atol, rtol, inputs,
outputs}; `op` is the DART API name.
"""

import json
import math
import os

import mlx.core as mx
import mlx.nn as nn

OUT_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "packages", "mlx", "test", "goldens", "ops"
)
OUT_DIR = os.path.normpath(OUT_DIR)

mx.random.seed(1234)

TIGHT = (1e-5, 1e-5)
ACC = (1e-4, 1e-4)


def f32(*shape):
    return mx.random.normal(shape).astype(mx.float32)


def save_case(name, tensors, op, params, atol, rtol):
    os.makedirs(OUT_DIR, exist_ok=True)
    evaled = {}
    for k, v in tensors.items():
        a = v if isinstance(v, mx.array) else mx.array(v)
        mx.eval(a)
        evaled[k] = a
    st_path = os.path.join(OUT_DIR, name + ".safetensors")
    mx.save_safetensors(st_path, evaled, {})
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


def conv_transpose_case(name, x, w, *, stride, padding, dilation, output_padding, groups):
    y = mx.conv_transpose1d(
        x, w, stride=stride, padding=padding, dilation=dilation,
        output_padding=output_padding, groups=groups,
    )
    save_case(
        name,
        {"in_0": x, "in_1": w, "out_0": y},
        "convTranspose1d",
        {
            "stride": stride, "padding": padding, "dilation": dilation,
            "outputPadding": output_padding, "groups": groups,
        },
        *ACC,
    )


def main():
    # --- conv_transpose1d: input NLC = [N, L, Cin], weight [Cout, K, Cin/groups]
    x = f32(2, 5, 4)
    conv_transpose_case("conv_transpose1d_basic", x, f32(6, 3, 4),
                        stride=1, padding=0, dilation=1, output_padding=0, groups=1)
    conv_transpose_case("conv_transpose1d_stride2", x, f32(6, 3, 4),
                        stride=2, padding=0, dilation=1, output_padding=0, groups=1)
    conv_transpose_case("conv_transpose1d_outpad", x, f32(6, 4, 4),
                        stride=2, padding=0, dilation=1, output_padding=1, groups=1)
    conv_transpose_case("conv_transpose1d_padding", x, f32(6, 4, 4),
                        stride=2, padding=1, dilation=1, output_padding=0, groups=1)

    # Depthwise via NATIVE groups (the oracle's ConvTrUpsample1d path): weight
    # [C, K, 1], groups == Cin == Cout. Stored out is the reference the Dart
    # Mimi convtr must match; the Dart op-test also rebuilds a block-diagonal
    # weight (eye + repeat) and calls groups=1, and BOTH must equal out_0.
    xc = f32(2, 5, 4)
    conv_transpose_case("conv_transpose1d_depthwise", xc, f32(4, 6, 1),
                        stride=2, padding=0, dilation=1, output_padding=0, groups=4)

    # --- eye
    for nm, n, m, k in [("eye_square", 4, 4, 0), ("eye_rect", 3, 5, 0),
                        ("eye_offset", 4, 4, 1)]:
        save_case(nm, {"out_0": mx.eye(n, m, k, dtype=mx.float32)},
                  "eye", {"n": n, "m": m, "k": k}, *TIGHT)

    # --- tile
    t = f32(2, 3)
    save_case("tile_basic", {"in_0": t, "out_0": mx.tile(t, [2, 1])},
              "tiled", {"reps": [2, 1]}, *TIGHT)

    # --- repeat (along axis)
    r = f32(2, 3)
    save_case("repeat_axis1", {"in_0": r, "out_0": mx.repeat(r, 3, axis=1)},
              "repeated", {"count": 3, "axis": 1}, *TIGHT)

    # --- elu (alpha = 1)
    e = f32(4, 5)
    save_case("elu_basic", {"in_0": e, "out_0": nn.elu(e, alpha=1.0)},
              "elu", {"alpha": 1.0}, *TIGHT)

    # --- gelu_approx (tanh approximation — the Mimi MLP activation)
    g = f32(4, 5)
    save_case("gelu_approx_basic", {"in_0": g, "out_0": nn.gelu_approx(g)},
              "geluApprox", {}, *TIGHT)

    # --- rope (traditional, the Mimi attention positional embedding)
    for nm, off in [("rope_offset0", 0), ("rope_offset3", 3)]:
        q = f32(1, 4, 5, 16)  # [B, H, T, D]
        rp = nn.RoPE(16, traditional=True, base=10000.0)
        save_case(nm, {"in_0": q, "out_0": rp(q, offset=off)},
                  "rope", {"dims": 16, "base": 10000.0, "traditional": True,
                           "offset": off}, *ACC)

    # --- random seed/normal parity (LAST: these reset the global RNG).
    for nm, seed, shape in [
        ("random_normal_seed42", 42, [2, 3]),
        ("random_normal_seed0", 0, [4]),
        ("random_normal_seed7", 7, [3, 2, 2]),
    ]:
        mx.random.seed(seed)
        out = mx.random.normal(shape).astype(mx.float32)
        save_case(nm, {"out_0": out}, "randomNormal",
                  {"seed": seed, "shape": shape}, *TIGHT)


if __name__ == "__main__":
    main()
