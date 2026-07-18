#!/usr/bin/env python3
"""Generate L1 op goldens for packages/mlx from Python MLX (the oracle).

Run:  uv run --python 3.12 --with mlx==0.31.1 tools/oracle/gen_op_goldens.py

mlx is pinned to 0.31.1 to match the vendored MLX core (mlx-c v0.6.0 wraps core
v0.31.1; see packages/mlx/native/lib/.mlx_c_version). uv resolves it into an
ephemeral env; no project install is touched.

Determinism: a single `mx.random.seed(42)` at the top plus a fixed case order
makes every run byte-identical, so the committed goldens double as a check —
re-running this script must not change any file. Adding or reordering cases
changes subsequent random draws, so regenerate the whole directory when you do.

Each case writes two files into packages/mlx/test/goldens/ops/:
  <name>.safetensors  — keys in_0, in_1, ... and out_0 / out_1 / ... (or named
                        outputs like out_real / out_imag for rfft).
  <name>.json         — sidecar: {op, params, atol, rtol, inputs, outputs}. The
                        Dart test reads params/tolerances from here.

Float outputs are stored as float32; index/mask outputs (argmax, comparisons)
are cast to float32 too, so the Dart side compares everything through float32
(mlx-c's float16/bfloat16/complex element accessors are excluded from the
bindings). Integer index INPUTS keep int32; conditions keep bool.
"""

import json
import os

import mlx.core as mx

OUT_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "packages", "mlx", "test", "goldens", "ops"
)
OUT_DIR = os.path.normpath(OUT_DIR)

mx.random.seed(42)


def save_case(name, tensors, op, params, atol, rtol):
    """Save one golden case: a .safetensors and its .json sidecar."""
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


def f32(*shape):
    return mx.random.normal(shape).astype(mx.float32)


def uni(lo, hi, *shape):
    return (mx.random.uniform(shape=shape) * (hi - lo) + lo).astype(mx.float32)


TIGHT = (1e-5, 1e-5)
ACC = (1e-4, 1e-4)


def main():
    # --- elementwise binary (broadcasting) ---------------------------------
    a = f32(2, 3)
    b = f32(3)
    save_case("add", {"in_0": a, "in_1": b, "out_0": mx.add(a, b)}, "add", {}, *TIGHT)

    a = f32(2, 3)
    b = f32(3)
    save_case(
        "multiply",
        {"in_0": a, "in_1": b, "out_0": mx.multiply(a, b)},
        "multiply",
        {},
        *TIGHT,
    )

    a = f32(4, 5)
    b = f32(4, 5)
    save_case(
        "maximum",
        {"in_0": a, "in_1": b, "out_0": mx.maximum(a, b)},
        "maximum",
        {},
        *TIGHT,
    )

    # --- matmul (2-D and batched) ------------------------------------------
    a = f32(4, 5)
    b = f32(5, 6)
    save_case(
        "matmul_2d", {"in_0": a, "in_1": b, "out_0": mx.matmul(a, b)}, "matmul", {}, *ACC
    )

    a = f32(2, 3, 4)
    b = f32(2, 4, 5)
    save_case(
        "matmul_batched",
        {"in_0": a, "in_1": b, "out_0": mx.matmul(a, b)},
        "matmul",
        {},
        *ACC,
    )

    # --- unary elementwise -------------------------------------------------
    x = f32(3, 4)
    for op, fn in [
        ("square", mx.square),
        ("abs", mx.abs),
        ("exp", mx.exp),
        ("sigmoid", mx.sigmoid),
        ("tanh", mx.tanh),
        ("erf", mx.erf),
    ]:
        save_case(op, {"in_0": x, "out_0": fn(x)}, op, {}, *TIGHT)

    xpos = uni(0.1, 3.0, 3, 4)
    for op, fn in [("sqrt", mx.sqrt), ("log", mx.log)]:
        save_case(op, {"in_0": xpos, "out_0": fn(xpos)}, op, {}, *TIGHT)

    # --- clip --------------------------------------------------------------
    x = f32(4, 5)
    save_case(
        "clip",
        {"in_0": x, "out_0": mx.clip(x, -0.5, 0.5)},
        "clip",
        {"min": -0.5, "max": 0.5},
        *TIGHT,
    )

    # --- softmax / logSoftmax ----------------------------------------------
    x = f32(3, 8)
    save_case(
        "softmax",
        {"in_0": x, "out_0": mx.softmax(x, axis=-1)},
        "softmax",
        {"axis": -1},
        *TIGHT,
    )
    lsm = x - mx.logsumexp(x, axis=-1, keepdims=True)
    save_case(
        "logsoftmax", {"in_0": x, "out_0": lsm}, "logSoftmax", {"axis": -1}, *TIGHT
    )

    # --- reductions --------------------------------------------------------
    x = f32(4, 6)
    save_case(
        "reduce_sum",
        {"in_0": x, "out_0": mx.sum(x, axis=1, keepdims=True)},
        "sum",
        {"axes": [1], "keepDims": True},
        *ACC,
    )
    save_case(
        "reduce_mean",
        {"in_0": x, "out_0": mx.mean(x, axis=0, keepdims=False)},
        "mean",
        {"axes": [0], "keepDims": False},
        *ACC,
    )
    save_case(
        "reduce_max",
        {"in_0": x, "out_0": mx.max(x, axis=1, keepdims=False)},
        "max",
        {"axes": [1], "keepDims": False},
        *TIGHT,
    )
    # variance / std at ddof=0 AND ddof=1 (Parakeet needs ddof=1).
    for ddof in (0, 1):
        save_case(
            f"variance_ddof{ddof}",
            {"in_0": x, "out_0": mx.var(x, axis=1, keepdims=True, ddof=ddof)},
            "variance",
            {"axes": [1], "keepDims": True, "ddof": ddof},
            *ACC,
        )
        save_case(
            f"std_ddof{ddof}",
            {
                "in_0": x,
                "out_0": mx.sqrt(mx.var(x, axis=1, keepdims=True, ddof=ddof)),
            },
            "std",
            {"axes": [1], "keepDims": True, "ddof": ddof},
            *ACC,
        )

    # --- argmax / cumsum ---------------------------------------------------
    x = f32(4, 6)
    save_case(
        "argmax",
        {"in_0": x, "out_0": mx.argmax(x, axis=1).astype(mx.float32)},
        "argMax",
        {"axis": 1},
        *TIGHT,
    )
    save_case(
        "cumsum",
        {"in_0": x, "out_0": mx.cumsum(x, axis=1)},
        "cumsum",
        {"axis": 1},
        *ACC,
    )

    # --- take / takeAlong --------------------------------------------------
    x = f32(5, 4)
    idx = mx.array([0, 2, 4], dtype=mx.int32)
    save_case(
        "take",
        {"in_0": x, "in_1": idx, "out_0": mx.take(x, idx, axis=0)},
        "take",
        {"axis": 0},
        *TIGHT,
    )
    x = f32(3, 5)
    idx2 = mx.array([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [1, 1, 1, 1, 1]], dtype=mx.int32)
    save_case(
        "take_along",
        {"in_0": x, "in_1": idx2, "out_0": mx.take_along_axis(x, idx2, axis=1)},
        "takeAlong",
        {"axis": 1},
        *TIGHT,
    )

    # --- concatenate / stack / split --------------------------------------
    a = f32(2, 3)
    b = f32(2, 3)
    save_case(
        "concatenated",
        {"in_0": a, "in_1": b, "out_0": mx.concatenate([a, b], axis=0)},
        "concatenated",
        {"axis": 0},
        *TIGHT,
    )
    save_case(
        "stacked",
        {"in_0": a, "in_1": b, "out_0": mx.stack([a, b], axis=0)},
        "stacked",
        {"axis": 0},
        *TIGHT,
    )
    x = f32(6, 4)
    parts = mx.split(x, 3, axis=0)
    save_case(
        "split",
        {"in_0": x, "out_0": parts[0], "out_1": parts[1], "out_2": parts[2]},
        "split",
        {"parts": 3, "axis": 0},
        *TIGHT,
    )
    secs = mx.split(x, [1, 3], axis=0)
    save_case(
        "split_sections",
        {"in_0": x, "out_0": secs[0], "out_1": secs[1], "out_2": secs[2]},
        "splitSections",
        {"indices": [1, 3], "axis": 0},
        *TIGHT,
    )

    # --- padded ------------------------------------------------------------
    x = f32(2, 3)
    save_case(
        "padded",
        {"in_0": x, "out_0": mx.pad(x, [(1, 1), (0, 2)], constant_values=0.0)},
        "padded",
        {"low": [1, 0], "high": [1, 2], "value": 0.0},
        *TIGHT,
    )

    # --- which (where) -----------------------------------------------------
    x = f32(3, 4)
    y = f32(3, 4)
    cond = x > 0
    save_case(
        "which",
        {"in_0": cond, "in_1": x, "in_2": y, "out_0": mx.where(cond, x, y)},
        "which",
        {},
        *TIGHT,
    )

    # --- slice / sliceAxis -------------------------------------------------
    x = f32(4, 5)
    save_case(
        "slice",
        {"in_0": x, "out_0": x[1:3, 0:5:2]},
        "slice",
        {"begin": [1, 0], "end": [3, 5], "strides": [1, 2]},
        *TIGHT,
    )
    save_case(
        "slice_axis",
        {"in_0": x, "out_0": x[:, 1:4]},
        "sliceAxis",
        {"axis": 1, "begin": 1, "end": 4, "stride": 1},
        *TIGHT,
    )

    # --- as_strided: the exact STFT framing pattern ------------------------
    sig = f32(1000)
    n_frames = (1000 - 400) // 160 + 1  # = 4
    framed = mx.as_strided(sig, (n_frames, 400), (160, 1), 0)
    save_case(
        "as_strided_framing",
        {"in_0": sig, "out_0": framed},
        "asStrided",
        {"shape": [n_frames, 400], "strides": [160, 1], "offset": 0},
        *TIGHT,
    )

    # --- broadcast ---------------------------------------------------------
    x = f32(3)
    save_case(
        "broadcast",
        {"in_0": x, "out_0": mx.broadcast_to(x, (4, 3))},
        "broadcast",
        {"to": [4, 3]},
        *TIGHT,
    )

    # --- shape manipulation -------------------------------------------------
    x = f32(2, 3, 4)
    save_case(
        "transposed",
        {"in_0": x, "out_0": mx.transpose(x, (0, 2, 1))},
        "transposed",
        {"axes": [0, 2, 1]},
        *TIGHT,
    )
    save_case(
        "swapped_axes",
        {"in_0": x, "out_0": mx.swapaxes(x, 0, 1)},
        "swappedAxes",
        {"a": 0, "b": 1},
        *TIGHT,
    )
    save_case(
        "reshaped",
        {"in_0": x, "out_0": mx.reshape(x, (6, 4))},
        "reshaped",
        {"shape": [6, 4]},
        *TIGHT,
    )
    save_case(
        "expanded_dims",
        {"in_0": x, "out_0": mx.expand_dims(x, 1)},
        "expandedDimensions",
        {"axis": 1},
        *TIGHT,
    )
    xsq = f32(2, 1, 4)
    save_case(
        "squeezed",
        {"in_0": xsq, "out_0": mx.squeeze(xsq, 1)},
        "squeezed",
        {"axes": [1]},
        *TIGHT,
    )

    # --- rfft: real input, complex output split into real/imag -------------
    sig = f32(512)
    spec = mx.fft.rfft(sig)  # complex64, length 257
    save_case(
        "rfft",
        {"in_0": sig, "out_real": mx.real(spec), "out_imag": mx.imag(spec)},
        "rfft",
        {},
        2e-3,
        1e-4,
    )

    # --- scaled dot-product attention (no mask AND additive mask) ----------
    q = f32(1, 8, 16, 64)
    k = f32(1, 8, 16, 64)
    v = f32(1, 8, 16, 64)
    scale = 1.0 / 8.0
    save_case(
        "sdpa_nomask",
        {
            "in_0": q,
            "in_1": k,
            "in_2": v,
            "out_0": mx.fast.scaled_dot_product_attention(q, k, v, scale=scale),
        },
        "scaledDotProductAttention",
        {"scale": scale, "mask": False},
        *ACC,
    )
    mask = f32(1, 8, 16, 16)
    save_case(
        "sdpa_mask",
        {
            "in_0": q,
            "in_1": k,
            "in_2": v,
            "in_3": mask,
            "out_0": mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask=mask
            ),
        },
        "scaledDotProductAttention",
        {"scale": scale, "mask": True},
        *ACC,
    )

    # --- fast layer norm (with and without bias) ---------------------------
    x = f32(2, 10, 32)
    w = f32(32)
    bias = f32(32)
    eps = 1e-5
    save_case(
        "layernorm_bias",
        {
            "in_0": x,
            "in_1": w,
            "in_2": bias,
            "out_0": mx.fast.layer_norm(x, w, bias, eps),
        },
        "fastLayerNorm",
        {"eps": eps, "bias": True},
        *TIGHT,
    )
    save_case(
        "layernorm_nobias",
        {"in_0": x, "in_1": w, "out_0": mx.fast.layer_norm(x, w, None, eps)},
        "fastLayerNorm",
        {"eps": eps, "bias": False},
        *TIGHT,
    )

    # --- astype round-trip f32 -> bf16 -> f32 ------------------------------
    x = f32(4, 8)
    rt = x.astype(mx.bfloat16).astype(mx.float32)
    save_case("astype_bf16", {"in_0": x, "out_0": rt}, "asType", {}, 3e-2, 3e-2)

    # --- random.categorical with an explicit key ---------------------------
    # FIXED (non-random) logits + explicit key so this case is reproducible from
    # the key alone and does not disturb the global-RNG draw order of the cases
    # above. Verifies mlx-c's key derivation + categorical match Python MLX
    # exactly: mx.random.key(42) -> [0, 42]; sampling is int index output, stored
    # as int32 for the Dart side (categorical returns uint32). atol/rtol 0: the
    # sampled indices must match bit-for-bit.
    cat_logits = mx.array(
        [
            [2.0, 1.0, 0.1, -1.0, 0.5],
            [-1.0, 0.2, 3.0, 0.0, 1.5],
            [0.0, 0.0, 0.0, 5.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=mx.float32,
    )
    cat_key = mx.random.key(42)
    cat_out = mx.random.categorical(cat_logits, axis=-1, key=cat_key)
    save_case(
        "categorical_key",
        {
            "in_0": cat_logits,
            "in_key": cat_key.astype(mx.int32),
            "out_0": cat_out.astype(mx.int32),
        },
        "categorical",
        {"axis": -1, "seed": 42},
        0.0,
        0.0,
    )

    print(f"Wrote goldens to {OUT_DIR}")


if __name__ == "__main__":
    main()
