#!/usr/bin/env python3
"""Generate L2 nn-layer goldens for packages/mlx from python mlx.nn (the oracle).

Run:  uv run --python 3.12 --with mlx==0.31.1 tools/oracle/gen_layer_goldens.py

mlx is pinned to 0.31.1 to match the vendored MLX core (mlx-c v0.6.0 wraps core
v0.31.1; see packages/mlx/native/lib/.mlx_c_version). uv resolves it into an
ephemeral env; no project install is touched.

python mlx.nn is authoritative: its layer semantics (param names, gate order,
weight layouts) are exactly what MLX-converted checkpoints contain, so the Dart
layers must match it. Each case saves the layer's PARAMETERS under their python
mlx.nn names (weight, bias, Wx, Wh, running_mean, ...) plus in_0 / out_0, so the
Dart test can `Module.update(...)` those tensors and compare the forward pass.

Determinism: a single `mx.random.seed(42)` plus fixed case order makes every run
byte-identical, so the committed goldens double as a regression check —
re-running must not change any file. Adding/reordering cases shifts subsequent
random draws, so regenerate the whole directory when you change it.
"""

import json
import os

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

OUT_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "packages", "mlx", "test", "goldens", "layers"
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


TIGHT = (1e-5, 1e-5)
ACC = (1e-4, 1e-4)


def main():
    # --- Linear (±bias) : [2,7,16] -> [2,7,24] -----------------------------
    for bias in (True, False):
        lin = nn.Linear(16, 24, bias=bias)
        lin.weight = f32(24, 16)
        params = {"weight": lin.weight}
        if bias:
            lin.bias = f32(24)
            params["bias"] = lin.bias
        x = f32(2, 7, 16)
        save_case(
            f"linear_{'bias' if bias else 'nobias'}",
            {"in_0": x, **params, "out_0": lin(x)},
            "Linear",
            {"in_dims": 16, "out_dims": 24, "bias": bias},
            *ACC,
        )

    # --- Conv1d (channels-last NLC): weight [Cout, K, Cin/groups] -----------
    def conv1d_case(name, cin, cout, k, *, stride, padding, dilation, groups, length):
        c = nn.Conv1d(
            cin, cout, k, stride=stride, padding=padding, dilation=dilation,
            groups=groups, bias=True,
        )
        c.weight = f32(cout, k, cin // groups)
        c.bias = f32(cout)
        x = f32(2, length, cin)
        save_case(
            name,
            {"in_0": x, "weight": c.weight, "bias": c.bias, "out_0": c(x)},
            "Conv1d",
            {
                "in_channels": cin, "out_channels": cout, "kernel_size": k,
                "stride": stride, "padding": padding, "dilation": dilation,
                "groups": groups,
            },
            *ACC,
        )

    conv1d_case("conv1d_basic", 8, 16, 3, stride=1, padding=1, dilation=1, groups=1, length=20)
    conv1d_case("conv1d_strided", 8, 16, 3, stride=2, padding=1, dilation=1, groups=1, length=20)
    # depthwise, the conformer conv shape: K=9, C=32, groups=C.
    conv1d_case("conv1d_depthwise", 32, 32, 9, stride=1, padding=4, dilation=1, groups=32, length=50)
    conv1d_case("conv1d_pointwise", 16, 32, 1, stride=1, padding=0, dilation=1, groups=1, length=12)
    conv1d_case("conv1d_dilation", 8, 12, 3, stride=1, padding=2, dilation=2, groups=1, length=20)

    # --- Conv2d (channels-last NHWC): weight [Cout, KH, KW, Cin/groups] -----
    def conv2d_case(name, cin, cout, k, *, stride, padding, groups, h, w):
        c = nn.Conv2d(
            cin, cout, k, stride=stride, padding=padding, groups=groups, bias=True
        )
        kh, kw = (k, k) if isinstance(k, int) else k
        c.weight = f32(cout, kh, kw, cin // groups)
        c.bias = f32(cout)
        x = f32(1, h, w, cin)
        save_case(
            name,
            {"in_0": x, "weight": c.weight, "bias": c.bias, "out_0": c(x)},
            "Conv2d",
            {
                "in_channels": cin, "out_channels": cout, "kernel_size": k,
                "stride": stride, "padding": padding, "groups": groups,
            },
            *ACC,
        )

    # Subsampling family: stride-2 3x3 over a 64x64 single-channel map.
    conv2d_case("conv2d_subsample", 1, 8, 3, stride=2, padding=1, groups=1, h=64, w=64)
    # Depthwise (groups == Cin).
    conv2d_case("conv2d_depthwise", 4, 4, 3, stride=1, padding=1, groups=4, h=16, w=16)

    # --- LayerNorm (±bias) : [2,10,32] -------------------------------------
    for bias in (True, False):
        ln = nn.LayerNorm(32, affine=True, bias=bias)
        ln.weight = f32(32)
        params = {"weight": ln.weight}
        if bias:
            ln.bias = f32(32)
            params["bias"] = ln.bias
        x = f32(2, 10, 32)
        save_case(
            f"layernorm_{'bias' if bias else 'nobias'}",
            {"in_0": x, **params, "out_0": ln(x)},
            "LayerNorm",
            {"dims": 32, "eps": 1e-5, "bias": bias},
            *TIGHT,
        )

    # --- BatchNorm inference : [2,10,32] with random running stats ----------
    bn = nn.BatchNorm(32, affine=True)
    bn.eval()  # inference: use running_mean / running_var, not batch stats.
    bn.weight = f32(32)
    bn.bias = f32(32)
    bn.running_mean = f32(32)
    bn.running_var = mx.abs(f32(32)) + 0.5  # strictly positive
    x = f32(2, 10, 32)
    save_case(
        "batchnorm_infer",
        {
            "in_0": x,
            "weight": bn.weight, "bias": bn.bias,
            "running_mean": bn.running_mean, "running_var": bn.running_var,
            "out_0": bn(x),
        },
        "BatchNorm",
        {"num_features": 32, "eps": 1e-5},
        *TIGHT,
    )

    # --- Embedding lookup : idx [B=2,T=7] from vocab 50, dims 16 ------------
    emb = nn.Embedding(50, 16)
    emb.weight = f32(50, 16)
    idx = mx.array([[0, 2, 49, 7, 7, 1, 30], [5, 5, 0, 12, 49, 3, 8]], dtype=mx.int32)
    save_case(
        "embedding_lookup",
        {"in_0": idx, "weight": emb.weight, "out_0": emb(idx)},
        "Embedding",
        {"num_embeddings": 50, "dims": 16},
        *TIGHT,
    )

    # --- LSTM : [1,5,16] -> H=32, full sequence + final (h, c) -------------
    lstm = nn.LSTM(16, 32, bias=True)
    lstm.Wx = f32(4 * 32, 16)
    lstm.Wh = f32(4 * 32, 32)
    lstm.bias = f32(4 * 32)
    x = f32(1, 5, 16)
    all_hidden, all_cell = lstm(x)
    save_case(
        "lstm_seq",
        {
            "in_0": x,
            "Wx": lstm.Wx, "Wh": lstm.Wh, "bias": lstm.bias,
            "out_0": all_hidden,             # hidden sequence [1,5,32]
            "out_h": all_hidden[:, -1, :],   # final hidden [1,32]
            "out_c": all_cell[:, -1, :],     # final cell   [1,32]
        },
        "LSTM",
        {"input_dims": 16, "hidden_dims": 32, "bias": True, "step_check": True},
        *ACC,
    )

    # --- activations : grid with negatives, zero, and large values ---------
    grid = mx.array(
        [-1000.0, -10, -3, -1, -0.5, -0.1, 0, 0.1, 0.5, 1, 3, 10, 1000],
        dtype=mx.float32,
    )
    for op, fn in [("relu", nn.relu), ("silu", nn.silu), ("gelu", nn.gelu)]:
        save_case(op, {"in_0": grid, "out_0": fn(grid)}, op, {}, *TIGHT)

    # --- weight-loading integration : nested + list child + optional bias --
    class Block(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.lin1 = nn.Linear(d, h, bias=True)
            self.lin2 = nn.Linear(h, d, bias=False)  # optional-bias: absent

        def __call__(self, x):
            return self.lin2(nn.relu(self.lin1(x)))

    class Net(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.blocks = [Block(d, h), Block(d, h)]  # list child

        def __call__(self, x):
            x = self.norm(x)
            for b in self.blocks:
                x = b(x)
            return x

    net = Net(8, 16)
    ckpt = dict(tree_flatten(net.parameters()))  # python-mlx flat dotted names
    x = f32(4, 8)
    y = net(x)
    save_case(
        "model_tiny",
        {"in_0": x, "out_0": y, **ckpt},
        "Module",
        {"checkpoint_keys": sorted(ckpt.keys())},
        *ACC,
    )

    print(f"Wrote layer goldens to {OUT_DIR}")


if __name__ == "__main__":
    main()
