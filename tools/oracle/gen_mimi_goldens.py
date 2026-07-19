#!/usr/bin/env python3
"""Generate Mimi codec goldens + a scaled fixture from the python oracle.

Run:  uv run --python 3.12 --with mlx==0.31.1 --with 'mlx-audio==0.4.5' \
          --with requests tools/oracle/gen_mimi_goldens.py

The oracle is `mlx_audio.codec.models.mimi.modules` + `pocket_tts.mimi`
(mlx-audio 0.4.5), which the Dart port mirrors 1:1. A small seeded config
(dimension 64, n_filters 8, ratios [6,5,4], transformer d_model 64 / 2 layers /
4 heads / context 4) still exercises every module type.

Outputs (all under packages/mlx_audio/test):
  fixtures/mimi_fixture/model.safetensors  — full MimiAdapter weights (checkpoint
                                             names; strict-update binding target)
  fixtures/mimi_fixture/config.json        — scaled config (provenance)
  goldens/mimi/streamable_conv1d_*.{st,json}          — batch == step
  goldens/mimi/streamable_convtranspose1d_*.{st,json} — batch == step (overlap-add)
  goldens/mimi/projected_transformer.{st,json}        — 3 cached calls (context 4)
  goldens/mimi/decode_step.{st,json}                  — full 5-frame decodeStep

Determinism: fixed seeds + fixed case order => byte-identical re-runs.
"""

import json
import math
import os

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_audio.codec.models.mimi.modules.conv import (
    ConvTranspose1d,
    StreamableConv1d,
    StreamableConvTranspose1d,
)
from mlx_audio.codec.models.mimi.modules.seanet import (
    SeanetConfig,
    SeanetDecoder,
    SeanetEncoder,
)
from mlx_audio.codec.models.mimi.modules.transformer import (
    ProjectedTransformer,
    TransformerConfig,
)
from mlx_audio.tts.models.pocket_tts.mimi import DummyQuantizer, MimiAdapter

BASE = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "packages", "mlx_audio", "test")
)
GOLD = os.path.join(BASE, "goldens", "mimi")
FIX = os.path.join(BASE, "fixtures", "mimi_fixture")

ACC = (1e-4, 1e-4)


def f32(a):
    return a.astype(mx.float32)


def save_case(name, tensors, meta_extra, atol, rtol):
    os.makedirs(GOLD, exist_ok=True)
    evaled = {}
    for k, v in tensors.items():
        a = f32(v) if isinstance(v, mx.array) else mx.array(v)
        mx.eval(a)
        evaled[k] = a
    mx.save_safetensors(os.path.join(GOLD, name + ".safetensors"), evaled, {})
    meta = {
        "atol": atol,
        "rtol": rtol,
        "inputs": sorted(k for k in tensors if k.startswith("in_")),
        "outputs": sorted(k for k in tensors if k.startswith("out")),
        **meta_extra,
    }
    with open(os.path.join(GOLD, name + ".json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")


def randomize(module, scale=0.1):
    """Deterministically fill params with small finite values; keep norm/scale
    weights near 1 so the transformer stays numerically active."""
    from mlx.utils import tree_unflatten

    new = []
    for k, v in tree_flatten(module.parameters()):
        if k.endswith(".scale") or k.endswith("norm1.weight") or k.endswith("norm2.weight"):
            nv = mx.ones(v.shape) + mx.random.normal(v.shape) * 0.02
        elif k.endswith(".bias"):
            nv = mx.random.normal(v.shape) * 0.05
        else:
            nv = mx.random.normal(v.shape) * scale
        new.append((k, nv.astype(v.dtype)))
    module.update(tree_unflatten(new))

    # Mirror PocketTTS.load_weights: refresh every ConvTranspose1d's cached
    # `_expanded_weight` from the freshly-loaded `weight` (plain `update` does
    # not trigger the ConvTranspose1d.update override). The Dart port computes
    # the expanded weight at call time, so this is the matching behaviour.
    def _refresh(module_, name, value):
        if isinstance(module_, ConvTranspose1d) and name == "weight":
            module_.update_in_place()
        return True

    module.filter_and_map(_refresh)
    mx.eval(module.parameters())
    return dict(tree_flatten(module.parameters()))


def weights_dict(module):
    return dict(tree_flatten(module.parameters()))


# --------------------------------------------------------------------------
# 1. StreamableConv1d batch == step
# --------------------------------------------------------------------------
def gen_streamable_conv1d():
    for name, kw, xshape, chunk in [
        ("streamable_conv1d_stride1",
         dict(in_channels=4, out_channels=6, ksize=7, stride=1, dilation=1,
              groups=1, bias=True, causal=True, pad_mode="constant"),
         (1, 4, 9), 1),
        ("streamable_conv1d_stride2",
         dict(in_channels=4, out_channels=4, ksize=4, stride=2, dilation=1,
              groups=1, bias=False, causal=True, pad_mode="edge"),
         (1, 4, 10), 1),
    ]:
        m = StreamableConv1d(**kw)
        w = randomize(m)
        x = mx.random.normal(xshape).astype(mx.float32)

        m.reset_state()
        batch = m(x)
        mx.eval(batch)

        m.reset_state()
        outs = []
        for i in range(0, xshape[2], chunk):
            outs.append(m.step(x[..., i : i + chunk]))
        step = mx.concat(outs, axis=-1)
        mx.eval(step)
        assert step.shape == batch.shape, (name, step.shape, batch.shape)
        assert mx.allclose(step, batch, atol=1e-5).item(), name

        tensors = {"in_0": x, "out_0": batch, **w}
        save_case(name, tensors, {"op": "StreamableConv1d", "chunk": chunk, **kw}, *ACC)


# --------------------------------------------------------------------------
# 2. StreamableConvTranspose1d batch == step (overlap-add)
# --------------------------------------------------------------------------
def gen_streamable_convtranspose1d():
    for name, kw, xshape, chunk in [
        ("streamable_convtranspose1d_groups1",
         dict(in_channels=8, out_channels=4, ksize=6, stride=3, groups=1,
              bias=True, causal=True),
         (1, 8, 5), 1),
        ("streamable_convtranspose1d_depthwise",
         dict(in_channels=8, out_channels=8, ksize=4, stride=2, groups=8,
              bias=False, causal=True),
         (1, 8, 6), 1),
    ]:
        m = StreamableConvTranspose1d(**kw)
        w = randomize(m)
        x = mx.random.normal(xshape).astype(mx.float32)

        m.reset_state()
        batch = m(x)
        mx.eval(batch)

        m.reset_state()
        outs = []
        for i in range(0, xshape[2], chunk):
            outs.append(m.step(x[..., i : i + chunk]))
        step = mx.concat(outs, axis=-1)
        mx.eval(step)
        assert step.shape == batch.shape, (name, step.shape, batch.shape)
        assert mx.allclose(step, batch, atol=1e-5).item(), name

        tensors = {"in_0": x, "out_0": batch, **w}
        save_case(name, tensors,
                  {"op": "StreamableConvTranspose1d", "chunk": chunk, **kw}, *ACC)


# --------------------------------------------------------------------------
# Small transformer config shared by the transformer + adapter goldens.
# --------------------------------------------------------------------------
def small_transformer_cfg():
    return TransformerConfig(
        d_model=64, num_heads=4, num_layers=2, causal=True, norm_first=True,
        bias_ff=False, bias_attn=False, layer_scale=0.01,
        positional_embedding="rope", use_conv_block=False, cross_attention=False,
        conv_kernel_size=3, use_conv_bias=False, gating=False, norm="layer_norm",
        context=4, max_period=10000, max_seq_len=8192, kv_repeat=1,
        dim_feedforward=128, conv_layout=True,
    )


def small_seanet_cfg():
    return SeanetConfig(
        dimension=64, channels=1, causal=True, nfilters=8, nresidual_layers=1,
        ratios=[6, 5, 4], ksize=7, residual_ksize=3, last_ksize=3, dilation_base=2,
        pad_mode="constant", true_skip=True, compress=2,
    )


# --------------------------------------------------------------------------
# 3. ProjectedTransformer: 3 cached calls exercising the context-4 window.
# --------------------------------------------------------------------------
def gen_projected_transformer():
    cfg = small_transformer_cfg()
    pt = ProjectedTransformer(cfg, input_dim=64, output_dims=[64])
    w = randomize(pt)

    cache = pt.make_cache()
    tensors = {}
    for i, t in enumerate([2, 2, 2]):
        x = mx.random.normal((1, 64, t)).astype(mx.float32)  # conv_layout [B,C,T]
        out = pt(x, cache=cache)[0]
        mx.eval(out)
        tensors[f"in_{i}"] = x
        tensors[f"out_{i}"] = out
    tensors.update(w)
    save_case("projected_transformer", tensors,
              {"op": "ProjectedTransformer", "input_dim": 64,
               "output_dims": [64], "chunks": [2, 2, 2]}, *ACC)


# --------------------------------------------------------------------------
# 4. Full MimiAdapter fixture + 5-frame decodeStep golden.
# --------------------------------------------------------------------------
def gen_adapter_and_decode():
    seanet = small_seanet_cfg()
    tcfg = small_transformer_cfg()
    enc = SeanetEncoder(seanet)
    dec = SeanetDecoder(seanet)
    enc_t = ProjectedTransformer(tcfg, input_dim=64, output_dims=[64])
    dec_t = ProjectedTransformer(tcfg, input_dim=64, output_dims=[64])
    quant = DummyQuantizer(dimension=64, output_dimension=64)
    adapter = MimiAdapter(
        encoder=enc, decoder=dec, quantizer=quant,
        frame_rate=8.0, encoder_frame_rate=16.0, sample_rate=1920, channels=1,
        encoder_transformer=enc_t, decoder_transformer=dec_t,
    )
    weights = randomize(adapter)

    os.makedirs(FIX, exist_ok=True)
    mx.save_safetensors(os.path.join(FIX, "model.safetensors"),
                        {k: f32(v) for k, v in weights.items()}, {})
    config = {
        "sample_rate": 1920, "channels": 1, "frame_rate": 8.0,
        "encoder_frame_rate": 16.0,
        "seanet": {
            "dimension": 64, "channels": 1, "n_filters": 8, "n_residual_layers": 1,
            "ratios": [6, 5, 4], "kernel_size": 7, "residual_kernel_size": 3,
            "last_kernel_size": 3, "dilation_base": 2, "pad_mode": "constant",
            "compress": 2,
        },
        "transformer": {
            "d_model": 64, "input_dimension": 64, "output_dimensions": [64],
            "num_heads": 4, "num_layers": 2, "layer_scale": 0.01, "context": 4,
            "dim_feedforward": 128, "max_period": 10000.0,
        },
        "quantizer": {"dimension": 64, "output_dimension": 64},
    }
    with open(os.path.join(FIX, "config.json"), "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")

    # 5-frame streaming decodeStep sequence (latent [B, dimension, 1] per frame).
    adapter.reset_state()
    tensors = {}
    step_outs = []
    for i in range(5):
        latent = mx.random.normal((1, 64, 1)).astype(mx.float32)
        out = adapter.decode_step(latent)
        mx.eval(out)
        tensors[f"in_{i}"] = latent
        tensors[f"out_{i}"] = out
        step_outs.append(out)
    concat = mx.concat(step_outs, axis=-1)
    mx.eval(concat)
    tensors["out_concat"] = concat
    save_case("decode_step", tensors, {"op": "MimiAdapter.decodeStep", "frames": 5}, *ACC)


def main():
    mx.random.seed(0)
    gen_streamable_conv1d()
    gen_streamable_convtranspose1d()
    gen_projected_transformer()
    gen_adapter_and_decode()
    print("Mimi goldens + fixture written.")


if __name__ == "__main__":
    main()
