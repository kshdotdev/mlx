#!/usr/bin/env python3
"""Generate the committed synthetic Whisper fixture model + layer/decoder goldens.

Run:
  uv run --python 3.12 --with mlx==0.31.1 --with mlx-whisper==0.4.3 --with numpy \
      tools/oracle/gen_whisper_fixture.py

Oracle stack (pinned):
  - mlx-whisper == 0.4.3   (mlx_whisper.whisper.{Whisper,AudioEncoder,TextDecoder}
                            are the reference modules the Swift WhisperLayers/
                            WhisperModel and this Dart port both follow)
  - mlx         == 0.31.1  (matches the vendored MLX core wrapped by packages/mlx)
  - numpy                  (seeded input synthesis + the sinusoid reference)

Two artifacts are produced.

1. A COMMITTED tiny fixture at
   packages/mlx_audio/test/fixtures/whisper_fixture/ :
     - config.json  (OpenAI/mlx-whisper-style keys: n_mels/n_audio_state/... —
       exercises WhisperConfig's OpenAI fallback chain)
     - model.safetensors  (seeded weights in the mlx-whisper / OpenAI checkpoint
       layout: `encoder.blocks.N.attn.query.weight`, `mlp1`/`mlp2`, `attn_ln`,
       `cross_attn`, `decoder.token_embedding.weight`,
       `decoder.positional_embedding`, `encoder.ln_post`, `decoder.ln`, conv1/2,
       and `alignment_heads`). The ENCODER positional embedding is OMITTED (it is
       a fixed sinusoid mlx-whisper keeps as a non-parameter buffer), which forces
       WhisperModel.sanitize's sinusoid synthesis path.
   `WhisperModel.sanitize` (mlxWhisper branch) must drop `alignment_heads`, remap
   every block/conv/ln/embed key to the HF `model.*` names, and synthesise
   `model.encoder.embed_positions.weight`, then strict-update — so the fixture is
   the exercise of the mlx-whisper remap + synthesis path.

   Because the fixture keys ARE the exact keys mlx_whisper.whisper.Whisper stores
   (verified via tree_flatten), the goldens below load these SAME weights straight
   into mlx_whisper's module classes — no key translation, identical numerics.

2. Fixture-model goldens under packages/mlx_audio/test/goldens/whisper/ :
     - whisper_encoder          : AudioEncoder forward on a seeded [1, 120, 80]
                                  mel-like input -> [1, 60, 64]. (120 frames ->
                                  conv2 stride-2 -> 60 = n_audio_ctx, satisfying
                                  mlx-whisper's `x.shape[1:] == pos_emb.shape`
                                  assert; the Dart encoder adds the full [60, 64]
                                  synthesised sinusoid, so both match.)
     - whisper_decoder_prefill  : TextDecoder prefill logits on a fixed prompt +
                                  seeded cross-attn source xa -> [1, T, vocab].
     - whisper_decoder_greedy   : 5-step greedy continuation (argmax, no
                                  suppression) exercising the KV cache: the token
                                  ids + the per-step logits row used to pick each.
     - whisper_sinusoids        : the reference whisperSinusoids(30, 8) table,
                                  pinning the sin-first/cos-second formula.

n_audio_ctx note: the fixture sets n_audio_ctx=60 and n_text_ctx=24 (small). The
encoder golden feeds 120 frames so conv2's stride-2 downsampling lands on exactly
60 positions (mlx-whisper asserts equality, it does not slice); the Dart port
slices `embed_positions[0:seqLen]` and here seqLen==60, so the two are identical.

Determinism: fixed seeds + fixed construction/generation order make every run
byte-identical, so the committed fixture + goldens double as a regression check.
"""

import json
import os

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

import mlx_whisper.whisper as W

HERE = os.path.dirname(__file__)
PKG = os.path.normpath(os.path.join(HERE, "..", "..", "packages", "mlx_audio"))
GOLDENS = os.path.join(PKG, "test", "goldens", "whisper")
FIXTURE_DIR = os.path.join(PKG, "test", "fixtures", "whisper_fixture")
BADKEY_DIR = os.path.join(PKG, "test", "fixtures", "whisper_fixture_badkey")

# The single renamed key for the negative (strict-update) fixture. `ln_post` is
# renamed so the mlx-whisper remap yields `model.encoder.layer_norm.wght`
# (UNEXPECTED) while `...layer_norm.weight` goes MISSING — the strict-update error
# names both, pinpointing the corruption.
BADKEY_RENAME = ("encoder.ln_post.weight", "encoder.ln_post.wght")

# ------------------------------------------------------------------ fixture dims
N_MELS = 80
N_AUDIO_CTX = 60
N_AUDIO_STATE = 64
N_AUDIO_HEAD = 2
N_AUDIO_LAYER = 2
N_VOCAB = 120
N_TEXT_CTX = 24
N_TEXT_STATE = 64
N_TEXT_HEAD = 2
N_TEXT_LAYER = 2

ENCODER_FRAMES = 2 * N_AUDIO_CTX  # 120 -> conv2 stride-2 -> 60 == N_AUDIO_CTX
PROMPT = [1, 5, 10, 7]            # fixed decoder prompt (ids < N_VOCAB, pos < CTX)
GREEDY_STEPS = 5

CONFIG_JSON = {
    "n_mels": N_MELS,
    "n_audio_ctx": N_AUDIO_CTX,
    "n_audio_state": N_AUDIO_STATE,
    "n_audio_head": N_AUDIO_HEAD,
    "n_audio_layer": N_AUDIO_LAYER,
    "n_vocab": N_VOCAB,
    "n_text_ctx": N_TEXT_CTX,
    "n_text_state": N_TEXT_STATE,
    "n_text_head": N_TEXT_HEAD,
    "n_text_layer": N_TEXT_LAYER,
    "model_type": "whisper",
}


def whisper_sinusoids_np(length, channels, max_timescale=10000.0):
    """Independent numpy port of the Swift/Dart whisperSinusoids (sin first half,
    cos second half) — the same math as mlx_whisper.whisper.sinusoids."""
    assert channels % 2 == 0
    half = channels // 2
    log_inc = np.log(max_timescale) / max(half - 1, 1)
    out = np.zeros((length, channels), dtype=np.float32)
    for pos in range(length):
        for i in range(half):
            st = pos * np.exp(-log_inc * i)
            out[pos, i] = np.sin(st)
            out[pos, half + i] = np.cos(st)
    return out


def seed_params(module):
    """Seed sane random parameters into `module`; leave integer buffers (e.g.
    alignment_heads) untouched. Returns the flat dict actually loaded."""
    new = {}
    for k, v in tree_flatten(module.parameters()):
        if v.dtype not in (mx.float16, mx.float32, mx.bfloat16):
            continue  # int buffers such as alignment_heads: keep the default
        if k.endswith(".weight") and (
            "_ln" in k or k.endswith("ln.weight") or "layer_norm" in k
        ):
            val = 1.0 + mx.random.normal(v.shape) * 0.05
        elif k.endswith(".bias"):
            val = mx.random.normal(v.shape) * 0.02
        else:
            val = mx.random.normal(v.shape) * 0.1
        new[k] = val.astype(mx.float32)
    module.update(tree_unflatten(list(new.items())))
    return new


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


def main():
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    os.makedirs(BADKEY_DIR, exist_ok=True)

    dims = W.ModelDimensions(
        n_mels=N_MELS, n_audio_ctx=N_AUDIO_CTX, n_audio_state=N_AUDIO_STATE,
        n_audio_head=N_AUDIO_HEAD, n_audio_layer=N_AUDIO_LAYER, n_vocab=N_VOCAB,
        n_text_ctx=N_TEXT_CTX, n_text_state=N_TEXT_STATE, n_text_head=N_TEXT_HEAD,
        n_text_layer=N_TEXT_LAYER,
    )

    # --- build + seed the model (fixed order for determinism) ---
    mx.random.seed(0)
    model = W.Whisper(dims, dtype=mx.float32)
    seed_params(model)

    # --- write fixture model.safetensors (native mlx-whisper checkpoint keys) ---
    weights = {k: v.astype(mx.float32) if v.dtype != mx.int64 else v
               for k, v in tree_flatten(model.parameters())}
    assert "encoder.positional_embedding" not in weights, "enc pos-emb must be omitted"
    for a in weights.values():
        mx.eval(a)
    mx.save_safetensors(os.path.join(FIXTURE_DIR, "model.safetensors"),
                        {k: v for k, v in weights.items()}, {})
    with open(os.path.join(FIXTURE_DIR, "config.json"), "w") as f:
        json.dump(CONFIG_JSON, f, indent=2, sort_keys=True)
        f.write("\n")

    # --- negative-test fixture: identical key set, ONE key renamed ---
    bad_src, bad_dst = BADKEY_RENAME
    assert bad_src in weights, f"rename source {bad_src} missing from fixture keys"
    placeholders = {}
    for k in weights:
        name = bad_dst if k == bad_src else k
        # even-length placeholder so the sinusoid-synthesis (conv2.shape[0]) path
        # does not hit an odd-channel assert before the missing/unexpected gate.
        placeholders[name] = mx.zeros((2,), dtype=mx.float32)
    for a in placeholders.values():
        mx.eval(a)
    mx.save_safetensors(os.path.join(BADKEY_DIR, "model.safetensors"), placeholders, {})
    with open(os.path.join(BADKEY_DIR, "config.json"), "w") as f:
        json.dump(CONFIG_JSON, f, indent=2, sort_keys=True)
        f.write("\n")

    # --- 1) encoder golden: seeded [1, 120, 80] -> [1, 60, 64] ---
    mx.random.seed(1)
    mel = mx.random.normal((1, ENCODER_FRAMES, N_MELS)).astype(mx.float32)
    mx.eval(mel)
    enc_out = model.encoder(mel)
    mx.eval(enc_out)
    assert tuple(enc_out.shape) == (1, N_AUDIO_CTX, N_AUDIO_STATE)
    save_case(
        "whisper_encoder",
        {"in_0": mel, "out_0": enc_out},
        {"op": "WhisperEncoder", "frames": ENCODER_FRAMES},
        1e-4, 0.0,
    )

    # --- shared decoder inputs: seeded cross-attn source + fixed prompt ---
    mx.random.seed(2)
    xa = mx.random.normal((1, N_AUDIO_CTX, N_AUDIO_STATE)).astype(mx.float32)
    mx.eval(xa)
    prompt = mx.array([PROMPT], dtype=mx.int32)

    # --- 2) decoder prefill golden: full [1, T, vocab] logits ---
    prefill_logits, cache, _ = model.decoder(prompt, xa)
    mx.eval(prefill_logits)
    save_case(
        "whisper_decoder_prefill",
        {"in_xa": xa, "in_tokens": prompt, "out_0": prefill_logits},
        {"op": "WhisperDecoder.prefill", "prompt": PROMPT},
        1e-4, 0.0,
    )

    # --- 3) greedy continuation golden: token ids + per-step logits rows ---
    cur = prefill_logits[0, -1]
    tokens = []
    rows = []
    cache_g = cache
    for _ in range(GREEDY_STEPS):
        rows.append(cur)
        t = int(mx.argmax(cur).item())
        tokens.append(t)
        step_logits, cache_g, _ = model.decoder(
            mx.array([[t]], dtype=mx.int32), xa, cache_g
        )
        mx.eval(step_logits)
        cur = step_logits[0, -1]
    token_ids = mx.array(tokens, dtype=mx.int32)
    step_rows = mx.stack(rows, axis=0)  # [GREEDY_STEPS, vocab]
    mx.eval(token_ids, step_rows)
    save_case(
        "whisper_decoder_greedy",
        {
            "in_xa": xa,
            "in_tokens": prompt,
            "out_token_ids": token_ids,
            "out_step_logits": step_rows,
        },
        {"op": "WhisperDecoder.greedy", "prompt": PROMPT, "steps": GREEDY_STEPS},
        1e-4, 0.0,
    )

    # --- 4) sinusoid reference: whisperSinusoids(30, 8) ---
    sin_ref = whisper_sinusoids_np(30, 8)
    save_case(
        "whisper_sinusoids",
        {"out_0": mx.array(sin_ref)},
        {"op": "whisperSinusoids", "length": 30, "channels": 8},
        1e-6, 0.0,
    )

    def _v(pkg):
        try:
            import importlib.metadata as m
            return m.version(pkg)
        except Exception:
            return "unknown"

    provenance = {
        "generator": "tools/oracle/gen_whisper_fixture.py",
        "oracle_modules": "mlx_whisper.whisper.{Whisper,AudioEncoder,TextDecoder}",
        "versions": {
            "mlx": mx.__version__,
            "mlx-whisper": _v("mlx-whisper"),
            "numpy": np.__version__,
        },
        "fixture_key_convention": "mlx-whisper / OpenAI checkpoint names "
        "(encoder.blocks.N.attn.query, mlp1/mlp2, decoder.token_embedding, "
        "decoder.positional_embedding, encoder.ln_post, decoder.ln, alignment_heads); "
        "encoder positional embedding OMITTED to force sinusoid synthesis",
        "encoder_frames_note": "120 input frames -> conv2 stride-2 -> 60 == n_audio_ctx",
        "greedy_note": "argmax, no suppression; isolates KV-cache mechanics",
    }
    with open(os.path.join(GOLDENS, "_fixture_meta.json"), "w") as f:
        json.dump(provenance, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"Wrote fixture model to {FIXTURE_DIR} ({len(weights)} keys)")
    print(f"Wrote badkey fixture to {BADKEY_DIR}")
    print(f"Wrote fixture goldens to {GOLDENS}")
    print("greedy tokens:", tokens)
    print("mlx:", mx.__version__, "| mlx-whisper:", _v("mlx-whisper"))


if __name__ == "__main__":
    main()
