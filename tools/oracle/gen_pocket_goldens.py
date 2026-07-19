#!/usr/bin/env python3
"""Generate PocketTTS fixture + goldens from the python oracle.

Run:
    uv run --python 3.12 --with mlx==0.31.1 --with 'mlx-audio==0.4.5' \
        --with tokenizers --with huggingface_hub \
        tools/oracle/gen_pocket_goldens.py

Produces (all under packages/mlx_audio/test):
  fixtures/pocket_fixture/{config.json, model.safetensors, embeddings/fixturevoice.safetensors}
  goldens/pocket_tts/{tokenizer_ids.json,
                      backbone_forward.{safetensors,json},
                      flow_net_forward.{safetensors,json},
                      flow_step.{safetensors,json},
                      fixture_generate.{safetensors,json},
                      real_generate.{safetensors,json}   (real checkpoint),
                      _meta.json}

The fixture model is a scaled-down PocketTTS built from the PYTHON oracle
classes (a stub tokenizer lets `Model` construct with n_bins=100). All fixture
goldens reference the ONE committed fixture `model.safetensors`. The real
golden loads `.cache/models/pocket-tts` and runs a seeded `generate`.

Determinism: `mx.random.seed(0)` once up front seeds the weights; the RNG-
sensitive goldens (flow_step, fixture_generate, real_generate) re-seed with a
fixed seed immediately before the sampled op, so the Dart tests can reproduce
the exact draw order.
"""
import importlib.metadata
import json
import os

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

BASE = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "packages", "mlx_audio", "test")
)
GOLD = os.path.join(BASE, "goldens", "pocket_tts")
FIX = os.path.join(BASE, "fixtures", "pocket_fixture")
TOK_FIX = os.path.join(BASE, "fixtures", "pocket_tokenizer", "tokenizer.json")
REAL_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", ".cache", "models", "pocket-tts")
)

ACC = (1e-4, 1e-4)  # (atol, rtol) for module goldens
WAVE_ACC = (1e-3, 1e-4)

FIXTURE_TOKENS = [5, 12, 7, 3, 99, 1]
SEED_FLOW_STEP = 1234
SEED_FIXTURE_GEN = 42
SEED_REAL = 1234
REAL_TEXT = "Hello, this is a test of the PocketTTS model."
REAL_VOICE = "alba"
REAL_TEMP = 0.7

os.makedirs(GOLD, exist_ok=True)
os.makedirs(FIX, exist_ok=True)
os.makedirs(os.path.join(FIX, "embeddings"), exist_ok=True)


def f32(a):
    return a.astype(mx.float32)


def save_case(name, tensors, meta_extra, atol, rtol):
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
    print(f"  wrote golden {name}")


# --------------------------------------------------------------------------
# Fixture model (scaled-down PocketTTS via the oracle classes).
# --------------------------------------------------------------------------
FIXTURE_CONFIG = {
    "model_type": "pocket_tts",
    "flow_lm": {
        "dtype": "float32",
        "flow": {"dim": 64, "depth": 2},
        "transformer": {
            "hidden_scale": 4,
            "max_period": 10000,
            "d_model": 128,
            "num_heads": 4,
            "num_layers": 2,
        },
        "lookup_table": {
            "dim": 128,
            "n_bins": 100,
            "tokenizer": "sentencepiece",
            "tokenizer_path": "dummy",
        },
        "weights_path": None,
    },
    "mimi": {
        "dtype": "float32",
        "sample_rate": 1920,
        "channels": 1,
        "frame_rate": 8.0,
        "seanet": {
            "dimension": 64,
            "channels": 1,
            "n_filters": 8,
            "n_residual_layers": 1,
            "ratios": [6, 5, 4],
            "kernel_size": 7,
            "residual_kernel_size": 3,
            "last_kernel_size": 3,
            "dilation_base": 2,
            "pad_mode": "constant",
            "compress": 2,
        },
        "transformer": {
            "d_model": 64,
            "input_dimension": 64,
            "output_dimensions": [64],
            "num_heads": 4,
            "num_layers": 2,
            "layer_scale": 0.01,
            "context": 4,
            "dim_feedforward": 128,
            "max_period": 10000.0,
        },
        "quantizer": {"dimension": 32, "output_dimension": 64},
        "weights_path": None,
    },
    "weights_path": None,
    "weights_path_without_voice_cloning": None,
    "model_path": None,
}


def randomize(module, scale=0.1):
    new = []
    for k, v in tree_flatten(module.parameters()):
        if k.endswith(".freqs"):
            nv = v  # keep the computed frequency buffer
        elif (
            k.endswith(".alpha")
            or k.endswith(".scale")
            or k.endswith("norm1.weight")
            or k.endswith("norm2.weight")
            or k.endswith("in_ln.weight")
            or k.endswith("out_norm.weight")
            or k.endswith("emb_std")
        ):
            nv = mx.ones(v.shape) + mx.random.normal(v.shape) * 0.02
        elif k.endswith(".bias") or k.endswith("emb_mean"):
            nv = mx.random.normal(v.shape) * 0.05
        else:
            nv = mx.random.normal(v.shape) * scale
        new.append((k, nv.astype(v.dtype)))
    module.update(tree_unflatten(new))

    # Refresh ConvTranspose1d cached weight (python `update_in_place`).
    from mlx_audio.codec.models.mimi.modules.conv import ConvTranspose1d

    def _refresh(m, name, value):
        if isinstance(m, ConvTranspose1d) and name == "weight":
            m.update_in_place()
        return True

    module.filter_and_map(_refresh)
    mx.eval(module.parameters())
    return dict(tree_flatten(module.parameters()))


def build_fixture_model():
    # Stub the sentencepiece tokenizer so Model can construct with n_bins=100.
    import mlx_audio.tts.models.pocket_tts.conditioners as condmod

    class _StubTok:
        def __init__(self, n_bins, tokenizer_path):
            self.n_bins = n_bins

        def __call__(self, text):
            return condmod.TokenizedText(mx.array([[0]], dtype=mx.int32))

        def decode(self, ids):
            return ""

    _orig_tok = condmod.SentencePieceTokenizer
    condmod.SentencePieceTokenizer = _StubTok

    from mlx_audio.tts.models.pocket_tts.pocket_tts import Model

    model = Model(FIXTURE_CONFIG)
    # Restore the real tokenizer so the real-checkpoint model constructs it.
    condmod.SentencePieceTokenizer = _orig_tok
    weights = randomize(model)
    # Save fixture weights + config.
    mx.save_safetensors(
        os.path.join(FIX, "model.safetensors"),
        {k: f32(v) for k, v in weights.items()},
        {},
    )
    with open(os.path.join(FIX, "config.json"), "w") as f:
        json.dump(FIXTURE_CONFIG, f, indent=2, sort_keys=True)
        f.write("\n")
    # Fixture voice embedding [1, 5, 128].
    voice = mx.random.normal((1, 5, 128)).astype(mx.float32)
    mx.eval(voice)
    mx.save_safetensors(
        os.path.join(FIX, "embeddings", "fixturevoice.safetensors"),
        {"audio_prompt": voice},
        {},
    )
    print("  wrote fixture model + config + voice")
    return model, voice


# --------------------------------------------------------------------------
# (a) Tokenizer ids from HF `tokenizers` on the committed tokenizer.json.
# --------------------------------------------------------------------------
def gen_tokenizer_ids():
    """Tokenizer golden.

    AUTHORITY = sentencepiece (the model's real tokenizer, i.e. what the python
    oracle uses via `conditioner.tokenizer.sp`). The brief suggested validating
    against HF `tokenizers` on tokenizer.json, but `tokenizers` demonstrably
    diverges from the model's `sentencepiece` on byte-fallback / newline /
    consecutive-space cases (it emits unk=0 where sentencepiece emits `<0xXX>`
    byte tokens or a newline piece). The Dart/Swift port reproduces
    sentencepiece (byte fallback), which is the model's ground truth. We store
    both id lists and mark divergences; the `ids` field is the sentencepiece
    authority the Dart test asserts against.
    """
    import sentencepiece
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    hf = Tokenizer.from_file(TOK_FIX)
    sp_path = hf_hub_download(
        repo_id="kyutai/pocket-tts-without-voice-cloning",
        filename="tokenizer.model",
        revision="d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3",
    )
    sp = sentencepiece.SentencePieceProcessor(sp_path)

    cases = {
        "ascii": "Hello, this is a test of the PocketTTS model.",
        "unicode_accents": "Café déjà vu — naïve façade.",
        "byte_fallback": "emoji 😀 and 漢字 mix",
        "prepared_prompt": prepared_text("Hi there."),
        "sentence_end_tokens": ".!...?",
        "digits": "Order 66 at 3:30pm.",
        "whitespace": "  spaced   out \n text  ",
    }
    out_cases = {}
    diverged = []
    for name, text in cases.items():
        sp_ids = sp.encode(text, out_type=int)
        hf_ids = hf.encode(text, add_special_tokens=False).ids
        out_cases[name] = {
            "text": text,
            "ids": sp_ids,  # AUTHORITY (sentencepiece == oracle)
            "tokenizers_ids": hf_ids,
        }
        if sp_ids != hf_ids:
            diverged.append(name)

    out = {
        "authority": "sentencepiece (kyutai tokenizer.model) == oracle",
        "note": "Dart matches sentencepiece; HF tokenizers diverges on: "
        + ", ".join(diverged),
        "cases": out_cases,
        "tokenizers_divergences": diverged,
    }
    with open(os.path.join(GOLD, "tokenizer_ids.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    print(f"  wrote golden tokenizer_ids ({len(cases)} cases); "
          f"tokenizers diverges on: {diverged}")


# --------------------------------------------------------------------------
# (a2) prepare_text_prompt + split_into_best_sentences on a preparation-
# transforming multi-sentence text (fast text-path golden; no RNG).
# --------------------------------------------------------------------------
PREPARE_SPLIT_TEXT = (
    "the ancient clockmaker carefully repaired the broken golden watch in his "
    "crowded little workshop beside the river. every single morning he opened "
    "the creaking wooden door and warmly greeted the curious young children "
    "who gathered outside to quietly watch him work"
)


def gen_prepare_split():
    """Golden for the generate() text path (capitalize + append '.' + split).

    The fixture model cannot host a real tokenizer (n_bins=100 vs 4000-vocab),
    so the fixture-model audio path is covered by real_generate + the e2e
    round-trip; this deterministic text-path golden covers the preparation +
    multi-chunk split in the fast suite. Uses the model's real sentencepiece
    tokenizer (the oracle authority; the committed tokenizer.json agrees on
    this ASCII text)."""
    import sentencepiece
    from huggingface_hub import hf_hub_download

    import mlx.core as _mx
    from mlx_audio.tts.models.pocket_tts.conditioners import TokenizedText
    from mlx_audio.tts.models.pocket_tts.pocket_tts import (
        prepare_text_prompt,
        split_into_best_sentences,
    )

    sp_path = hf_hub_download(
        repo_id="kyutai/pocket-tts-without-voice-cloning",
        filename="tokenizer.model",
        revision="d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3",
    )
    sp = sentencepiece.SentencePieceProcessor(sp_path)

    class _Tok:
        def __call__(self, text):
            return TokenizedText(_mx.array([sp.encode(text, out_type=int)],
                                           dtype=_mx.int32))

        def decode(self, ids):
            return sp.decode(ids)

    prepared, guess = prepare_text_prompt(PREPARE_SPLIT_TEXT)
    chunks = split_into_best_sentences(_Tok(), PREPARE_SPLIT_TEXT)
    out = {
        "op": "prepare_text_prompt + split_into_best_sentences",
        "authority": "python oracle (mlx_audio.tts.models.pocket_tts) + "
        "kyutai sentencepiece",
        "note": (
            "Fast text-path golden for a preparation-transforming multi-sentence "
            "input: the first char is capitalized (the -> The), a terminal '.' is "
            "appended (work -> work.), and the body splits into TWO chunks. The "
            "committed tokenizer.json agrees with sentencepiece on this ASCII text."
        ),
        "text": PREPARE_SPLIT_TEXT,
        "prepared": prepared,
        "frames_after_eos_guess": guess,
        "num_words": len(prepared.split()),
        "num_chunks": len(chunks),
        "chunks": chunks,
    }
    with open(os.path.join(GOLD, "prepare_split.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"  wrote golden prepare_split ({len(chunks)} chunks)")


def prepared_text(text):
    """Replicate the oracle `prepare_text_prompt` (for the golden text only)."""
    text = text.strip().replace("\n", " ").replace("\r", " ").replace("  ", " ")
    n = len(text.split())
    if not text[0].isupper():
        text = text[0].upper() + text[1:]
    if text[-1].isalnum():
        text = text + "."
    if len(text.split()) < 5:
        text = " " * 8 + text
    return text


# --------------------------------------------------------------------------
# (b) Backbone forward with cache over 3 streaming calls.
# --------------------------------------------------------------------------
def gen_backbone(model):
    mx.random.seed(7)
    tr = model.flow_lm.transformer
    cache = tr.make_cache()
    ins = [
        mx.random.normal((1, 4, 128)),
        mx.random.normal((1, 3, 128)),
        mx.random.normal((1, 2, 128)),
    ]
    tensors = {}
    for i, x in enumerate(ins):
        out = tr(x, cache)
        tensors[f"in_{i}"] = x
        tensors[f"out_{i}"] = out
    save_case(
        "backbone_forward",
        tensors,
        {"op": "PocketStreamingTransformer", "calls": 3},
        *ACC,
    )


# --------------------------------------------------------------------------
# (c) SimpleMLPAdaLN forward at fixed (cond, s, t, x).
# --------------------------------------------------------------------------
def gen_flow_net(model):
    mx.random.seed(11)
    fn = model.flow_lm.flow_net
    c = mx.random.normal((1, 128))
    s = mx.zeros((1, 1))
    t = mx.ones((1, 1))
    x = mx.random.normal((1, 32))
    out = fn(c, s, t, x)
    save_case(
        "flow_net_forward",
        {"in_c": c, "in_s": s, "in_t": t, "in_x": x, "out_0": out},
        {"op": "SimpleMLPAdaLN"},
        *ACC,
    )


# --------------------------------------------------------------------------
# (d) One full FlowLM step with SEEDED noise.
# --------------------------------------------------------------------------
def gen_flow_step(model):
    fl = model.flow_lm
    ldim = fl.ldim
    dim = fl.dim
    mx.random.seed(99)
    sequence = mx.full((1, 1, ldim), float("nan"), dtype=mx.float32)
    text_embeddings = mx.random.normal((1, 3, dim)).astype(mx.float32)
    mx.eval(sequence, text_embeddings)

    cache = fl.make_cache()
    mx.random.seed(SEED_FLOW_STEP)  # seed immediately before the sampled step
    next_latent, is_eos = fl(
        sequence=sequence,
        text_embeddings=text_embeddings,
        cache=cache,
        lsd_decode_steps=1,
        temp=REAL_TEMP,
        noise_clamp=None,
        eos_threshold=-4.0,
    )
    save_case(
        "flow_step",
        {
            "in_sequence": sequence,
            "in_text_embeddings": text_embeddings,
            "out_latent": next_latent,
            "out_iseos": is_eos.astype(mx.int32),
        },
        {"op": "FlowLMModel.__call__", "seed": SEED_FLOW_STEP,
         "temp": REAL_TEMP, "lsd_decode_steps": 1, "eos_threshold": -4.0},
        *ACC,
    )


# --------------------------------------------------------------------------
# (e) Fixture end-to-end: seeded 6-frame generate (manual loop, no EOS break).
# --------------------------------------------------------------------------
def run_manual_generate(model, voice_emb, tokens, num_frames, seed):
    mx.random.seed(seed)
    emb = voice_emb.astype(mx.float32)
    state = model.init_state()
    model._run_flow_lm_and_increment_step(state, audio_conditioning=emb)  # draw 0
    model._slice_flow_cache(state, emb.shape[1])

    prompt_num_frames = model._get_flow_cache_num_frames(state)
    model._slice_flow_cache(state, prompt_num_frames)
    model.mimi.reset_state()

    tok = mx.array([tokens], dtype=mx.int32)
    model._run_flow_lm_and_increment_step(state, text_tokens=tok)  # draw 1

    backbone_input = mx.full((1, 1, model.flow_lm.ldim), float("nan"), dtype=mx.float32)
    latents = []
    waves = []
    for _ in range(num_frames):
        next_latent, _is_eos = model._run_flow_lm_and_increment_step(
            state, backbone_input_latents=backbone_input
        )
        latents.append(next_latent[0, 0])  # [ldim]
        decoding_input = next_latent * model.flow_lm.emb_std + model.flow_lm.emb_mean
        quantized = model.mimi.quantizer(decoding_input.transpose(0, 2, 1))
        audio = model.mimi.decode_step(quantized)
        waves.append(audio[0, 0])  # [samples]
        backbone_input = next_latent
    latents_arr = mx.stack(latents, axis=0)  # [num_frames, ldim]
    wave_arr = mx.concatenate(waves, axis=0)
    mx.eval(latents_arr, wave_arr)
    return latents_arr, wave_arr


def gen_fixture_generate(model, voice):
    latents, wave = run_manual_generate(
        model, voice, FIXTURE_TOKENS, 6, SEED_FIXTURE_GEN
    )
    save_case(
        "fixture_generate",
        {"out_latents": latents, "out_waveform": wave},
        {
            "op": "PocketTTSModel.generate(fixture)",
            "seed": SEED_FIXTURE_GEN,
            "tokens": FIXTURE_TOKENS,
            "num_frames": 6,
            "atol_waveform": WAVE_ACC[0],
        },
        *ACC,
    )


# --------------------------------------------------------------------------
# real_generate: seeded generate on the real checkpoint.
# --------------------------------------------------------------------------
def gen_real_generate():
    if not os.path.exists(os.path.join(REAL_DIR, "model.safetensors")):
        print("  SKIP real_generate: .cache/models/pocket-tts not found")
        return

    import mlx_audio.tts.models.pocket_tts.conditioners as condmod

    # Point the tokenizer at the committed tokenizer.json's sibling
    # tokenizer.model? The real config uses sentencepiece; load it from the
    # kyutai repo (same as the oracle default).
    from mlx_audio.tts.models.pocket_tts.config import ModelConfig
    from mlx_audio.tts.models.pocket_tts.pocket_tts import Model

    with open(os.path.join(REAL_DIR, "config.json")) as f:
        cfg = ModelConfig.from_dict(json.load(f))
    model = Model(cfg)
    weights = mx.load(os.path.join(REAL_DIR, "model.safetensors"))
    model.load_weights(list(weights.items()), strict=True)
    # Compute in fp32 to mirror the Dart port (bf16 checkpoint -> fp32).
    model.update(
        tree_unflatten(
            [(k, f32(v)) for k, v in tree_flatten(model.parameters())]
        )
    )
    from mlx_audio.codec.models.mimi.modules.conv import ConvTranspose1d

    def _refresh(m, name, value):
        if isinstance(m, ConvTranspose1d) and name == "weight":
            m.update_in_place()
        return True

    model.filter_and_map(_refresh)
    mx.eval(model.parameters())

    # Load the alba embedding from the committed model dir (same file the Dart
    # port reads), and prime with it directly for a byte-identical prompt.
    emb = mx.load(os.path.join(REAL_DIR, "embeddings", f"{REAL_VOICE}.safetensors"))[
        "audio_prompt"
    ].astype(mx.float32)

    # Record the tokenizer split + tokens the oracle actually uses.
    from mlx_audio.tts.models.pocket_tts.pocket_tts import (
        prepare_text_prompt,
        split_into_best_sentences,
    )

    chunks = split_into_best_sentences(model.flow_lm.conditioner.tokenizer, REAL_TEXT)
    chunk_tokens = [
        model.flow_lm.conditioner.prepare(c).tokens[0].tolist() for c in chunks
    ]

    model.temp = REAL_TEMP

    mx.random.seed(SEED_REAL)
    state = model.init_state()
    model._run_flow_lm_and_increment_step(state, audio_conditioning=emb)
    model._slice_flow_cache(state, emb.shape[1])
    audio = model.generate_audio(model_state=state, text_to_generate=REAL_TEXT)
    mx.eval(audio)

    # Also capture the raw latent sequence for first-divergence diagnosis by
    # re-running deterministically with the same seed and collecting latents.
    latents = collect_real_latents(model, emb)

    import math

    rms = float(mx.sqrt(mx.mean(audio * audio)).item())
    save_case(
        "real_generate",
        {"out_waveform": audio, "out_latents": latents},
        {
            "op": "PocketTTSModel.generate(real)",
            "seed": SEED_REAL,
            "text": REAL_TEXT,
            "voice": REAL_VOICE,
            "temp": REAL_TEMP,
            "chunks": chunks,
            "chunk_tokens": chunk_tokens,
            "samples": int(audio.shape[0]),
            "duration_sec": int(audio.shape[0]) / cfg.mimi.sample_rate,
            "rms": rms,
            "atol_waveform": WAVE_ACC[0],
        },
        *ACC,
    )
    print(f"  real_generate: {int(audio.shape[0])} samples, rms={rms:.5f}")


def collect_real_latents(model, emb):
    """Re-run generate deterministically, collecting the raw latent sequence."""
    mx.random.seed(SEED_REAL)
    state = model.init_state()
    model._run_flow_lm_and_increment_step(state, audio_conditioning=emb)
    model._slice_flow_cache(state, emb.shape[1])

    prompt_num_frames = model._get_flow_cache_num_frames(state)
    from mlx_audio.tts.models.pocket_tts.pocket_tts import (
        prepare_text_prompt,
        split_into_best_sentences,
    )

    chunks = split_into_best_sentences(model.flow_lm.conditioner.tokenizer, REAL_TEXT)
    latents = []
    frames_after_eos = None
    for chunk in chunks:
        model._slice_flow_cache(state, prompt_num_frames)
        _, guess = prepare_text_prompt(chunk)
        if frames_after_eos is None:
            frames_after_eos = guess + 2
        model.mimi.reset_state()
        gen_len_sec = len(chunk.split()) * 1 + 2.0
        max_gen_len = int(gen_len_sec * model.mimi.frame_rate)
        prepared = model.flow_lm.conditioner.prepare(chunk)
        model._run_flow_lm_and_increment_step(state, text_tokens=prepared.tokens)
        backbone_input = mx.full(
            (1, 1, model.flow_lm.ldim), float("nan"), dtype=mx.float32
        )
        eos_step = None
        for step in range(max_gen_len):
            next_latent, is_eos = model._run_flow_lm_and_increment_step(
                state, backbone_input_latents=backbone_input
            )
            if bool(is_eos.item()) and eos_step is None:
                eos_step = step
            if eos_step is not None and step >= eos_step + frames_after_eos:
                break
            latents.append(next_latent[0, 0])
            backbone_input = next_latent
    arr = mx.stack(latents, axis=0) if latents else mx.zeros((0, model.flow_lm.ldim))
    mx.eval(arr)
    return arr


def _v(pkg):
    try:
        return importlib.metadata.version(pkg)
    except Exception:  # noqa
        return "unknown"


def write_provenance():
    provenance = {
        "generator": "tools/oracle/gen_pocket_goldens.py",
        "oracle": "mlx_audio.tts.models.pocket_tts",
        "versions": {
            "mlx": mx.__version__,
            "mlx-audio": _v("mlx-audio"),
            "tokenizers": _v("tokenizers"),
        },
        "real_repo": "mlx-community/pocket-tts",
        "voice_repo": "kyutai/pocket-tts-without-voice-cloning@d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3",
        "notes": (
            "Fixture built from the oracle classes with a stub tokenizer. "
            "_expand_flow_cache omitted in the Dart port (numerically inert). "
            "split_into_best_sentences drops the first id of encode('.!...?') "
            "(python behaviour). Weights are bf16 in the checkpoint; both oracle "
            "and Dart compute in fp32."
        ),
    }
    with open(os.path.join(GOLD, "_meta.json"), "w") as f:
        json.dump(provenance, f, indent=2, sort_keys=True)
        f.write("\n")


def main():
    mx.random.seed(0)
    print("Building fixture model ...")
    model, voice = build_fixture_model()
    print("Tokenizer ids ...")
    gen_tokenizer_ids()
    print("Prepare + split text-path golden ...")
    gen_prepare_split()
    print("Module goldens ...")
    gen_backbone(model)
    gen_flow_net(model)
    gen_flow_step(model)
    gen_fixture_generate(model, voice)
    print("Real checkpoint golden ...")
    gen_real_generate()
    write_provenance()
    print("Done.")


if __name__ == "__main__":
    main()
