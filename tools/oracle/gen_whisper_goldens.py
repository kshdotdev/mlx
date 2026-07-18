#!/usr/bin/env python3
"""Generate Whisper front-end goldens for packages/mlx_audio.

Run:
  uv run --python 3.12 --with mlx==0.31.1 --with mlx-whisper==0.4.3 \
      --with tokenizers==0.23.1 --with scipy --with numpy \
      tools/oracle/gen_whisper_goldens.py

Oracle stack (pinned):
  - mlx-whisper == 0.4.3   (mlx_whisper.audio.log_mel_spectrogram / pad_or_trim —
                            the exact OpenAI Whisper mel pipeline the Swift
                            WhisperAudio.swift and this Dart port both follow)
  - tokenizers  == 0.23.1  (loads THE COMMITTED tokenizer.json and provides the
                            byte-level BPE decode our WhisperTokenizer reproduces)
  - mlx         == 0.31.1  (matches the vendored MLX core wrapped by packages/mlx)
  - scipy / numpy          (wav decode + signal synthesis)

mel_filters note: mlx-whisper loads its filterbank from a bundled npz derived
from librosa; our runtime Slaney filters (packages/mlx_audio dsp.melFilters)
match librosa to ~1e-6, so the atol 1e-3 / rtol 0 mel goldens are safe.

Two kinds of goldens land under packages/mlx_audio/test/goldens/whisper/:

1. TOKENIZER decode goldens (whisper_decode.json): realistic id sequences
   obtained by ENCODING sample texts with the oracle tokenizer, plus cases that
   splice in special ids + timestamp ids our decode must FILTER. EXPECTED is the
   oracle byte-level decode of the FILTERED survivor list (our filter rule:
   `0 <= id < timestampBeginId and id not in special`). tokenizers'
   skip_special_tokens does NOT strip timestamp tokens, which is exactly why the
   Swift port adds the `id < timestampBeginId` bound — so we replicate the filter
   here rather than lean on skip_special_tokens.

2. MEL goldens (safetensors + json): log_mel_spectrogram of a false-turn 2 s
   clip (80 and 128 mel), a seeded synthetic 2 s signal, and a >30 s tiled case
   comparing AFTER pad/trim to the 30 s window. The oracle returns
   [nFrames, nMels]; the Dart port's whisperLogMel returns [nMels, nFrames], so
   the goldens store the oracle's natural [nFrames, nMels] and the Dart test
   transposes its result before comparing.

Determinism: fixed inputs + fixed case order make every run byte-identical, so
the committed goldens double as a regression check.
"""

import json
import os

import mlx.core as mx
import mlx_whisper.audio as WA
import numpy as np
import scipy.io.wavfile as wavfile
from tokenizers import Tokenizer

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "goldens", "whisper")
)
FIXTURES = os.path.normpath(
    os.path.join(HERE, "..", "..", "packages", "mlx_audio", "test", "fixtures")
)
TOK_DIR = os.path.join(FIXTURES, "whisper_tokenizer")

SR = 16000


def save_mel_case(name, audio, mel, params):
    os.makedirs(OUT_DIR, exist_ok=True)
    tensors = {
        "in_0": mx.array(np.asarray(audio, dtype=np.float32)),
        "out_0": mx.array(np.asarray(mel, dtype=np.float32)),
    }
    for v in tensors.values():
        mx.eval(v)
    mx.save_safetensors(os.path.join(OUT_DIR, name + ".safetensors"), tensors, {})
    meta = {
        "op": "whisperLogMel",
        "params": params,
        "atol": 1e-3,
        "rtol": 0.0,
        "inputs": ["in_0"],
        "outputs": ["out_0"],
    }
    with open(os.path.join(OUT_DIR, name + ".json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")


# --------------------------------------------------------------------- tokenizer
def gen_tokenizer_decode():
    tok = Tokenizer.from_file(os.path.join(TOK_DIR, "tokenizer.json"))

    # Our decode's special set == tokenizer_config.json added_tokens_decoder keys
    # (which subsume sot/eot/notimestamps/lang/task/timestamp ids), and the
    # timestamp bound is <|notimestamps|> + 1.
    cfg = json.load(open(os.path.join(TOK_DIR, "tokenizer_config.json")))
    special = {int(k) for k in cfg["added_tokens_decoder"].keys()}
    gen = json.load(open(os.path.join(TOK_DIR, "generation_config.json")))
    timestamp_begin = gen["no_timestamps_token_id"] + 1  # 50364

    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    def our_filter(ids):
        return [i for i in ids if 0 <= i < timestamp_begin and i not in special]

    def expected(ids):
        return tok.decode(our_filter(ids), skip_special_tokens=False)

    cases = []

    def add(name, ids):
        cases.append({"name": name, "ids": ids, "expected": expected(ids)})

    # Plain byte-level BPE decode round-trips (no specials involved).
    add("hello_world", enc("Hello world"))
    add("leading_space", enc(" leading space"))  # Ġ handling
    add("unicode_accents", enc("café résumé naïve"))
    add("emoji", enc("Hi! 👋 emoji test 🎧"))
    add("punctuation", enc("Numbers 123, punctuation... and dashes—done."))
    add("apostrophe", enc("It's the tokenizer's job, isn't it?"))
    add("multiline", enc("first line\nsecond line\ttabbed"))
    add("cjk", enc("你好世界 こんにちは"))

    # Special / timestamp splices our decode must strip. Expected = oracle decode
    # of the surviving text ids only.
    sot, en, transcribe, notimestamps = 50258, 50259, 50359, 50363
    eot = 50257
    add(
        "prompt_prefix_and_eot",
        [sot, en, transcribe, notimestamps]
        + enc("The quick brown fox jumps over the lazy dog")
        + [eot],
    )
    # Interleaved timestamp tokens (50364 = <|0.00|>, 50464 = <|2.00|>).
    add(
        "interleaved_timestamps",
        [sot, en, transcribe, notimestamps, 50364]
        + enc("hello there")
        + [50464]
        + enc(" general kenobi")
        + [eot],
    )
    # Out-of-range and negative ids must be dropped without touching the decoder.
    add(
        "out_of_range_ids",
        [-1, sot, en]
        + enc("robust filtering")
        + [999999, notimestamps, eot],
    )

    provenance = {
        "generator": "tools/oracle/gen_whisper_goldens.py",
        "oracle": "tokenizers.Tokenizer (byte-level BPE decode)",
        "tokenizer_json": "openai/whisper-tiny tokenizer.json (committed fixture)",
        "special_ids_source": "tokenizer_config.json added_tokens_decoder keys",
        "timestamp_begin_id": timestamp_begin,
        "filter_rule": "0 <= id < timestampBeginId and id not in special",
    }
    out = {"provenance": provenance, "cases": cases}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "whisper_decode.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, sort_keys=False)
        f.write("\n")
    print(f"Wrote {len(cases)} tokenizer decode cases.")


# --------------------------------------------------------------------------- mel
def gen_mel():
    fs, data = wavfile.read(os.path.join(FIXTURES, "false-turn.wav"))
    assert fs == SR and data.dtype == np.int16
    clip2s = (data[:32000].astype(np.float32)) / 32768.0

    # false-turn 2 s, 80 mel.
    mel80 = np.asarray(WA.log_mel_spectrogram(mx.array(clip2s), 80))
    save_mel_case("mel_falseturn2s", clip2s, mel80, {"nMels": 80, "layout": "nFrames,nMels"})

    # false-turn 2 s, 128 mel.
    mel128 = np.asarray(WA.log_mel_spectrogram(mx.array(clip2s), 128))
    save_mel_case(
        "mel_falseturn2s_128", clip2s, mel128, {"nMels": 128, "layout": "nFrames,nMels"}
    )

    # Seeded synthetic 2 s signal (chirp + tone + light noise).
    n = 32000
    t = np.arange(n) / SR
    rng = np.random.default_rng(1234)
    synth = (
        0.30 * np.sin(2 * np.pi * (200 + 60 * t) * t)
        + 0.20 * np.sin(2 * np.pi * 440 * t)
        + 0.02 * rng.standard_normal(n)
    ).astype(np.float32)
    mel_s = np.asarray(WA.log_mel_spectrogram(mx.array(synth), 80))
    save_mel_case("mel_synth2s", synth, mel_s, {"nMels": 80, "layout": "nFrames,nMels"})

    # >30 s tiled case: Dart tiles in_0 tileCount× then pad/trims to 480000. We
    # store only the 2 s clip (in_0) + the post-pad/trim mel to keep goldens lean.
    tile_count = 16  # 16 * 32000 = 512000 > 480000 -> exercises the trim path.
    tiled = np.tile(clip2s, tile_count)
    trimmed = np.asarray(WA.pad_or_trim(mx.array(tiled), WA.N_SAMPLES))
    mel_pt = np.asarray(WA.log_mel_spectrogram(mx.array(trimmed), 80))
    assert mel_pt.shape[0] == 3000
    save_mel_case(
        "mel_padtrim",
        clip2s,
        mel_pt,
        {"nMels": 80, "tileCount": tile_count, "layout": "nFrames,nMels"},
    )
    print("Wrote 4 mel cases.")


def _v(pkg):
    try:
        import importlib.metadata as m

        return m.version(pkg)
    except Exception:
        return "unknown"


def main():
    gen_tokenizer_decode()
    gen_mel()

    provenance = {
        "generator": "tools/oracle/gen_whisper_goldens.py",
        "versions": {
            "mlx": mx.__version__,
            "mlx-whisper": _v("mlx-whisper"),
            "tokenizers": _v("tokenizers"),
            "numpy": np.__version__,
            "scipy": _v("scipy"),
        },
        "tokenizer_fixture": "openai/whisper-tiny @ 169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
        "wav_float_convention": "int16 / 32768.0",
        "mel_layout": "oracle returns [nFrames, nMels]; Dart whisperLogMel is "
        "[nMels, nFrames] and the test transposes before comparing",
    }
    with open(os.path.join(OUT_DIR, "_meta.json"), "w") as f:
        json.dump(provenance, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"Wrote Whisper goldens to {OUT_DIR}")
    print("mlx:", mx.__version__, "| mlx-whisper:", _v("mlx-whisper"),
          "| tokenizers:", _v("tokenizers"))


if __name__ == "__main__":
    main()
