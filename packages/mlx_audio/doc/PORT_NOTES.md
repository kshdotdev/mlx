# PocketTTS port notes — oracle/Swift divergences

The single reference for every place the Dart PocketTTS port deliberately
diverges from (or picks a winner between) the python oracle
(`mlx_audio.tts.models.pocket_tts`) and the Swift reference
(`Sources/MLXAudioTTS/Models/PocketTTS`). These matter for future Swift-sync:
when re-porting a Swift change, check it against this list first.

Authority rule: **the python oracle wins** (the committed goldens are generated
from it — `tools/oracle/gen_pocket_goldens.py`). The Swift is a secondary
reference used for structure/UX.

---

## 1. Two different GELUs (backbone exact vs Mimi approximate)

The **FlowLM backbone** transformer FFN uses **exact** GELU
(`pocket_tts_transformer.dart`, `PocketStreamingTransformerLayer.call` →
`gelu(...)`), matching python `transformer.py` (`nn.gelu`) and Swift
(`PocketTTSTransformer.swift` `gelu(...)`).

The **Mimi codec** projected transformer FFN uses the **tanh approximation**
`gelu_approx` (`mimi_transformer.dart`, `MimiMlpNoGating.call` →
`geluApprox(...)`), matching python `mimi/modules/transformer.py`
(`nn.gelu_approx`).

Same model, two GELUs — do not unify them. The exact/approx difference is up to
~5e-4 per element and shows up in the waveform, so the split is load-bearing for
the 1e-3 waveform parity.

## 2. Per-step EOS readback

The generate loop reads the `isEos` flag back to the host **every step** via
`itemInt()` (`pocket_tts_model.dart`, `_generateAudioStreamShortText`), matching
Swift `isEos.asArray(Bool.self).first` (`PocketTTSModel.swift`). This forces a
per-step eval/sync; it is intentional — the EOS flag gates the
`framesAfterEos` break, so it cannot be deferred/batched.

## 3. `framesAfterEos` set once, persists across chunks

`framesAfterEos` is computed **once**, from the FIRST sentence chunk's
`prepareTextPrompt` guess (`guess + 2`), and then reused for **every** chunk
(`pocket_tts_model.dart`, `generateAudioStream`: `framesLocal ??= guess + 2`).
It is *not* recomputed per chunk. Matches Swift `framesAfterEos ?? (guess + 2)`
threaded through the recursion (`PocketTTSModel.swift`) and python
(`frames_after_eos` set on the first `None`).

## 4. Word-count uses python `str.split()`, not Swift `split(separator:)`

The single `wordCount` helper (`pocket_tts_text.dart`) splits on **whitespace
runs and drops empties** (python `str.split()` with no separator). Swift uses
`split(separator: " ")`, which differs on tabs/newlines/multiple spaces. Python
wins. Used by both `prepareTextPrompt` and the generate loop's per-chunk length
estimate (dedup — previously duplicated as `_pyWordCount` in the model).

## 5. Tokenizer iterates Unicode code points (runes), not grapheme clusters

`PocketTtsTokenizer` (`pocket_tts_tokenizer.dart`) works over Unicode **code
points** (`String.runes`) — trie keys, lattice offsets, metaspace handling — not
Swift's `Character` (grapheme-cluster) iteration. This matches the Rust/
sentencepiece `char`-based model, which is the tokenizer's ground truth. A
grapheme-based split would mis-segment combining sequences.

## 6. Tokenizer authority = sentencepiece, not HF `tokenizers`

The model's real tokenizer is **sentencepiece** (`conditioner.tokenizer.sp`, what
the oracle uses). HF `tokenizers` on the same `tokenizer.json` **diverges** on
byte-fallback / newline / consecutive-space / accent cases (4 of the 7 committed
cases — see `goldens/pocket_tts/tokenizer_ids.json`). The Dart port reproduces
**sentencepiece** (byte fallback, metaspace). The golden `ids` field is the
sentencepiece authority; `tokenizers_ids` is documentation only.

## 7. `_expand_flow_cache(1000)` omitted (numerically inert)

Python's `_generate_audio_stream_short_text` pre-grows the flow cache buffer to
1000 frames before priming. Attention only ever reads `[:offset]`, so it is
numerically inert; the port's growing `KvCacheSimple` reallocates identically
and omits it (`pocket_tts_model.dart`). Verified by the exact real-checkpoint
parity.

## 8. `split_into_best_sentences` drops the first id of `encode(".!...?")`

`splitIntoBestSentences` (`pocket_tts_text.dart`) drops the FIRST id of
`encode(".!...?")` (python `_, *end = ...tolist()` — the leading-metaspace
artifact). The Swift keeps all of them. Python wins.

## 9. fp32 compute; `ConvTranspose1d.update_in_place` is a no-op

The checkpoint is **bf16**; both the oracle golden-gen and Dart `fromDirectory`
cast float params to **fp32** (bf16→fp32 is exact). Python's ConvTranspose
`update_in_place` is a no-op for the real checkpoint layout (weights already
`[out, k, in/groups]`); the Dart Mimi path matches it.

---

### Port extension (not a divergence)

`TtsGenerateParameters.seed` (and the `say --seed` flag) is a **deliberate
addition** over the Swift/python CLIs, which have no seed. MLX's RNG draws are
bit-identical across bindings of the same core version, so a fixed seed makes a
whole text→audio run reproducible. This is what lets the seeded oracle-parity
and round-trip tests exist.

---

# Quantized checkpoint loading (Q2) — port notes

## Q1. Construction-time selection, NOT a post-construction registry swap

The Swift/python flow quantizes AFTER building the float model:
`quantize(model:) { path, _ in sanitized["\(path).scales"] != nil ? … }`
walks the module tree and swaps each gated `Linear`/`Embedding` for its
quantized kind in the registry (ParakeetModel.swift:1023-1031).

This port does the SAME decision at **construction time** instead. A
`QuantizationContext` (packages/mlx `nn/quantization_config.dart`) is threaded
through every model constructor; each dense/embedding layer is built as either
`Linear`/`Embedding` or `QuantizedLinear`/`QuantizedEmbedding` up front via
`ctx.makeLinear(path, …)` / `ctx.makeEmbedding(path, …)`.

Why the divergence-of-mechanism: this port's layers expose their sublayers as
**typed `LinearLike`/`EmbeddingLike` fields/getters** (`childOf('q_proj')! as
LinearLike`). A post-construction registry swap would rebind the registry entry
but leave any already-read typed reference pointing at the discarded float
layer — a stale reference, and (since `QuantizedLinear` is not a `Linear`) a
cast failure the instant the getter runs. Deciding at construction keeps the
**same observable semantics** — identical gate (`<path>.scales` present in the
sanitized weights), identical per-layer resolve (`PerLayerQuantization`), non-
Linear/Embedding layers untouched — with no stale references. `LinearLike` /
`EmbeddingLike` are the shared callable supertypes that let one typed field
hold either kind (python `mlx.nn` likewise keeps `QuantizedLinear` independent
of `Linear`; the common base is this port's mechanism).

Consequences threaded through both loaders: weights are loaded + sanitized
**before** construction (the `.scales` gate needs them), then the context is
built (`QuantizationContext.fromWeights`), then the model is constructed, then
`validateQuantizedWeights` runs (actionable pre-bind check), then the strict
`update` binds the packed keys. `quantizeModel` (the structural post-hoc swap)
stays in packages/mlx for the machinery test only — the models never use it.

## Q2. Quantized Whisper is OUR EXTENSION (no upstream Swift Whisper quant path)

Upstream `mlx-audio-swift` has **no** quantized Whisper loader. This port adds
one: `whisper_config.dart` parses the compact mlx-whisper `quantization:
{bits, group_size}` block (no `mode` → affine default; the `quantization_config`
alias is accepted per the Swift's Cohere pattern), and `whisper_model.dart`
loads `mlx-community/whisper-tiny-mlx-4bit` (4-bit, group_size 64) through the
`QuantizationContext`. The tied vocab projection routes **automatically** —
`QuantizedEmbedding.asLinear` when `embed_tokens` is quantized, the plain float
matmul otherwise — decided per checkpoint from whether the tied table carries a
`.scales` companion in the loaded weights. Both branches are covered by tests,
whichever a given checkpoint selects: the float-matmul path by a
synthetic-context unit test (`WhisperModel quantized construction`) and the real
4-bit e2e, and the quantized `asLinear` path by a synthetic-context unit test +
the Q1 `QuantizedEmbedding` golden.

Whisper 4-bit e2e oracle = python **mlx-whisper** on the SAME quantized repo,
but via the **low-level single-30 s-window greedy decode**
(`decoding.decode(..., without_timestamps=True, temperature=0)`) — NOT the
high-level `transcribe()`. Evidence for the distinction (root-caused during Q2):
`transcribe()` re-windows per emitted segment and runs the timestamp rules, so
its 6-9 s segment decodes from a window starting at ~6 s and picks "use", while
this port (faithful to the Swift `WhisperModel`) decodes the whole clip in ONE
30 s window and picks "used". The single-window low-level decode reproduces the
port's transcript **byte-for-byte** ("used", "rust. Because", ", I think"),
proving the quantized numerics are exact (identical mlx core 0.31.1 kernels on
both sides) and the earlier one-token gap was a windowing artifact, not a
kernel-order divergence. So the e2e asserts normalized-EXACT against the
single-window oracle (no bound-widening needed).

## Q3. Parakeet quant is Swift-faithful; no real checkpoint exists yet

`parakeet_config.dart` ports `ParakeetQuantizationConfig`
(ParakeetModel.swift:1163-1195): the standard interleaved parse, else the flat
`{group_size, bits}` fallback (both via `PerLayerQuantization.fromJson`). The
post-load dtype cast stays float-only — packed `uint32` weights pass through
untouched. No upstream quantized Parakeet checkpoint exists, so the proof is a
**synthetic 4-bit fixture** (`tools/oracle/gen_parakeet_4bit_fixture.py`:
`nn.quantize` over the committed float `tdt_fixture`), and a real-checkpoint e2e
is deferred until one ships (noted in the README).
