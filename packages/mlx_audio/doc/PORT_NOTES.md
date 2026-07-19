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
