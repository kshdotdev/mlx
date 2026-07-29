/// Pinned Smart Turn v3.2 weights.
///
/// Dart port of `SmartTurnWeights` (SmartTurnWeights.swift:11-38) — the pin
/// only; the model itself is not ported yet. The repo is
/// `mlx-community/smart-turn-v3` (converted from pipecat's
/// `smart-turn-v3.2-gpu.onnx`; BSD-2-Clause).
///
/// Unlike the floating `resolve/main` channel every other repo in this package
/// uses, every byte here is pinned: files are fetched at an exact repo revision
/// and SHA256-verified against these compiled-in constants before the directory
/// is considered usable. Bumping the model = editing these constants, deleting
/// the local snapshot, and re-running the parity gate (ectos `docs/upgrades.md`
/// axis P playbook).
library;

import '../core/hf_hub.dart';

/// The pinned Smart Turn v3.2 repo, revision, and per-file hash manifest.
///
/// Transcribed verbatim from the Swift constants — the hashes are the pin, not
/// a derived checksum, so they are never recomputed from a local download.
/// Pass it through [resolveOrDownloadModel]:
///
/// ```dart
/// await resolveOrDownloadModel(
///   kSmartTurnWeights.repoId,
///   revision: kSmartTurnWeights.revision,
///   pinned: kSmartTurnWeights.files,
/// );
/// ```
const PinnedRepo kSmartTurnWeights = PinnedRepo(
  repoId: 'mlx-community/smart-turn-v3',
  // Full commit SHA of the pinned HF repo revision (fetched 2026-06-10).
  revision: '74af1538ebace37b0fcc667a6a8a3d902d73eee0',
  files: <PinnedFile>[
    PinnedFile(
      fileName: 'config.json',
      sha256:
          '44492cae08ddac368d225a153db31e570af46e0d62b7aff459ae2b19b01caed7',
      byteCount: 351,
    ),
    PinnedFile(
      fileName: 'model.safetensors',
      sha256:
          '12d072e170f17145340ffcc4318530249faca9704748d16130a325ddb7ac2cd6',
      byteCount: 32010016,
    ),
  ],
);
