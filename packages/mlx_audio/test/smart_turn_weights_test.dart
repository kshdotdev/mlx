/// Drift guard for the Smart Turn v3.2 pin.
///
/// The constants in `smart_turn_weights.dart` ARE the contract (ectos
/// `docs/upgrades.md` axis P): they are transcribed from
/// `SmartTurnWeights.swift`, never recomputed from a local download. This suite
/// asserts the transcription, so an accidental edit — or a "helpful" re-derived
/// hash — fails here instead of silently loading different weights than the
/// Swift does.
library;

import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

void main() {
  test('repo and revision match SmartTurnWeights.swift', () {
    expect(kSmartTurnWeights.repoId, 'mlx-community/smart-turn-v3');
    expect(
      kSmartTurnWeights.revision,
      '74af1538ebace37b0fcc667a6a8a3d902d73eee0',
    );
    // A pin is a full commit SHA — a branch or tag name would float.
    expect(
      RegExp(r'^[0-9a-f]{40}$').hasMatch(kSmartTurnWeights.revision),
      isTrue,
    );
  });

  test('the file manifest matches SmartTurnWeights.swift', () {
    expect(
      kSmartTurnWeights.files
          .map((PinnedFile f) => f.fileName)
          .toList(growable: false),
      <String>['config.json', 'model.safetensors'],
    );

    final PinnedFile config = kSmartTurnWeights.files[0];
    expect(config.sha256,
        '44492cae08ddac368d225a153db31e570af46e0d62b7aff459ae2b19b01caed7');
    expect(config.byteCount, 351);

    final PinnedFile weights = kSmartTurnWeights.files[1];
    expect(weights.sha256,
        '12d072e170f17145340ffcc4318530249faca9704748d16130a325ddb7ac2cd6');
    expect(weights.byteCount, 32010016);
  });

  test('every digest is lowercase-hex SHA-256 and every size is positive', () {
    for (final PinnedFile file in kSmartTurnWeights.files) {
      expect(RegExp(r'^[0-9a-f]{64}$').hasMatch(file.sha256), isTrue,
          reason: '${file.fileName} digest is not lowercase-hex SHA-256');
      expect(file.byteCount, greaterThan(0));
    }
  });
}
