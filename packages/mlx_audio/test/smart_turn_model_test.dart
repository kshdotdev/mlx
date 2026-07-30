/// Offline structural gate for the Smart Turn v3.2 model port.
///
/// No weights are downloaded here. `test/goldens/smart_turn/checkpoint_keys.json`
/// carries the RAW key/shape/dtype header of the pinned
/// `mlx-community/smart-turn-v3` `model.safetensors` (its `sha256` field is the
/// same digest `smart_turn_weights.dart` pins, so the golden provably came from
/// the pinned file). The suite feeds zero tensors of exactly those shapes
/// through [SmartTurnModel.sanitize] and strict-updates the module tree: if a
/// registered name, a shape, or a remap rule ever drifts from the checkpoint,
/// this fails in the DEFAULT lane rather than at first download.
///
/// The numeric gate lives in `smart_turn_parity_test.dart` (tag `weights`).
library;

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:mlx_audio/mlx_audio.dart';
import 'package:mlx_audio/src/turn/smart_turn_model.dart'
    show SmartTurnEncoder, SmartTurnEncoderLayer;
import 'package:test/test.dart';

/// The pinned checkpoint's header, as committed.
Map<String, Object?> _checkpointGolden() {
  for (final rel in <String>[
    'test/goldens/smart_turn/checkpoint_keys.json',
    'packages/mlx_audio/test/goldens/smart_turn/checkpoint_keys.json',
  ]) {
    final file = File(rel);
    if (file.existsSync()) {
      return (jsonDecode(file.readAsStringSync()) as Map).cast<String, Object?>();
    }
  }
  throw StateError(
    'Could not find test/goldens/smart_turn/checkpoint_keys.json from '
    '${Directory.current.path}.',
  );
}

/// `rawKey -> shape` for every tensor in the pinned checkpoint.
Map<String, List<int>> _checkpointShapes() {
  final tensors =
      (_checkpointGolden()['tensors']! as Map).cast<String, Object?>();
  return <String, List<int>>{
    for (final entry in tensors.entries)
      entry.key: ((entry.value! as Map)['shape']! as List)
          .map((Object? v) => v! as int)
          .toList(growable: false),
  };
}

/// Zero arrays shaped like the pinned checkpoint. The caller owns them until
/// they are handed to [SmartTurnModel.sanitize].
Map<String, MlxArray> _fakeCheckpoint() => <String, MlxArray>{
      for (final entry in _checkpointShapes().entries)
        entry.key: zeros(entry.value),
    };

void main() {
  group('checkpoint golden', () {
    test('was generated from the file smart_turn_weights.dart pins', () {
      final golden = _checkpointGolden();
      expect(golden['revision'], kSmartTurnWeights.revision);
      expect(golden['sha256'], kSmartTurnWeights.files[1].sha256);
      expect(kSmartTurnWeights.files[1].fileName, 'model.safetensors');
      expect(_checkpointShapes(), hasLength(79));
    });
  });

  group('remapKey', () {
    test('strips the exporter\'s inner. wrapper prefix', () {
      expect(
        SmartTurnModel.remapKey('inner.encoder.conv1.weight'),
        'encoder.conv1.weight',
      );
      // Keys that never had it pass through untouched.
      expect(
        SmartTurnModel.remapKey('encoder.layers.0.fc1.weight'),
        'encoder.layers.0.fc1.weight',
      );
    });

    test('flattens the Sequential positional indices', () {
      expect(
        SmartTurnModel.remapKey('inner.pool_attention.0.bias'),
        'pool_attention_0.bias',
      );
      expect(
        SmartTurnModel.remapKey('pool_attention.2.weight'),
        'pool_attention_2.weight',
      );
      for (final index in const <String>['0', '1', '4', '6']) {
        expect(
          SmartTurnModel.remapKey('inner.classifier.$index.weight'),
          'classifier_$index.weight',
        );
      }
    });

    test('leaves the unused Sequential slots alone', () {
      // `classifier.2`/`classifier.3`/`classifier.5` are the dropout+GELU
      // slots: parameterless upstream, so no key exists — and if a future
      // export emitted one it must NOT silently collapse onto a real layer.
      expect(
        SmartTurnModel.remapKey('inner.classifier.3.weight'),
        'classifier.3.weight',
      );
    });
  });

  group('sanitize', () {
    test('maps the pinned checkpoint onto exactly the registered names', () {
      final model = SmartTurnModel(SmartTurnConfig());
      final sanitized = SmartTurnModel.sanitize(_fakeCheckpoint());
      addTearDown(() {
        model.close();
      });

      expect(
        sanitized.keys.toList()..sort(),
        model.parameters().keys.toList()..sort(),
      );
      // 79 raw tensors in, 79 registered parameters out — nothing dropped and
      // nothing collided.
      expect(sanitized, hasLength(79));

      // The strict update is the real assertion: it reports missing AND
      // unexpected keys, and throws on any shape mismatch.
      model.update(sanitized, strict: true);
    });

    test('transposes the PyTorch conv kernels to MLX channels-last', () {
      final weights = <String, MlxArray>{
        'inner.encoder.conv1.weight': zeros(<int>[384, 80, 3]),
        'inner.encoder.conv2.weight': zeros(<int>[384, 384, 3]),
      };
      final sanitized = SmartTurnModel.sanitize(weights);
      addTearDown(() {
        for (final value in sanitized.values) {
          value.dispose();
        }
      });
      // [out, in, kernel] -> [out, kernel, in].
      expect(sanitized['encoder.conv1.weight']!.shape, <int>[384, 3, 80]);
      expect(sanitized['encoder.conv2.weight']!.shape, <int>[384, 3, 384]);
    });

    test('drops val_* training leftovers', () {
      final sanitized = SmartTurnModel.sanitize(<String, MlxArray>{
        'val_accuracy': zeros(<int>[1]),
        'inner.classifier.6.bias': zeros(<int>[1]),
      });
      addTearDown(() {
        for (final value in sanitized.values) {
          value.dispose();
        }
      });
      expect(sanitized.keys, <String>['classifier_6.bias']);
    });

    test('re-orients an fc/pool weight that arrives transposed', () {
      // Inert on the pinned checkpoint; these guards exist because the Swift
      // has them, so they are exercised with deliberately flipped inputs.
      final sanitized = SmartTurnModel.sanitize(<String, MlxArray>{
        'encoder.layers.0.fc1.weight': zeros(<int>[384, 1536]),
        'encoder.layers.0.fc2.weight': zeros(<int>[1536, 384]),
        'pool_attention.0.weight': zeros(<int>[384, 256]),
        'pool_attention.2.weight': zeros(<int>[256, 1]),
      });
      addTearDown(() {
        for (final value in sanitized.values) {
          value.dispose();
        }
      });
      expect(sanitized['encoder.layers.0.fc1.weight']!.shape, <int>[1536, 384]);
      expect(sanitized['encoder.layers.0.fc2.weight']!.shape, <int>[384, 1536]);
      expect(sanitized['pool_attention_0.weight']!.shape, <int>[256, 384]);
      expect(sanitized['pool_attention_2.weight']!.shape, <int>[1, 256]);
    });
  });

  group('module tree', () {
    test('matches the Swift SmartTurnModel structure', () {
      final model = SmartTurnModel(SmartTurnConfig());
      addTearDown(model.close);

      final encoder = model.encoder;
      expect(encoder, isA<SmartTurnEncoder>());
      expect(encoder.config.encoderLayers, 4);
      expect(encoder.config.dModel, 384);
      expect(encoder.config.encoderAttentionHeads, 6);
      expect(encoder.config.encoderFfnDim, 1536);
      expect(encoder.config.maxSourcePositions, 400);
      expect(encoder.childOf('layers.3'), isA<SmartTurnEncoderLayer>());
      expect(encoder.childOf('layers.4'), isNull);

      // Whisper's k_proj carries no bias; every other projection does.
      final params = model.parameters();
      expect(
        params.containsKey('encoder.layers.0.self_attn.k_proj.weight'),
        isTrue,
      );
      expect(
        params.containsKey('encoder.layers.0.self_attn.k_proj.bias'),
        isFalse,
      );
      expect(
        params.containsKey('encoder.layers.0.self_attn.q_proj.bias'),
        isTrue,
      );

      expect(model.sampleRate, 16000);
      expect(model.maxAudioSeconds, 8);
      expect(model.threshold, 0.5);
      expect(model.modelDType, DType.float32);
    });

    test('close is idempotent and gates further inference', () {
      final model = SmartTurnModel(SmartTurnConfig())..close();
      expect(model.isClosed, isTrue);
      model.close();
      expect(
        () => model.predictEndpoint(Float32List(16000)),
        throwsStateError,
      );
    });
  });

  group('endpoint output', () {
    test('is complete only strictly above the threshold', () {
      const onThreshold = SmartTurnEndpointOutput(
        prediction: 0,
        probability: 0.5,
      );
      expect(onThreshold.isComplete, isFalse);
      const above = SmartTurnEndpointOutput(
        prediction: 1,
        probability: 0.5000001,
      );
      expect(above.isComplete, isTrue);
    });
  });
}
