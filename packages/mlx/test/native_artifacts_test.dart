import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:mlx/mlx.dart';
import 'package:mlx/src/ffi/library.dart' show selectMlxNativeArtifacts;
import 'package:mlx/src/ffi/native_version.dart' show mlxcTag;
import 'package:test/test.dart';

void main() {
  late Directory temporary;
  const checksumKeys = <String, String>{
    'libmlxc.dylib': 'libmlxc_sha256',
    'libmlxc_dart_shim.dylib': 'libmlxc_dart_shim_sha256',
    'libmlx.dylib': 'libmlx_sha256',
    'mlx.metallib': 'mlx_metallib_sha256',
  };

  setUp(() {
    temporary = Directory.systemTemp.createTempSync('mlx_artifacts_test_');
  });

  tearDown(() {
    if (temporary.existsSync()) temporary.deleteSync(recursive: true);
  });

  Directory artifacts(
    String name, {
    bool manifest = true,
    String tag = mlxcTag,
    Iterable<String> omit = const <String>[],
    bool checksums = true,
  }) {
    final directory = Directory('${temporary.path}/$name')
      ..createSync(recursive: true);
    for (final artifact in mlxNativeRuntimeArtifactNames) {
      if (!omit.contains(artifact)) {
        File('${directory.path}/$artifact').writeAsStringSync(artifact);
      }
    }
    if (manifest) {
      final lines = <String>['mlx_c_tag=$tag', 'mlx_core_version=v0.31.0'];
      if (checksums) {
        for (final entry in checksumKeys.entries) {
          final artifact = File('${directory.path}/${entry.key}');
          if (artifact.existsSync()) {
            lines.add(
              '${entry.value}=${sha256.convert(artifact.readAsBytesSync())}',
            );
          }
        }
      }
      File(
        '${directory.path}/$mlxNativeArtifactManifestName',
      ).writeAsStringSync('${lines.join('\n')}\n');
    }
    return directory;
  }

  group('bundle inspection', () {
    test('authority snapshots a relative directory as an absolute path', () {
      final authority = MlxNativeArtifactAuthority.bundleFirst(
        Directory('relative/native'),
      );

      expect(
        authority.directory.path,
        Directory('relative/native').absolute.path,
      );
    });

    test('accepts all four colocated artifacts and the pinned manifest', () {
      final directory = artifacts('valid');

      final inspection = inspectMlxNativeArtifactDirectory(directory);

      expect(inspection.isValid, isTrue, reason: inspection.errors.join('\n'));
      expect(inspection.manifest?.mlxCTag, mlxcTag);
      expect(inspection.manifest?.mlxCoreVersion, 'v0.31.0');
    });

    for (final artifact in mlxNativeRuntimeArtifactNames) {
      test('rejects a bundle missing $artifact', () {
        final directory = artifacts('missing', omit: <String>[artifact]);

        final inspection = inspectMlxNativeArtifactDirectory(directory);

        expect(inspection.isValid, isFalse);
        expect(
          inspection.errors,
          contains('missing required artifact $artifact'),
        );
      });
    }

    test('rejects a missing manifest', () {
      final inspection = inspectMlxNativeArtifactDirectory(
        artifacts('no_manifest', manifest: false),
      );

      expect(inspection.isValid, isFalse);
      expect(
        inspection.errors,
        contains('missing required manifest $mlxNativeArtifactManifestName'),
      );
    });

    test('rejects a manifest for a different mlx-c tag', () {
      final inspection = inspectMlxNativeArtifactDirectory(
        artifacts('wrong_tag', tag: 'v999.0.0'),
      );

      expect(inspection.isValid, isFalse);
      expect(
        inspection.errors.join('\n'),
        contains('does not match the package pin $mlxcTag'),
      );
    });

    test('rejects malformed and duplicate manifest keys', () {
      final directory = artifacts('bad_manifest');
      File(
        '${directory.path}/$mlxNativeArtifactManifestName',
      ).writeAsStringSync('mlx_c_tag=$mlxcTag\nmlx_c_tag=$mlxcTag\nbad\n');

      final inspection = inspectMlxNativeArtifactDirectory(directory);

      expect(inspection.isValid, isFalse);
      expect(inspection.errors, contains('duplicate manifest key mlx_c_tag'));
      expect(
        inspection.errors,
        contains('malformed $mlxNativeArtifactManifestName line 3'),
      );
    });

    test('verifies a checksum when the manifest supplies one', () {
      final directory = artifacts('bad_checksum', checksums: false);
      final checksumLines = <String>[
        for (final entry in checksumKeys.entries)
          '${entry.value}=${entry.key == 'libmlxc.dylib' ? '0' * 64 : sha256.convert(File('${directory.path}/${entry.key}').readAsBytesSync())}',
      ];
      File(
        '${directory.path}/$mlxNativeArtifactManifestName',
      ).writeAsStringSync('mlx_c_tag=$mlxcTag\n${checksumLines.join('\n')}\n');

      final inspection = inspectMlxNativeArtifactDirectory(directory);

      expect(inspection.isValid, isFalse);
      expect(
        inspection.errors,
        contains(
          'libmlxc.dylib does not match manifest checksum libmlxc_sha256',
        ),
      );
    });

    test('rejects a manifest missing any runtime checksum', () {
      final inspection = inspectMlxNativeArtifactDirectory(
        artifacts('missing_checksums', checksums: false),
      );

      expect(inspection.isValid, isFalse);
      for (final key in checksumKeys.values) {
        expect(
          inspection.errors,
          contains('manifest is missing required checksum $key'),
        );
      }
    });

    test('rejects an artifact symlink that escapes the bundle', () {
      final directory = artifacts('escape');
      final external = File('${temporary.path}/external.dylib')
        ..writeAsStringSync('external');
      final bundled = File('${directory.path}/libmlx.dylib')..deleteSync();
      Link(bundled.path).createSync(external.path);

      final inspection = inspectMlxNativeArtifactDirectory(directory);

      expect(inspection.isValid, isFalse);
      expect(
        inspection.errors,
        contains('libmlx.dylib resolves outside the artifact directory'),
      );
    });
  });

  group('selection', () {
    test('a complete bundle wins before the environment fallback', () {
      final bundle = artifacts('bundle');
      final environment = artifacts('environment', manifest: false);

      final selection = selectMlxNativeArtifacts(
        authority: MlxNativeArtifactAuthority.bundleFirst(bundle),
        env: <String, String>{'MLX_C_LIB': '${environment.path}/libmlxc.dylib'},
        current: temporary,
      );

      expect(selection.source, MlxNativeArtifactSource.configuredBundle);
      expect(selection.directory.path, bundle.absolute.path);
    });

    test('bundle-first skips an incomplete bundle as one unit', () {
      final bundle = artifacts(
        'bundle',
        omit: const <String>['libmlx.dylib', 'mlx.metallib'],
      );
      final environment = artifacts('environment', manifest: false);

      final selection = selectMlxNativeArtifacts(
        authority: MlxNativeArtifactAuthority.bundleFirst(bundle),
        env: <String, String>{'MLX_C_LIB': '${environment.path}/libmlxc.dylib'},
        current: temporary,
      );

      expect(selection.source, MlxNativeArtifactSource.environment);
      expect(selection.directory.path, environment.path);
    });

    test('bundle-exclusive rejects an incomplete bundle without fallback', () {
      final bundle = artifacts(
        'bundle',
        omit: const <String>['libmlxc_dart_shim.dylib'],
      );
      final environment = artifacts('environment', manifest: false);

      expect(
        () => selectMlxNativeArtifacts(
          authority: MlxNativeArtifactAuthority.bundleExclusive(bundle),
          env: <String, String>{
            'MLX_C_LIB': '${environment.path}/libmlxc.dylib',
          },
          current: temporary,
        ),
        throwsA(
          isA<StateError>().having(
            (error) => error.message,
            'message',
            contains('missing required artifact libmlxc_dart_shim.dylib'),
          ),
        ),
      );
    });

    test('fallback selection validates a complete runtime set', () {
      final environment = artifacts(
        'environment',
        manifest: false,
        omit: const <String>['libmlx.dylib'],
      );
      final cache = artifacts('cache/$mlxcTag', manifest: false);

      expect(
        () => selectMlxNativeArtifacts(
          authority: null,
          env: <String, String>{
            'MLX_C_LIB': '${environment.path}/libmlxc.dylib',
            'MLX_DART_CACHE': '${temporary.path}/cache',
          },
          current: temporary,
        ),
        throwsA(
          isA<StateError>().having(
            (error) => error.message,
            'message',
            contains('missing required artifact libmlx.dylib'),
          ),
        ),
      );
      expect(cache.existsSync(), isTrue, reason: 'fallback fixture is valid');
    });

    test('developer fallback preserves Homebrew-style artifact symlinks', () {
      final environment = artifacts('environment', manifest: false);
      final external = File('${temporary.path}/cellar-libmlx.dylib')
        ..writeAsStringSync('cellar');
      File('${environment.path}/libmlx.dylib').deleteSync();
      Link('${environment.path}/libmlx.dylib').createSync(external.path);

      final selection = selectMlxNativeArtifacts(
        authority: null,
        env: <String, String>{'MLX_C_LIB': '${environment.path}/libmlxc.dylib'},
        current: temporary,
      );

      expect(selection.source, MlxNativeArtifactSource.environment);
      expect(selection.directory.path, environment.path);
    });

    test('default mode retains environment before cache and repository', () {
      final environment = artifacts('environment', manifest: false);
      artifacts('cache/$mlxcTag', manifest: false);
      artifacts('repo/packages/mlx/native/lib', manifest: false);

      final selection = selectMlxNativeArtifacts(
        authority: null,
        env: <String, String>{
          'MLX_C_LIB': '${environment.path}/libmlxc.dylib',
          'MLX_DART_CACHE': '${temporary.path}/cache',
        },
        current: Directory('${temporary.path}/repo'),
      );

      expect(selection.source, MlxNativeArtifactSource.environment);
      expect(selection.directory.path, environment.path);
    });
  });

  group('isolate configuration', () {
    Future<ProcessResult> runProbe(String mode, Directory bundle) {
      const packageFixture =
          'test/fixtures/native_artifact_configuration_probe.dart';
      const workspaceFixture =
          'packages/mlx/test/fixtures/native_artifact_configuration_probe.dart';
      final fixture = File(packageFixture).existsSync()
          ? packageFixture
          : workspaceFixture;
      return Process.run(
        Platform.resolvedExecutable,
        <String>['run', fixture, mode, bundle.path],
        workingDirectory: Directory.current.path,
        environment: <String, String>{
          ...Platform.environment,
          'MLX_C_LIB': '${bundle.path}/libmlxc.dylib',
        },
      );
    }

    test('rejects a second configuration in the same isolate', () async {
      final result = await runProbe('double', artifacts('bundle'));

      expect(result.exitCode, 0, reason: '${result.stdout}\n${result.stderr}');
      expect(result.stdout, contains('already configured'));
    });

    test('rejects configuration after first resolution', () async {
      final result = await runProbe('late', artifacts('bundle'));

      expect(result.exitCode, 0, reason: '${result.stdout}\n${result.stderr}');
      expect(result.stdout, contains('already been resolved'));
    });

    test('validates bundle-exclusive before first resolution', () async {
      final incomplete = artifacts(
        'bundle',
        omit: const <String>['mlx.metallib'],
      );
      final result = await runProbe('invalid-exclusive', incomplete);

      expect(result.exitCode, 0, reason: '${result.stdout}\n${result.stderr}');
      expect(result.stdout, contains('missing required artifact mlx.metallib'));
    });
  });
}
