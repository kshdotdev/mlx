import 'dart:collection';
import 'dart:io';

import 'package:crypto/crypto.dart';

import 'native_version.dart';

/// Files that must come from one native MLX artifact directory.
///
/// `libmlx.dylib` is opened transitively by `libmlxc.dylib`, but it remains a
/// required runtime artifact. Keeping the complete set here prevents a host
/// bundle from accidentally combining libraries from different directories.
const List<String> mlxNativeRuntimeArtifactNames = <String>[
  'libmlxc.dylib',
  'libmlxc_dart_shim.dylib',
  'libmlx.dylib',
  'mlx.metallib',
];

/// Name of the manifest written by the MLX native provisioning tools.
const String mlxNativeArtifactManifestName = '.mlx_c_version';

/// How a configured application bundle participates in native resolution.
enum MlxNativeArtifactMode {
  /// Prefer a complete, compatible bundle, then use the developer search path.
  bundleFirst,

  /// Use only the configured bundle and fail if it is not self-contained.
  bundleExclusive,
}

/// Explicit authority for application-bundled MLX native artifacts.
///
/// Construct one and pass it to `configureMlxNativeArtifacts` before the first
/// native-backed MLX API is used. The directory is made absolute immediately,
/// so later working-directory changes cannot alter what was authorized.
final class MlxNativeArtifactAuthority {
  MlxNativeArtifactAuthority._(Directory directory, this.mode)
    : directory = directory.absolute;

  /// Prefer [directory], retaining the normal developer fallbacks when the
  /// bundle is absent, incomplete, or incompatible.
  factory MlxNativeArtifactAuthority.bundleFirst(Directory directory) =>
      MlxNativeArtifactAuthority._(
        directory,
        MlxNativeArtifactMode.bundleFirst,
      );

  /// Authorize only [directory]. No environment, cache, repository, or
  /// Homebrew candidate may be selected.
  factory MlxNativeArtifactAuthority.bundleExclusive(Directory directory) =>
      MlxNativeArtifactAuthority._(
        directory,
        MlxNativeArtifactMode.bundleExclusive,
      );

  /// Absolute directory containing the complete runtime artifact set.
  final Directory directory;

  /// Selection policy for [directory].
  final MlxNativeArtifactMode mode;
}

/// Parsed `.mlx_c_version` metadata for an artifact directory.
final class MlxNativeArtifactManifest {
  MlxNativeArtifactManifest._(Map<String, String> values)
    : values = UnmodifiableMapView<String, String>(values);

  /// All manifest values, including forward-compatible unknown keys.
  final Map<String, String> values;

  /// The mlx-c tag used to produce the native artifacts.
  String get mlxCTag => values['mlx_c_tag']!;

  /// The optional vendored MLX core version recorded by the builder.
  String? get mlxCoreVersion => values['mlx_core_version'];
}

/// Result of validating one native artifact directory without loading code.
final class MlxNativeArtifactInspection {
  MlxNativeArtifactInspection._({
    required this.directory,
    required this.manifest,
    required List<String> errors,
  }) : errors = List<String>.unmodifiable(errors);

  /// Absolute directory that was inspected.
  final Directory directory;

  /// Parsed manifest, or `null` when it was absent or malformed.
  final MlxNativeArtifactManifest? manifest;

  /// Human-readable validation failures.
  final List<String> errors;

  /// Whether the directory satisfies the requested inspection policy.
  bool get isValid => errors.isEmpty;

  /// Throws a diagnostic [StateError] unless [isValid] is true.
  void requireValid({String description = 'MLX native artifact bundle'}) {
    if (isValid) return;
    throw StateError(
      '$description at ${directory.path} is invalid:\n'
      '  ${errors.join('\n  ')}',
    );
  }
}

/// Validates a directory as an atomic MLX native artifact set.
///
/// All four runtime files must exist directly in [directory]. Symbolic links
/// are accepted only when their targets remain in that same directory. A
/// bundled authority additionally needs a `.mlx_c_version` manifest whose
/// `mlx_c_tag` matches the package's pinned [mlxcTag] and whose SHA-256 entries
/// cover every runtime artifact. The loader disables manifest, checksum, and
/// containment checks only for its legacy developer fallbacks, where Homebrew
/// commonly links files into its Cellar.
MlxNativeArtifactInspection inspectMlxNativeArtifactDirectory(
  Directory directory, {
  bool requireManifest = true,
  bool requireContainedArtifacts = true,
}) {
  final absolute = directory.absolute;
  final errors = <String>[];
  MlxNativeArtifactManifest? manifest;

  if (!absolute.existsSync()) {
    errors.add('directory does not exist');
    return MlxNativeArtifactInspection._(
      directory: absolute,
      manifest: null,
      errors: errors,
    );
  }

  String canonicalDirectory;
  try {
    canonicalDirectory = absolute.resolveSymbolicLinksSync();
  } on FileSystemException catch (error) {
    errors.add('could not resolve directory: ${error.message}');
    return MlxNativeArtifactInspection._(
      directory: absolute,
      manifest: null,
      errors: errors,
    );
  }

  for (final name in mlxNativeRuntimeArtifactNames) {
    final file = File('${absolute.path}/$name');
    if (!file.existsSync()) {
      errors.add('missing required artifact $name');
      continue;
    }
    if (requireContainedArtifacts) {
      _verifyContainedFile(
        file,
        name: name,
        canonicalDirectory: canonicalDirectory,
        errors: errors,
      );
    }
  }

  if (requireManifest) {
    final manifestFile = File(
      '${absolute.path}/$mlxNativeArtifactManifestName',
    );
    if (manifestFile.existsSync()) {
      final manifestContained =
          !requireContainedArtifacts ||
          _verifyContainedFile(
            manifestFile,
            name: mlxNativeArtifactManifestName,
            canonicalDirectory: canonicalDirectory,
            errors: errors,
          );
      if (manifestContained) {
        manifest = _parseManifest(manifestFile, errors);
      }
    } else {
      errors.add('missing required manifest $mlxNativeArtifactManifestName');
    }

    if (manifest != null && manifest.mlxCTag != mlxcTag) {
      errors.add(
        'manifest mlx_c_tag=${manifest.mlxCTag} does not match the package pin '
        '$mlxcTag',
      );
    }
    if (manifest != null && errors.isEmpty) {
      _verifyManifestChecksums(absolute, manifest, errors);
    }
  }

  return MlxNativeArtifactInspection._(
    directory: absolute,
    manifest: manifest,
    errors: errors,
  );
}

const Map<String, String> _checksumArtifacts = <String, String>{
  'libmlxc_sha256': 'libmlxc.dylib',
  'libmlxc_dart_shim_sha256': 'libmlxc_dart_shim.dylib',
  'libmlx_sha256': 'libmlx.dylib',
  'mlx_metallib_sha256': 'mlx.metallib',
};

void _verifyManifestChecksums(
  Directory directory,
  MlxNativeArtifactManifest manifest,
  List<String> errors,
) {
  for (final entry in _checksumArtifacts.entries) {
    final expected = manifest.values[entry.key]?.toLowerCase();
    if (expected == null) {
      errors.add('manifest is missing required checksum ${entry.key}');
      continue;
    }
    if (!RegExp(r'^[0-9a-f]{64}$').hasMatch(expected)) {
      errors.add('manifest checksum ${entry.key} is not a SHA-256 digest');
      continue;
    }
    final file = File('${directory.path}/${entry.value}');
    if (!file.existsSync()) continue;
    try {
      final actual = sha256.convert(file.readAsBytesSync()).toString();
      if (actual != expected) {
        errors.add(
          '${entry.value} does not match manifest checksum ${entry.key}',
        );
      }
    } on FileSystemException catch (error) {
      errors.add('could not checksum ${entry.value}: ${error.message}');
    }
  }

  for (final entry in manifest.values.entries) {
    if (!entry.key.endsWith('_sha256')) continue;
    if (!_checksumArtifacts.containsKey(entry.key)) {
      errors.add('unsupported manifest checksum key ${entry.key}');
    }
  }
}

bool _verifyContainedFile(
  File file, {
  required String name,
  required String canonicalDirectory,
  required List<String> errors,
}) {
  try {
    final canonicalFile = file.resolveSymbolicLinksSync();
    if (File(canonicalFile).parent.path != canonicalDirectory) {
      errors.add('$name resolves outside the artifact directory');
      return false;
    }
    return true;
  } on FileSystemException catch (error) {
    errors.add('could not resolve $name: ${error.message}');
    return false;
  }
}

MlxNativeArtifactManifest? _parseManifest(File file, List<String> errors) {
  final values = <String, String>{};
  late List<String> lines;
  try {
    lines = file.readAsLinesSync();
  } on FileSystemException catch (error) {
    errors.add(
      'could not read $mlxNativeArtifactManifestName: ${error.message}',
    );
    return null;
  }

  var malformed = false;
  for (var index = 0; index < lines.length; index++) {
    final line = lines[index].trim();
    if (line.isEmpty || line.startsWith('#')) continue;
    final separator = line.indexOf('=');
    if (separator <= 0 || separator == line.length - 1) {
      errors.add('malformed $mlxNativeArtifactManifestName line ${index + 1}');
      malformed = true;
      continue;
    }
    final key = line.substring(0, separator).trim();
    final value = line.substring(separator + 1).trim();
    if (key.isEmpty || value.isEmpty) {
      errors.add('malformed $mlxNativeArtifactManifestName line ${index + 1}');
      malformed = true;
      continue;
    }
    if (values.containsKey(key)) {
      errors.add('duplicate manifest key $key');
      malformed = true;
      continue;
    }
    values[key] = value;
  }

  if (!values.containsKey('mlx_c_tag')) {
    errors.add('manifest is missing mlx_c_tag');
    malformed = true;
  }
  if (malformed) return null;
  return MlxNativeArtifactManifest._(values);
}
