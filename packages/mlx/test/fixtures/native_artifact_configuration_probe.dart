import 'dart:io';

import 'package:mlx/mlx.dart';

void main(List<String> arguments) {
  if (arguments.length != 2) {
    stderr.writeln('expected MODE BUNDLE_DIRECTORY');
    exitCode = 64;
    return;
  }

  final directory = Directory(arguments[1]);
  final authority = MlxNativeArtifactAuthority.bundleFirst(directory);
  switch (arguments[0]) {
    case 'double':
      configureMlxNativeArtifacts(authority);
      _expectStateError(() => configureMlxNativeArtifacts(authority));
    case 'late':
      resolveMlxNativeArtifacts();
      _expectStateError(() => configureMlxNativeArtifacts(authority));
    case 'invalid-exclusive':
      _expectStateError(
        () => configureMlxNativeArtifacts(
          MlxNativeArtifactAuthority.bundleExclusive(directory),
        ),
      );
    default:
      stderr.writeln('unknown mode ${arguments[0]}');
      exitCode = 64;
  }
}

void _expectStateError(void Function() operation) {
  try {
    operation();
  } on StateError catch (error) {
    stdout.writeln(error.message);
    return;
  }
  stderr.writeln('operation unexpectedly succeeded');
  exitCode = 1;
}
