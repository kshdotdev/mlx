// Unit tests for the loader's pure search-order resolution.
//
// `resolveMlxDir` is factored out of the real loader so the precedence
// (MLX_C_LIB → user cache → repo walk-up → homebrew) can be exercised against
// fake directories, with no native build present. Every case builds real files
// in a temp dir so the default `existsSync` probe is what is under test.
import 'dart:io';

import 'package:mlx/src/ffi/library.dart' show resolveMlxDir;
import 'package:mlx/src/ffi/native_version.dart' show mlxcTag, mlxUserCacheDir;
import 'package:test/test.dart';

void main() {
  late Directory tmp;

  setUp(() {
    tmp = Directory.systemTemp.createTempSync('mlx_loader_test_');
  });

  tearDown(() {
    if (tmp.existsSync()) tmp.deleteSync(recursive: true);
  });

  /// Creates `<dir>/libmlxc.dylib` (and the dir) and returns the dir.
  Directory withLib(String path) {
    final d = Directory(path)..createSync(recursive: true);
    File('${d.path}/libmlxc.dylib').writeAsStringSync('');
    return d;
  }

  test('MLX_C_LIB (file path) resolves to its parent directory', () {
    final dir = withLib('${tmp.path}/env');
    final chosen = resolveMlxDir(
      env: {'MLX_C_LIB': '${dir.path}/libmlxc.dylib'},
      current: tmp,
    );
    expect(chosen?.path, dir.path);
  });

  test('MLX_C_LIB pointing at a missing lib falls through', () {
    final chosen = resolveMlxDir(
      env: {'MLX_C_LIB': '${tmp.path}/nope/libmlxc.dylib'},
      current: tmp,
    );
    expect(chosen, isNull);
  });

  test('user cache via MLX_DART_CACHE override is found', () {
    final base = '${tmp.path}/cache';
    final cacheDir = withLib('$base/$mlxcTag');
    final chosen = resolveMlxDir(
      env: {'MLX_DART_CACHE': base},
      current: tmp,
    );
    expect(chosen?.path, cacheDir.path);
    expect(chosen?.path, mlxUserCacheDir({'MLX_DART_CACHE': base}).path);
  });

  test('user cache via default HOME/Library/Caches layout is found', () {
    final home = '${tmp.path}/home';
    final cacheDir = withLib('$home/Library/Caches/mlx-dart/$mlxcTag');
    final chosen = resolveMlxDir(
      env: {'HOME': home},
      current: tmp,
    );
    expect(chosen?.path, cacheDir.path);
  });

  test('repo walk-up finds native/lib from the package dir', () {
    final pkg = Directory('${tmp.path}/repo/packages/mlx')
      ..createSync(recursive: true);
    final libDir = withLib('${pkg.path}/native/lib');
    final chosen = resolveMlxDir(env: {}, current: pkg);
    expect(chosen?.path, libDir.path);
  });

  test('repo walk-up finds packages/mlx/native/lib from the repo root', () {
    final root = Directory('${tmp.path}/repo')..createSync(recursive: true);
    final libDir = withLib('${root.path}/packages/mlx/native/lib');
    final chosen = resolveMlxDir(env: {}, current: root);
    expect(chosen?.path, libDir.path);
  });

  test('MLX_C_LIB wins over the user cache', () {
    final envDir = withLib('${tmp.path}/env');
    final base = '${tmp.path}/cache';
    withLib('$base/$mlxcTag');
    final chosen = resolveMlxDir(
      env: {'MLX_C_LIB': '${envDir.path}/libmlxc.dylib', 'MLX_DART_CACHE': base},
      current: tmp,
    );
    expect(chosen?.path, envDir.path);
  });

  test('user cache wins over the repo walk-up', () {
    final base = '${tmp.path}/cache';
    final cacheDir = withLib('$base/$mlxcTag');
    final pkg = Directory('${tmp.path}/repo/packages/mlx')
      ..createSync(recursive: true);
    withLib('${pkg.path}/native/lib');
    final chosen = resolveMlxDir(
      env: {'MLX_DART_CACHE': base},
      current: pkg,
    );
    expect(chosen?.path, cacheDir.path);
  });

  test('nothing found returns null and records every attempt', () {
    final attempted = <String>[];
    final chosen = resolveMlxDir(
      env: {'MLX_DART_CACHE': '${tmp.path}/empty'},
      current: tmp,
      attempted: attempted,
    );
    expect(chosen, isNull);
    expect(attempted, isNotEmpty);
    expect(attempted.any((p) => p.contains(mlxcTag)), isTrue,
        reason: 'the user-cache candidate must be among the attempts');
    expect(attempted.last, '/opt/homebrew/lib',
        reason: 'homebrew is the last-resort candidate');
  });
}
