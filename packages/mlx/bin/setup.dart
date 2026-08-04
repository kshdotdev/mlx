// `dart run mlx:setup` — provision the native mlx-c artifacts for the `mlx`
// package into a user-level cache, so packages consumed from the pub cache work
// with no environment variables and no repo checkout.
//
// It resolves its OWN package root (`Isolate.resolvePackageUri`) to find the
// bundled FFI shim source that ships inside `native/shim/`, clones + builds the
// pinned `mlx-c` tag (single source of truth: `mlxcTag` in
// `lib/src/ffi/native_version.dart`), and installs the dylibs, `mlx.metallib`,
// the compiled shim, and a version manifest into
// `~/Library/Caches/mlx-dart/<tag>/` (override the base via `MLX_DART_CACHE`).
//
// The loader (`lib/src/ffi/library.dart`) searches that exact directory. This
// command is the pub-consumer counterpart to the repo-dev `tools/build_mlx_c.sh`
// (they build the same artifacts the same way; the script targets the in-repo
// `native/lib/` for `make setup`, this targets the user cache).
//
// Apple Silicon (arm64) only.
import 'dart:ffi' show Abi;
import 'dart:io';
import 'dart:isolate';

import 'package:mlx/src/ffi/native_version.dart'
    show mlxUserCacheDir, mlxcTag;

const _mlxcRepo = 'https://github.com/ml-explore/mlx-c.git';

const _libmlxc = 'libmlxc.dylib';
const _shim = 'libmlxc_dart_shim.dylib';
const _metallib = 'mlx.metallib';
const _manifest = '.mlx_c_version';

// The four artifacts the loader/validator requires colocated in the cache dir.
const _requiredArtifacts = [_libmlxc, _shim, _metallib, 'libmlx.dylib'];
const _artifactChecksumKeys = <String, String>{
  _libmlxc: 'libmlxc_sha256',
  _shim: 'libmlxc_dart_shim_sha256',
  'libmlx.dylib': 'libmlx_sha256',
  _metallib: 'mlx_metallib_sha256',
};

void _log(String msg) => stdout.writeln('\x1B[1;34m==>\x1B[0m $msg');
Never _die(String msg) {
  stderr.writeln('\x1B[1;31merror:\x1B[0m $msg');
  exit(1);
}

String _basename(String path) => path.split('/').last;

bool _hasCommand(String cmd) {
  try {
    return Process.runSync('/usr/bin/which', [cmd]).exitCode == 0;
  } catch (_) {
    return false;
  }
}

/// Runs a command with inherited stdio (streams output live) and hard-fails on
/// a non-zero exit.
Future<void> _run(String exe, List<String> args, {String? cwd}) async {
  final proc = await Process.start(
    exe,
    args,
    workingDirectory: cwd,
    mode: ProcessStartMode.inheritStdio,
  );
  final code = await proc.exitCode;
  if (code != 0) {
    _die('`$exe ${args.join(' ')}` failed (exit $code).');
  }
}

/// Runs a command capturing stdout; hard-fails on a non-zero exit.
String _capture(String exe, List<String> args, {String? cwd}) {
  final r = Process.runSync(exe, args, workingDirectory: cwd);
  if (r.exitCode != 0) {
    _die('`$exe ${args.join(' ')}` failed (exit ${r.exitCode}).\n'
        '${r.stderr}');
  }
  return r.stdout as String;
}

List<File> _findFiles(Directory root, bool Function(String name) match) {
  final out = <File>[];
  for (final e in root.listSync(recursive: true, followLinks: false)) {
    if (e is File && match(_basename(e.path))) out.add(e);
  }
  return out;
}

Future<int> main(List<String> args) async {
  final force = args.contains('--force') || args.contains('-f');
  if (args.contains('--help') || args.contains('-h')) {
    stdout.writeln('Provision the native mlx-c artifacts for the mlx package.\n\n'
        'Usage: dart run mlx:setup [--force]\n\n'
        '  --force, -f   Rebuild even if the cache is already up to date.\n\n'
        'Installs into \$MLX_DART_CACHE/<tag> (default '
        '~/Library/Caches/mlx-dart/<tag>).');
    return 0;
  }

  // --- Preflight -------------------------------------------------------------
  _log('Preflight checks');
  if (Abi.current() != Abi.macosArm64) {
    _die('This build requires macOS on Apple Silicon (arm64); detected '
        '${Abi.current()}.');
  }
  for (final cmd in const ['git', 'cmake', 'clang']) {
    if (!_hasCommand(cmd)) {
      final hint = switch (cmd) {
        'cmake' => " Install it (e.g. 'brew install cmake').",
        'clang' => ' Install the Xcode command line tools.',
        _ => '',
      };
      _die('$cmd not found in PATH.$hint');
    }
  }
  if (Process.runSync('xcode-select', ['-p']).exitCode != 0) {
    _die("Xcode command line tools not configured. Run 'xcode-select --install'.");
  }

  // --- Resolve the bundled shim source via this package's own URI -----------
  final mlxUri =
      await Isolate.resolvePackageUri(Uri.parse('package:mlx/mlx.dart'));
  if (mlxUri == null || mlxUri.scheme != 'file') {
    _die('Could not resolve package:mlx to a file path. Run this via '
        '`dart run mlx:setup` from a project that depends on mlx.');
  }
  // .../packages/mlx/lib/mlx.dart -> package root is the parent of lib/.
  final pkgRoot = File(mlxUri.toFilePath()).parent.parent;
  final shimSrc = File('${pkgRoot.path}/native/shim/mlxc_dart_shim.c');
  if (!shimSrc.existsSync()) {
    _die('Bundled shim source not found at ${shimSrc.path}. The mlx package '
        'looks incomplete (native/shim/ must ship with it).');
  }

  final env = Platform.environment;
  final prefix = mlxUserCacheDir(env); // <base>/<tag>
  final srcDir = Directory('${prefix.path}/src');
  final buildDir = Directory('${srcDir.path}/build');

  _log('mlx-c tag: $mlxcTag');
  _log('Cache dir: ${prefix.path}');

  // --- Idempotency check -----------------------------------------------------
  if (!force && _isUpToDate(prefix)) {
    _log('Native artifacts already present and pinned to $mlxcTag — nothing to '
        'do. Re-run with --force to rebuild.');
    _printSummary(prefix);
    return 0;
  }

  prefix.createSync(recursive: true);

  // --- Clone / update mlx-c --------------------------------------------------
  if (Directory('${srcDir.path}/.git').existsSync()) {
    _log('Updating existing mlx-c checkout in ${srcDir.path}');
    await _run('git', ['-C', srcDir.path, 'fetch', '--tags', '--force']);
  } else {
    _log('Cloning mlx-c into ${srcDir.path}');
    if (srcDir.existsSync()) srcDir.deleteSync(recursive: true);
    await _run('git', ['clone', _mlxcRepo, srcDir.path]);
  }
  await _run('git', ['-C', srcDir.path, 'checkout', mlxcTag]);

  // --- Configure + build -----------------------------------------------------
  _log('Configuring (CMake, Release, shared libs)');
  await _run('cmake', [
    '-S', srcDir.path,
    '-B', buildDir.path,
    '-DCMAKE_BUILD_TYPE=Release',
    '-DBUILD_SHARED_LIBS=ON',
    '-DMLX_C_BUILD_EXAMPLES=OFF',
  ]);

  _log('Building (this compiles all of MLX and takes several minutes)');
  await _run('cmake',
      ['--build', buildDir.path, '-j', '${Platform.numberOfProcessors}']);

  // --- Collect artifacts -----------------------------------------------------
  _log('Collecting artifacts into ${prefix.path}');
  final dylibs = _findFiles(buildDir, (n) => n.endsWith('.dylib'));
  if (dylibs.isEmpty) {
    _die('No .dylib was produced under ${buildDir.path} — the build did not '
        'emit shared libraries.');
  }
  final installedDylibs = <String>[];
  for (final d in dylibs) {
    final target = '${prefix.path}/${_basename(d.path)}';
    d.copySync(target);
    installedDylibs.add(target);
    _log('  copied ${_basename(d.path)}');
  }

  // mlx.metallib — MLX resolves Metal kernels from the dylib's directory at
  // runtime; a missing metallib is an opaque failure at the first eval.
  final metallibs = _findFiles(buildDir, (n) => n == _metallib);
  if (metallibs.isEmpty) {
    _die('$_metallib not found under ${buildDir.path}. It must sit beside the '
        'dylibs or MLX will fail at first eval. Aborting.');
  }
  metallibs.first.copySync('${prefix.path}/$_metallib');
  _log('  copied $_metallib');

  // --- install_name fixes: only the dylibs we installed into the cache -------
  // (Not a recursive scan: the src/ clone's build tree also holds dylibs.)
  for (final path in installedDylibs) {
    _capture('install_name_tool', ['-id', '@rpath/${_basename(path)}', path]);
  }
  final libmlxcPath = '${prefix.path}/$_libmlxc';
  if (File(libmlxcPath).existsSync()) {
    // libmlxc.dylib links libmlx.dylib as `@rpath/libmlx.dylib`, resolved by an
    // LC_RPATH into the build tree. Rewrite it to `@loader_path/libmlx.dylib`
    // (libmlx is colocated) so the artifacts are self-contained and survive the
    // src/ cleanup — matching what tools/build_mlx_c.sh does for the repo lib.
    final otool = _capture('otool', ['-L', libmlxcPath]);
    for (final line in otool.split('\n')) {
      final ref = line.trim().split(' ').first;
      if (ref.endsWith('/libmlx.dylib') && ref != '@loader_path/libmlx.dylib') {
        _log('  rewriting libmlxc.dylib ref $ref -> @loader_path/libmlx.dylib');
        _capture('install_name_tool',
            ['-change', ref, '@loader_path/libmlx.dylib', libmlxcPath]);
        break;
      }
    }
  }

  // --- Compile the bundled Dart FFI shim into the cache ----------------------
  _log('Compiling FFI shim ($_shim)');
  await _run('clang', [
    '-shared', '-fPIC',
    '-I', srcDir.path,
    '-L', prefix.path, '-lmlxc',
    '-Wl,-rpath,@loader_path',
    '-install_name', '@rpath/$_shim',
    '-o', '${prefix.path}/$_shim',
    shimSrc.path,
  ]);

  // --- Manifest --------------------------------------------------------------
  _log('Writing manifest (${prefix.path}/$_manifest)');
  _writeManifest(prefix, srcDir);

  // --- Verify + summary ------------------------------------------------------
  final missing =
      _requiredArtifacts.where((a) => !File('${prefix.path}/$a').existsSync());
  if (missing.isNotEmpty) {
    _die('Build finished but these expected artifacts are missing from '
        '${prefix.path}: ${missing.join(', ')}.');
  }

  // Reclaim the ~350 MB clone/build tree: idempotency keys off the manifest +
  // artifacts (not src/), and `--force` re-clones. Best-effort.
  if (srcDir.existsSync()) {
    try {
      srcDir.deleteSync(recursive: true);
    } catch (_) {/* leave it; not fatal */}
  }

  _log('Build complete.');
  _printSummary(prefix);
  return 0;
}

/// True when the cache already holds all artifacts pinned to [mlxcTag].
bool _isUpToDate(Directory prefix) {
  final manifest = File('${prefix.path}/$_manifest');
  if (!manifest.existsSync()) return false;
  final lines = manifest.readAsLinesSync();
  final pinned = lines
      .where((l) => l.startsWith('mlx_c_tag='))
      .map((l) => l.substring('mlx_c_tag='.length).trim())
      .firstOrNull;
  if (pinned != mlxcTag) return false;
  for (final entry in _artifactChecksumKeys.entries) {
    final artifact = File('${prefix.path}/${entry.key}');
    if (!artifact.existsSync()) return false;
    final expected = lines
        .where((l) => l.startsWith('${entry.value}='))
        .map((l) => l.substring(entry.value.length + 1).trim())
        .firstOrNull;
    if (expected == null || expected != _sha256(artifact)) return false;
  }
  return true;
}

void _writeManifest(Directory prefix, Directory srcDir) {
  final buf = StringBuffer()..writeln('mlx_c_tag=$mlxcTag');
  final core = _mlxCoreVersion(srcDir);
  if (core != null) buf.writeln('mlx_core_version=$core');
  for (final entry in _artifactChecksumKeys.entries) {
    final artifact = File('${prefix.path}/${entry.key}');
    if (artifact.existsSync()) {
      buf.writeln('${entry.value}=${_sha256(artifact)}');
    }
  }
  File('${prefix.path}/$_manifest').writeAsStringSync(buf.toString());
}

String _sha256(File file) =>
    _capture('shasum', ['-a', '256', file.path]).trim().split(' ').first;

/// Best-effort read of the MLX core version pinned by mlx-c's CMakeLists.txt.
String? _mlxCoreVersion(Directory srcDir) {
  final cmake = File('${srcDir.path}/CMakeLists.txt');
  if (!cmake.existsSync()) return null;
  final lines = cmake.readAsLinesSync();
  final ver = RegExp(r'v[0-9]+\.[0-9]+(\.[0-9]+)?');
  for (var i = 0; i < lines.length; i++) {
    if (lines[i].contains('ml-explore/mlx.git')) {
      for (var j = i; j < i + 3 && j < lines.length; j++) {
        final m = ver.firstMatch(lines[j]);
        if (m != null) return m.group(0);
      }
    }
  }
  return null;
}

void _printSummary(Directory prefix) {
  stdout.writeln('\nInstalled mlx native artifacts in:\n  ${prefix.path}');
  for (final a in [..._requiredArtifacts, _manifest]) {
    final f = File('${prefix.path}/$a');
    if (f.existsSync()) stdout.writeln('    $a');
  }
  stdout.writeln('\nThe loader finds these automatically — no MLX_C_LIB needed. '
      "You're ready to `import 'package:mlx/mlx.dart'`.");
}
