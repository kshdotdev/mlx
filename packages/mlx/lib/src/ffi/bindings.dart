import 'dart:ffi';

import 'library.dart';
import 'mlx_bindings.dart';

/// The process-wide mlx-c binding singleton. First access opens the dynamic
/// libraries and installs the shim's non-aborting error handler exactly once.
MlxBindings get b => _instance.bindings;

/// A [NativeFinalizer] over the shim's `mlxc_box_free`, used by [MlxArray] to
/// free boxed native arrays that are collected without an explicit dispose.
NativeFinalizer get mlxArrayFinalizer => _instance.finalizer;

class _Mlx {
  _Mlx(this.bindings, this.finalizer);
  final MlxBindings bindings;
  final NativeFinalizer finalizer;
}

final _Mlx _instance = _init();

_Mlx _init() {
  final libs = openMlxLibraries();

  // The generated bindings resolve every symbol through one lookup, but mlx_*
  // and mlxc_* live in separate dylibs. Try mlxc first (the vast majority of
  // symbols); fall back to the shim on ArgumentError (symbol not found).
  Pointer<T> lookup<T extends NativeType>(String name) {
    try {
      return libs.mlxc.lookup<T>(name);
    } on ArgumentError {
      return libs.shim.lookup<T>(name);
    }
  }

  final bindings = MlxBindings.fromLookup(lookup);
  // Replace mlx-c's default handler (which prints and aborts) with one that
  // captures the message so `check()` can raise a Dart MlxException instead.
  bindings.mlxc_shim_install_error_handler();

  final freePtr = libs.shim
      .lookup<NativeFunction<Void Function(Pointer<Void>)>>('mlxc_box_free');
  return _Mlx(bindings, NativeFinalizer(freePtr));
}
