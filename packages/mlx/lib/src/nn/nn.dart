/// The neural-network layer: the [Module] base plus the MLXNN-equivalent
/// layers whose registered parameter names match MLX-converted checkpoint keys
/// 1:1. All layer semantics mirror python `mlx.nn` (the golden oracle).
library;

export 'module.dart' show Module;
