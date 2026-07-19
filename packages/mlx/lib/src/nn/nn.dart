/// The neural-network layer: the [Module] base plus the MLXNN-equivalent
/// layers whose registered parameter names match MLX-converted checkpoint keys
/// 1:1. All layer semantics mirror python `mlx.nn` (the golden oracle).
library;

export 'activations.dart' show elu, gelu, geluApprox, relu, silu;
export 'cache.dart' show KvCacheSimple;
export 'conv.dart' show Conv1d, Conv2d;
export 'embedding.dart' show Embedding, EmbeddingLike;
export 'linear.dart' show Linear, LinearLike;
export 'module.dart' show Module;
export 'norm.dart' show BatchNorm, LayerNorm;
export 'quantization_config.dart'
    show
        Quantization,
        PerLayerQuantization,
        QuantizationContext,
        parseQuantization,
        quantizeModel,
        validateQuantizedWeights;
export 'quantized.dart' show QuantizedLinear, QuantizedEmbedding;
export 'rnn.dart' show LSTM;
