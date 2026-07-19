/// PocketTTS configuration parsing (`config.json`).
///
/// Dart port of `PocketTTSConfig.swift` / python `config.py`. Parses the
/// `mlx-community/pocket-tts` `config.json` into typed structs; field names
/// mirror the JSON keys. Only the fields the port actually consumes are
/// modelled.
library;

import 'dart:convert';

/// `flow_lm.flow`.
class PocketFlowConfig {
  const PocketFlowConfig({required this.dim, required this.depth});
  final int dim;
  final int depth;

  factory PocketFlowConfig.fromJson(Map<String, Object?> j) => PocketFlowConfig(
        dim: (j['dim'] as num).toInt(),
        depth: (j['depth'] as num).toInt(),
      );
}

/// `flow_lm.transformer` (the backbone).
class PocketBackboneConfig {
  const PocketBackboneConfig({
    required this.hiddenScale,
    required this.maxPeriod,
    required this.dModel,
    required this.numHeads,
    required this.numLayers,
  });
  final int hiddenScale;
  final double maxPeriod;
  final int dModel;
  final int numHeads;
  final int numLayers;

  int get dimFeedforward => hiddenScale * dModel;

  factory PocketBackboneConfig.fromJson(Map<String, Object?> j) =>
      PocketBackboneConfig(
        hiddenScale: (j['hidden_scale'] as num).toInt(),
        maxPeriod: (j['max_period'] as num).toDouble(),
        dModel: (j['d_model'] as num).toInt(),
        numHeads: (j['num_heads'] as num).toInt(),
        numLayers: (j['num_layers'] as num).toInt(),
      );
}

/// `flow_lm.lookup_table`.
class PocketLookupTableConfig {
  const PocketLookupTableConfig({
    required this.dim,
    required this.nBins,
    required this.tokenizer,
    required this.tokenizerPath,
  });
  final int dim;
  final int nBins;
  final String tokenizer;
  final String tokenizerPath;

  factory PocketLookupTableConfig.fromJson(Map<String, Object?> j) =>
      PocketLookupTableConfig(
        dim: (j['dim'] as num).toInt(),
        nBins: (j['n_bins'] as num).toInt(),
        tokenizer: (j['tokenizer'] as String?) ?? 'sentencepiece',
        tokenizerPath: (j['tokenizer_path'] as String?) ?? '',
      );
}

/// `flow_lm`.
class PocketFlowLMConfig {
  const PocketFlowLMConfig({
    required this.dtype,
    required this.flow,
    required this.transformer,
    required this.lookupTable,
  });
  final String? dtype;
  final PocketFlowConfig flow;
  final PocketBackboneConfig transformer;
  final PocketLookupTableConfig lookupTable;

  factory PocketFlowLMConfig.fromJson(Map<String, Object?> j) => PocketFlowLMConfig(
        dtype: j['dtype'] as String?,
        flow: PocketFlowConfig.fromJson((j['flow'] as Map).cast()),
        transformer:
            PocketBackboneConfig.fromJson((j['transformer'] as Map).cast()),
        lookupTable:
            PocketLookupTableConfig.fromJson((j['lookup_table'] as Map).cast()),
      );
}

/// `mimi.seanet`.
class PocketSeanetConfig {
  const PocketSeanetConfig({
    required this.dimension,
    required this.channels,
    required this.nFilters,
    required this.nResidualLayers,
    required this.ratios,
    required this.kernelSize,
    required this.residualKernelSize,
    required this.lastKernelSize,
    required this.dilationBase,
    required this.padMode,
    required this.compress,
  });
  final int dimension;
  final int channels;
  final int nFilters;
  final int nResidualLayers;
  final List<int> ratios;
  final int kernelSize;
  final int residualKernelSize;
  final int lastKernelSize;
  final int dilationBase;
  final String padMode;
  final int compress;

  factory PocketSeanetConfig.fromJson(Map<String, Object?> j) => PocketSeanetConfig(
        dimension: (j['dimension'] as num).toInt(),
        channels: (j['channels'] as num).toInt(),
        nFilters: (j['n_filters'] as num).toInt(),
        nResidualLayers: (j['n_residual_layers'] as num).toInt(),
        ratios: (j['ratios'] as List).map((e) => (e as num).toInt()).toList(),
        kernelSize: (j['kernel_size'] as num).toInt(),
        residualKernelSize: (j['residual_kernel_size'] as num).toInt(),
        lastKernelSize: (j['last_kernel_size'] as num).toInt(),
        dilationBase: (j['dilation_base'] as num).toInt(),
        padMode: (j['pad_mode'] as String?) ?? 'constant',
        compress: (j['compress'] as num).toInt(),
      );
}

/// `mimi.transformer`.
class PocketMimiTransformerConfig {
  const PocketMimiTransformerConfig({
    required this.dModel,
    required this.inputDimension,
    required this.outputDimensions,
    required this.numHeads,
    required this.numLayers,
    required this.layerScale,
    required this.context,
    required this.dimFeedforward,
    required this.maxPeriod,
  });
  final int dModel;
  final int inputDimension;
  final List<int> outputDimensions;
  final int numHeads;
  final int numLayers;
  final double layerScale;
  final int context;
  final int dimFeedforward;
  final double maxPeriod;

  factory PocketMimiTransformerConfig.fromJson(Map<String, Object?> j) =>
      PocketMimiTransformerConfig(
        dModel: (j['d_model'] as num).toInt(),
        inputDimension: (j['input_dimension'] as num).toInt(),
        outputDimensions:
            (j['output_dimensions'] as List).map((e) => (e as num).toInt()).toList(),
        numHeads: (j['num_heads'] as num).toInt(),
        numLayers: (j['num_layers'] as num).toInt(),
        layerScale: (j['layer_scale'] as num).toDouble(),
        context: (j['context'] as num).toInt(),
        dimFeedforward: (j['dim_feedforward'] as num).toInt(),
        maxPeriod: (j['max_period'] as num).toDouble(),
      );
}

/// `mimi.quantizer`.
class PocketQuantizerConfig {
  const PocketQuantizerConfig(
      {required this.dimension, required this.outputDimension});
  final int dimension;
  final int outputDimension;

  factory PocketQuantizerConfig.fromJson(Map<String, Object?> j) =>
      PocketQuantizerConfig(
        dimension: (j['dimension'] as num).toInt(),
        outputDimension: (j['output_dimension'] as num).toInt(),
      );
}

/// `mimi`.
class PocketMimiConfig {
  const PocketMimiConfig({
    required this.dtype,
    required this.sampleRate,
    required this.channels,
    required this.frameRate,
    required this.seanet,
    required this.transformer,
    required this.quantizer,
  });
  final String? dtype;
  final int sampleRate;
  final int channels;
  final double frameRate;
  final PocketSeanetConfig seanet;
  final PocketMimiTransformerConfig transformer;
  final PocketQuantizerConfig quantizer;

  factory PocketMimiConfig.fromJson(Map<String, Object?> j) => PocketMimiConfig(
        dtype: j['dtype'] as String?,
        sampleRate: (j['sample_rate'] as num).toInt(),
        channels: (j['channels'] as num).toInt(),
        frameRate: (j['frame_rate'] as num).toDouble(),
        seanet: PocketSeanetConfig.fromJson((j['seanet'] as Map).cast()),
        transformer:
            PocketMimiTransformerConfig.fromJson((j['transformer'] as Map).cast()),
        quantizer: PocketQuantizerConfig.fromJson((j['quantizer'] as Map).cast()),
      );
}

/// The top-level PocketTTS `config.json`.
class PocketTtsConfig {
  const PocketTtsConfig({
    required this.modelType,
    required this.flowLM,
    required this.mimi,
  });
  final String modelType;
  final PocketFlowLMConfig flowLM;
  final PocketMimiConfig mimi;

  /// The FlowLM latent dimension (= `mimi.quantizer.dimension`).
  int get latentDim => mimi.quantizer.dimension;

  factory PocketTtsConfig.fromJson(Map<String, Object?> j) => PocketTtsConfig(
        modelType: (j['model_type'] as String?) ?? 'pocket_tts',
        flowLM: PocketFlowLMConfig.fromJson((j['flow_lm'] as Map).cast()),
        mimi: PocketMimiConfig.fromJson((j['mimi'] as Map).cast()),
      );

  factory PocketTtsConfig.parse(String jsonText) =>
      PocketTtsConfig.fromJson((jsonDecode(jsonText) as Map).cast<String, Object?>());
}
