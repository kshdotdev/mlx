import 'dart:io';
import 'dart:typed_data';

import 'package:mlx_audio/mlx_audio.dart';
// encodeWavFloat32 (bytes variant) is internal; the barrel exports writeWavFloat32.
import 'package:mlx_audio/src/core/audio_io.dart' show encodeWavFloat32;
import 'package:test/test.dart';

String _ascii(ByteData b, int off) =>
    String.fromCharCodes(<int>[for (var i = 0; i < 4; i++) b.getUint8(off + i)]);

void main() {
  test('encodeWavFloat32 writes a canonical format-3 header', () {
    final samples = Float32List.fromList(<double>[0.0, 0.5, -1.0, 0.25]);
    final bytes = encodeWavFloat32(samples, 24000);
    final b = ByteData.sublistView(bytes);

    expect(_ascii(b, 0), 'RIFF');
    expect(b.getUint32(4, Endian.little), 36 + samples.length * 4); // ChunkSize
    expect(_ascii(b, 8), 'WAVE');
    expect(_ascii(b, 12), 'fmt ');
    expect(b.getUint32(16, Endian.little), 16); // Subchunk1Size
    expect(b.getUint16(20, Endian.little), 3); // IEEE float
    expect(b.getUint16(22, Endian.little), 1); // mono
    expect(b.getUint32(24, Endian.little), 24000); // sample rate
    expect(b.getUint32(28, Endian.little), 24000 * 4); // byte rate
    expect(b.getUint16(32, Endian.little), 4); // block align
    expect(b.getUint16(34, Endian.little), 32); // bits per sample
    expect(_ascii(b, 36), 'data');
    expect(b.getUint32(40, Endian.little), samples.length * 4); // data size
    expect(bytes.length, 44 + samples.length * 4);
  });

  test('data bytes round-trip exactly with no normalization/clipping', () {
    // Includes out-of-[-1,1] and tiny values — must survive verbatim.
    final samples =
        Float32List.fromList(<double>[0.0, 2.5, -3.0, 1e-7, 1.0, -1.0]);
    final bytes = encodeWavFloat32(samples, 48000);
    final b = ByteData.sublistView(bytes);
    for (var i = 0; i < samples.length; i++) {
      expect(b.getFloat32(44 + i * 4, Endian.little), samples[i]);
    }
  });

  test('writeWavFloat32 round-trips through the wav-package reader', () async {
    final dir = Directory.systemTemp.createTempSync('mlx_wav_');
    try {
      final path = '${dir.path}/tone.wav';
      final samples = Float32List(64);
      for (var i = 0; i < samples.length; i++) {
        samples[i] = 0.9 * (i.isEven ? 1 : -1) * (i / samples.length);
      }
      writeWavFloat32(path, samples, 22050);

      final audio = await loadAudio(path);
      expect(audio.sampleRate, 22050);
      expect(audio.samples.length, samples.length);
      for (var i = 0; i < samples.length; i++) {
        expect(audio.samples[i], closeTo(samples[i], 1e-6));
      }
    } finally {
      dir.deleteSync(recursive: true);
    }
  });
}
