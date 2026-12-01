#ifndef AETHERTTS_META_H_
#define AETHERTTS_META_H_

#include <cstdint>
#include <string>
#include <vector>

namespace aethertts {

struct AcousticStreamConfig {
  int32_t d_model = 256;
  int32_t chunk_size = 4;
  int32_t lookahead = 8;
  int32_t first_lookahead = 8;
  int32_t n_layers = 5;
  int32_t n_heads = 4;
  int32_t head_dim = 64;
  int32_t window_size = 48;
  int32_t conv_pad = 4;
  std::vector<int32_t> dur_pads;
  int32_t frame_pre_k_left = 4;
  int32_t frame_pre_lookahead = 2;
  std::vector<int32_t> f0_pads;
  std::vector<int32_t> energy_pads;
  std::vector<int32_t> fdec_pads;
};

struct VocoderStreamConfig {
  int32_t dim = 320;
  int32_t k_left = 6;
  int32_t lookahead = 4;
  int32_t harm_conv1_pad = 4;
  int32_t harm_conv2_pad = 8;
  std::vector<int32_t> block_pads;
  int32_t stream_mel_first_chunk = 7;
  int32_t stream_mel_chunk = 16;
};

struct QuantizationMeta {
  std::string scheme;           // "w8a32", "dynamic_balanced", etc. (empty if FP32/legacy)
  bool qad = false;             // true when exported from QAD checkpoints
  std::string weight_type;      // e.g. "int8_sym_per_channel"
  std::string activation_type;  // e.g. "fp32"
  std::string suffix = ".int8.onnx";
};

struct ModelMeta {
  std::string language = "bilingual";
  float default_speed = 1.0f;
  int32_t sample_rate = 24000;
  int32_t n_fft = 1024;
  int32_t hop_length = 256;
  int32_t n_mels = 100;
  std::vector<float> mel_mean;
  std::vector<std::string> vocab;
  AcousticStreamConfig acoustic;
  VocoderStreamConfig vocoder;
  bool has_vocoder = false;
  QuantizationMeta quantization;
};

// Loads and parses onnx_meta.json with zero external JSON dependencies.
// Throws std::runtime_error on I/O or format error.
ModelMeta LoadModelMeta(const std::string& meta_json_path);

}  // namespace aethertts

#endif  // AETHERTTS_META_H_
