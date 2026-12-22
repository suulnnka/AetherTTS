#ifndef AETHERTTS_STREAMING_ENGINE_H_
#define AETHERTTS_STREAMING_ENGINE_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "aethertts/lexicon_frontend.h"
#include "aethertts/meta.h"

namespace aethertts {

struct EngineOptions {
  std::string model_dir;
  std::string lexicon_dir;
  bool use_int8 = true;
  // W8A8 (opt-in): run the W8A32 INT8 weights through ONNX Runtime's int8 GEMM with
  // dynamically quantized activations instead of folding them back to FP32. Cuts resident
  // memory by roughly a third, but the output is no longer numerically equivalent to FP32.
  bool int8_activations = false;
  int32_t num_threads = 2;
  std::string provider = "cpu";
};

struct StreamStats {
  int64_t total_phonemes = 0;
  int64_t committed_phonemes = 0;
  int64_t uncommitted_phonemes = 0;
  int64_t total_frames = 0;
  int64_t total_samples = 0;
  int64_t speculative_emits = 0;
  int64_t patches_applied = 0;
  int64_t patches_clipped_by_commit = 0;
  double ttfa_ms = 0.0;
  double total_ms = 0.0;
};

// Audio chunk callback: returns true to continue, false to cancel.
using AudioChunkCallback = std::function<bool(const float* samples,
                                              int32_t n_samples,
                                              bool is_final)>;

// FP32 Hann-squared overlap-add buffer matching StreamingISTFTHead.forward_step.
class StreamingOLA {
 public:
  StreamingOLA(int32_t n_fft, int32_t hop_length);
  void Reset();
  // time_frames: row-major [n_frames, n_fft]
  std::vector<float> Push(const float* time_frames,
                          int32_t n_frames,
                          bool is_final);

 private:
  int32_t n_fft_;
  int32_t hop_length_;
  int32_t pad_;
  int32_t left_trim_;
  std::vector<float> w2_;
  std::vector<float> ola_out_;
  std::vector<float> ola_env_;
  int32_t trim_remaining_ = 0;
};

// Reusable engine holding ONNX Runtime sessions and static LexiconFrontend.
class AetherEngine {
 public:
  explicit AetherEngine(const EngineOptions& opts);
  ~AetherEngine();

  AetherEngine(const AetherEngine&) = delete;
  AetherEngine& operator=(const AetherEngine&) = delete;

  const ModelMeta& meta() const { return meta_; }
  const LexiconFrontend& frontend() const { return frontend_; }
  // "w8a32_qad", "w8a32", "w8a8_qad", "w8a8", "int8", or "fp32".
  const std::string& quantization_scheme() const { return quantization_scheme_; }

  std::vector<float> Synthesize(const std::string& utf8_text,
                                float speed = 1.0f) const;

  struct Impl;
  const Impl& impl() const { return *impl_; }

 private:
  ModelMeta meta_;
  LexiconFrontend frontend_;
  std::string quantization_scheme_ = "fp32";
  std::unique_ptr<Impl> impl_;
};

// Per-utterance bidirectional streaming session supporting zero-delay
// speculative PushText + uncommitted lookahead PatchPhonemes.
class AetherStream {
 public:
  AetherStream(const AetherEngine& engine, float speed = 1.0f);
  ~AetherStream();

  void Reset(float speed = 1.0f);

  // Push incremental UTF-8 text (zero CJK frontend delay, speculative + patch).
  void PushText(const std::string& utf8_text, const AudioChunkCallback& cb);

  // Flush <eos> and drain all remaining audio.
  void Finish(const AudioChunkCallback& cb);

  // Low-level phoneme push & uncommitted lookahead patch APIs.
  void PushPhonemes(const int64_t* phoneme_ids,
                    const int64_t* lang_ids,
                    const int64_t* boundary_ids,
                    int32_t count,
                    const AudioChunkCallback& cb);

  void PatchPhonemes(int64_t from_global_idx,
                     const int64_t* phoneme_ids,
                     const int64_t* lang_ids,
                     const int64_t* boundary_ids,
                     int32_t count,
                     const AudioChunkCallback& cb);

  StreamStats GetStats() const;

 private:
  struct State;
  void AdvancePipeline(bool is_final, const AudioChunkCallback& cb);

  const AetherEngine& engine_;
  float speed_ = 1.0f;
  SpeculativeStreamingFrontend streaming_fe_;
  std::unique_ptr<State> state_;
};

}  // namespace aethertts

#endif  // AETHERTTS_STREAMING_ENGINE_H_
