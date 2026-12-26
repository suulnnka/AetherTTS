#include "aethertts/streaming_engine.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace aethertts {
namespace {

constexpr double kPi = 3.14159265358979323846;

namespace fs = std::filesystem;

bool EndsWith(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() &&
         s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

std::string ResolveModelPath(const std::string& dir,
                             const std::string& stem,
                             bool use_int8) {
  fs::path base(dir);
  if (use_int8) {
    fs::path w8_p = base / (stem + ".w8a32.onnx");
    if (fs::exists(w8_p)) return w8_p.string();
    fs::path int8_p = base / (stem + ".int8.onnx");
    if (fs::exists(int8_p)) return int8_p.string();
  }
  fs::path fp32_p = base / (stem + ".onnx");
  if (!fs::exists(fp32_p)) {
    throw std::runtime_error("ONNX model not found: " + fp32_p.string());
  }
  return fp32_p.string();
}

std::vector<std::string> GetInputNames(const Ort::Session& sess) {
  Ort::AllocatorWithDefaultOptions alloc;
  size_t n = sess.GetInputCount();
  std::vector<std::string> names;
  names.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    auto p = sess.GetInputNameAllocated(i, alloc);
    names.emplace_back(p.get());
  }
  return names;
}

std::vector<std::string> GetOutputNames(const Ort::Session& sess) {
  Ort::AllocatorWithDefaultOptions alloc;
  size_t n = sess.GetOutputCount();
  std::vector<std::string> names;
  names.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    auto p = sess.GetOutputNameAllocated(i, alloc);
    names.emplace_back(p.get());
  }
  return names;
}

// Helper for 2D channel-major [n_mels, T] buffer operations
struct MelBuffer {
  int32_t n_mels = 0;
  int32_t frames = 0;
  // Stored as [n_mels][frames] (row-major [1, n_mels, frames])
  std::vector<float> data;

  void Reset(int32_t mels) {
    n_mels = mels;
    frames = 0;
    data.clear();
  }

  void Append(const float* src, int32_t add_frames) {
    if (add_frames <= 0) return;
    int32_t new_frames = frames + add_frames;
    std::vector<float> next(static_cast<size_t>(n_mels) * new_frames);
    for (int32_t m = 0; m < n_mels; ++m) {
      float* dst_row = next.data() + static_cast<size_t>(m) * new_frames;
      if (frames > 0) {
        std::memcpy(dst_row, data.data() + static_cast<size_t>(m) * frames,
                    static_cast<size_t>(frames) * sizeof(float));
      }
      std::memcpy(dst_row + frames,
                  src + static_cast<size_t>(m) * add_frames,
                  static_cast<size_t>(add_frames) * sizeof(float));
    }
    data.swap(next);
    frames = new_frames;
  }

  void AppendRepeatCol(const std::vector<float>& col, int32_t count) {
    if (count <= 0) return;
    int32_t new_frames = frames + count;
    std::vector<float> next(static_cast<size_t>(n_mels) * new_frames);
    for (int32_t m = 0; m < n_mels; ++m) {
      float* dst_row = next.data() + static_cast<size_t>(m) * new_frames;
      if (frames > 0) {
        std::memcpy(dst_row, data.data() + static_cast<size_t>(m) * frames,
                    static_cast<size_t>(frames) * sizeof(float));
      }
      std::fill(dst_row + frames, dst_row + new_frames, col[m]);
    }
    data.swap(next);
    frames = new_frames;
  }

  // Extract first `take` frames into `dst` (appending to dst) and remove from front
  void PopFrontInto(int32_t take, MelBuffer& dst) {
    take = std::min(take, frames);
    if (take <= 0) return;
    int32_t rem = frames - take;
    int32_t dst_new = dst.frames + take;
    std::vector<float> next_dst(static_cast<size_t>(n_mels) * dst_new);
    std::vector<float> next_self(static_cast<size_t>(n_mels) * rem);
    for (int32_t m = 0; m < n_mels; ++m) {
      float* d_row = next_dst.data() + static_cast<size_t>(m) * dst_new;
      const float* s_row = data.data() + static_cast<size_t>(m) * frames;
      if (dst.frames > 0) {
        std::memcpy(d_row, dst.data.data() + static_cast<size_t>(m) * dst.frames,
                    static_cast<size_t>(dst.frames) * sizeof(float));
      }
      std::memcpy(d_row + dst.frames, s_row,
                  static_cast<size_t>(take) * sizeof(float));
      if (rem > 0) {
        std::memcpy(next_self.data() + static_cast<size_t>(m) * rem,
                    s_row + take, static_cast<size_t>(rem) * sizeof(float));
      }
    }
    dst.data.swap(next_dst);
    dst.frames = dst_new;
    data.swap(next_self);
    frames = rem;
  }

  void KeepLast(int32_t keep) {
    if (keep <= 0) {
      frames = 0;
      data.clear();
      return;
    }
    if (frames <= keep) return;
    int32_t drop = frames - keep;
    std::vector<float> next(static_cast<size_t>(n_mels) * keep);
    for (int32_t m = 0; m < n_mels; ++m) {
      std::memcpy(next.data() + static_cast<size_t>(m) * keep,
                  data.data() + static_cast<size_t>(m) * frames + drop,
                  static_cast<size_t>(keep) * sizeof(float));
    }
    data.swap(next);
    frames = keep;
  }
};

}  // namespace

// ============================================================================
// StreamingOLA
// ============================================================================

StreamingOLA::StreamingOLA(int32_t n_fft, int32_t hop_length)
    : n_fft_(n_fft),
      hop_length_(hop_length),
      pad_(n_fft - hop_length),
      left_trim_(n_fft / 2),
      w2_(static_cast<size_t>(n_fft)) {
  for (int32_t i = 0; i < n_fft; ++i) {
    double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) /
                                     static_cast<double>(n_fft)));
    float wf = static_cast<float>(w);
    w2_[i] = wf * wf;
  }
  Reset();
}

void StreamingOLA::Reset() {
  ola_out_.assign(static_cast<size_t>(pad_), 0.0f);
  ola_env_.assign(static_cast<size_t>(pad_), 0.0f);
  trim_remaining_ = left_trim_;
}

std::vector<float> StreamingOLA::Push(const float* time_frames,
                                      int32_t n_frames,
                                      bool is_final) {
  if (n_frames == 0 && !is_final) return {};
  const int32_t out_len = n_frames * hop_length_ + pad_;
  std::vector<float> out(static_cast<size_t>(out_len), 0.0f);
  std::vector<float> env(static_cast<size_t>(out_len), 0.0f);
  std::copy(ola_out_.begin(), ola_out_.end(), out.begin());
  std::copy(ola_env_.begin(), ola_env_.end(), env.begin());

  for (int32_t m = 0; m < n_frames; ++m) {
    const int32_t st = m * hop_length_;
    const float* frame = time_frames + static_cast<size_t>(m) * n_fft_;
    for (int32_t k = 0; k < n_fft_; ++k) {
      out[st + k] += frame[k];
      env[st + k] += w2_[k];
    }
  }

  const int32_t emit_end = n_frames * hop_length_;
  const int32_t trim_rem = trim_remaining_;
  std::vector<float> wav;

  if (is_final) {
    const int32_t tail_end = emit_end + left_trim_;
    if (tail_end > trim_rem) {
      wav.resize(static_cast<size_t>(tail_end - trim_rem));
      for (int32_t i = trim_rem; i < tail_end; ++i) {
        wav[i - trim_rem] = out[i] / std::max(env[i], 1e-6f);
      }
    }
    Reset();
    return wav;
  }

  if (emit_end <= trim_rem) {
    trim_remaining_ = trim_rem - emit_end;
  } else {
    wav.resize(static_cast<size_t>(emit_end - trim_rem));
    for (int32_t i = trim_rem; i < emit_end; ++i) {
      wav[i - trim_rem] = out[i] / std::max(env[i], 1e-6f);
    }
    trim_remaining_ = 0;
  }

  std::copy(out.begin() + emit_end, out.begin() + emit_end + pad_,
            ola_out_.begin());
  std::copy(env.begin() + emit_end, env.begin() + emit_end + pad_,
            ola_env_.begin());
  return wav;
}

// ============================================================================
// AetherEngine
// ============================================================================

struct AetherEngine::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "AetherTTS"};
  Ort::MemoryInfo mem_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::unique_ptr<Ort::Session> text_sess;
  std::unique_ptr<Ort::Session> frame_sess;
  std::unique_ptr<Ort::Session> voc_sess;

  std::vector<std::string> text_in_names;
  std::vector<std::string> text_out_names;
  std::vector<std::string> frame_in_names;
  std::vector<std::string> frame_out_names;
  std::vector<std::string> voc_in_names;
  std::vector<std::string> voc_out_names;
};

AetherEngine::AetherEngine(const EngineOptions& opts)
    : impl_(std::make_unique<Impl>()) {
  if (opts.model_dir.empty()) {
    throw std::runtime_error("model_dir must not be empty");
  }
#if defined(__GLIBC__)
  // glibc raises its mmap threshold whenever a large mmapped block is freed; after that the
  // model-loading transients (protobuf buffers, constant-folded weights, graph copies) come
  // from the brk heap and stay resident once freed. Pin both thresholds so those blocks are
  // unmapped on free instead. Process-wide; no-op with other libcs.
  mallopt(M_MMAP_THRESHOLD, 128 * 1024);
  mallopt(M_TRIM_THRESHOLD, 128 * 1024);
#endif
  fs::path model_dir(opts.model_dir);
  meta_ = LoadModelMeta((model_dir / "onnx_meta.json").string());

  std::string lex_dir = opts.lexicon_dir.empty()
                            ? (model_dir / "lexicon").string()
                            : opts.lexicon_dir;
  frontend_.Load(meta_.vocab, lex_dir, meta_.language);

  std::string text_path = ResolveModelPath(opts.model_dir, "text_step", opts.use_int8);
  std::string frame_path = ResolveModelPath(opts.model_dir, "frame_step", opts.use_int8);
  std::string voc_path;
  if (meta_.has_vocoder) {
    voc_path = ResolveModelPath(opts.model_dir, "vocoder_step", opts.use_int8);
  }

  bool loaded_quant = EndsWith(text_path, ".int8.onnx") || EndsWith(text_path, ".w8a32.onnx");
  bool is_w8a32 = loaded_quant && (meta_.quantization.scheme == "w8a32" ||
                                   EndsWith(text_path, ".w8a32.onnx"));
  if (is_w8a32) {
    if (opts.int8_activations) {
      quantization_scheme_ = meta_.quantization.qad ? "w8a8_qad" : "w8a8";
    } else {
      quantization_scheme_ = meta_.quantization.qad ? "w8a32_qad" : "w8a32";
    }
  } else if (loaded_quant) {
    quantization_scheme_ = "int8";
  } else {
    quantization_scheme_ = "fp32";
  }

  Ort::SessionOptions sess_opts;
  int32_t threads = opts.num_threads > 0 ? opts.num_threads : 2;
  sess_opts.SetIntraOpNumThreads(threads);
  sess_opts.SetInterOpNumThreads(1);
  sess_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  // ORT's memory-pattern optimization targets static shapes; with the streaming graphs'
  // dynamic window lengths it only adds session bookkeeping.
  sess_opts.DisableMemPattern();
  if (is_w8a32 && !opts.int8_activations) {
    // Enable ORT constant-folding of DequantizeLinear(const_int8) into fused FP32 kernels.
    // With int8 activations the QDQ handling is left on instead, so ORT keeps the int8
    // weights and pairs them with DynamicQuantizeLinear + int8 MatMul (W8A8).
    sess_opts.AddConfigEntry("session.disable_quant_qdq", "1");
  }

  impl_->text_sess = std::make_unique<Ort::Session>(impl_->env, text_path.c_str(), sess_opts);
  impl_->frame_sess = std::make_unique<Ort::Session>(impl_->env, frame_path.c_str(), sess_opts);
  impl_->text_in_names = GetInputNames(*impl_->text_sess);
  impl_->text_out_names = GetOutputNames(*impl_->text_sess);
  impl_->frame_in_names = GetInputNames(*impl_->frame_sess);
  impl_->frame_out_names = GetOutputNames(*impl_->frame_sess);

  if (meta_.has_vocoder) {
    impl_->voc_sess = std::make_unique<Ort::Session>(impl_->env, voc_path.c_str(), sess_opts);
    impl_->voc_in_names = GetInputNames(*impl_->voc_sess);
    impl_->voc_out_names = GetOutputNames(*impl_->voc_sess);
  }
}

AetherEngine::~AetherEngine() = default;

std::vector<float> AetherEngine::Synthesize(const std::string& utf8_text,
                                            float speed) const {
  AetherStream stream(*this, speed);
  std::vector<float> wav;
  auto cb = [&](const float* samples, int32_t n, bool) {
    if (n > 0) wav.insert(wav.end(), samples, samples + n);
    return true;
  };
  stream.PushText(utf8_text, cb);
  stream.Finish(cb);
  return wav;
}

// ============================================================================
// AetherStream
// ============================================================================

struct AetherStream::State {
  // Uncommitted phoneme buffer corresponding to global indices
  // [committed_phonemes, committed_phonemes + p_buf.size())
  std::vector<int64_t> p_buf;
  std::vector<int64_t> l_buf;
  std::vector<int64_t> b_buf;
  int64_t committed_phonemes = 0;

  // Recurrent ONNX Runtime states (zero-copy Ort::Value ownership!)
  // Keyed by input tensor name (e.g. "past_len", "k_cache_0", ...)
  std::unordered_map<std::string, Ort::Value> text_st;
  std::unordered_map<std::string, Ort::Value> frame_st;
  std::unordered_map<std::string, Ort::Value> voc_st;

  // Backing storage for initial zero tensors (until first ORT output replaces them)
  std::vector<std::vector<float>> init_f32_storage;
  std::vector<std::vector<int64_t>> init_i64_storage;
  std::vector<std::vector<double>> init_f64_storage;

  // Stage 1 -> Stage 2 frame hidden buffer: [F_buf, D]
  std::vector<float> h_frame_buf;
  int32_t h_frame_count = 0;

  // Stage 2 -> Stage 3 mel buffers: [n_mels, T]
  MelBuffer mel_ctx;
  MelBuffer mel_pending;
  bool first_emitted = false;
  bool cancelled = false;
  bool used_text_frontend = false;

  std::unique_ptr<StreamingOLA> ola;

  // Metrics
  int64_t total_frames = 0;
  int64_t total_samples = 0;
  int64_t patches_applied = 0;
  int64_t patches_clipped_engine = 0;
  bool started = false;
  bool has_ttfa = false;
  std::chrono::steady_clock::time_point t_start;
  double ttfa_ms = 0.0;
  double total_ms = 0.0;
};

AetherStream::AetherStream(const AetherEngine& engine, float speed)
    : engine_(engine),
      speed_(speed),
      streaming_fe_(engine.frontend(), engine.meta().language),
      state_(std::make_unique<State>()) {
  Reset(speed);
}

AetherStream::~AetherStream() = default;

void AetherStream::Reset(float speed) {
  float base_speed = speed > 0.0f ? speed : 1.0f;
  float def_speed = engine_.meta().default_speed > 0.0f ? engine_.meta().default_speed : 1.0f;
  speed_ = base_speed * def_speed;
  streaming_fe_.Reset();

  auto& st = *state_;
  st.p_buf.clear();
  st.l_buf.clear();
  st.b_buf.clear();
  st.committed_phonemes = 0;
  st.text_st.clear();
  st.frame_st.clear();
  st.voc_st.clear();
  st.init_f32_storage.clear();
  st.init_i64_storage.clear();
  st.init_f64_storage.clear();

  const auto& meta = engine_.meta();
  const auto& ac = meta.acoustic;
  const auto& mem = engine_.impl().mem_info;

  auto make_f32 = [&](const std::vector<int64_t>& shape, float fill = 0.0f) {
    size_t sz = 1;
    for (auto d : shape) sz *= static_cast<size_t>(d);
    st.init_f32_storage.emplace_back(sz, fill);
    auto& buf = st.init_f32_storage.back();
    return Ort::Value::CreateTensor<float>(mem, buf.data(), buf.size(),
                                           shape.data(), shape.size());
  };
  auto make_i64 = [&](const std::vector<int64_t>& shape, int64_t fill = 0) {
    size_t sz = 1;
    for (auto d : shape) sz *= static_cast<size_t>(d);
    st.init_i64_storage.emplace_back(sz, fill);
    auto& buf = st.init_i64_storage.back();
    return Ort::Value::CreateTensor<int64_t>(mem, buf.data(), buf.size(),
                                             shape.data(), shape.size());
  };
  auto make_f64 = [&](const std::vector<int64_t>& shape, double fill = 0.0) {
    size_t sz = 1;
    for (auto d : shape) sz *= static_cast<size_t>(d);
    st.init_f64_storage.emplace_back(sz, fill);
    auto& buf = st.init_f64_storage.back();
    return Ort::Value::CreateTensor<double>(mem, buf.data(), buf.size(),
                                            shape.data(), shape.size());
  };

  // Reserve storage vectors so pointers inside Ort::Value never invalidate
  st.init_f32_storage.reserve(64);
  st.init_i64_storage.reserve(4);
  st.init_f64_storage.reserve(4);

  // Text states
  st.text_st.emplace("past_len", make_i64({1}, 0));
  for (int32_t i = 0; i < ac.n_layers; ++i) {
    st.text_st.emplace("k_cache_" + std::to_string(i),
                       make_f32({1, ac.n_heads, ac.window_size, ac.head_dim}));
    st.text_st.emplace("v_cache_" + std::to_string(i),
                       make_f32({1, ac.n_heads, ac.window_size, ac.head_dim}));
    st.text_st.emplace("conv_cache_" + std::to_string(i),
                       make_f32({1, ac.d_model, ac.conv_pad}));
  }
  for (size_t i = 0; i < ac.dur_pads.size(); ++i) {
    st.text_st.emplace("dur_cache_" + std::to_string(i),
                       make_f32({1, ac.d_model, ac.dur_pads[i]}));
  }

  // Frame states
  for (size_t i = 0; i < ac.f0_pads.size(); ++i) {
    st.frame_st.emplace("f0_cache_" + std::to_string(i),
                        make_f32({1, ac.d_model, ac.f0_pads[i]}));
  }
  for (size_t i = 0; i < ac.energy_pads.size(); ++i) {
    st.frame_st.emplace("energy_cache_" + std::to_string(i),
                        make_f32({1, ac.d_model, ac.energy_pads[i]}));
  }
  for (size_t i = 0; i < ac.fdec_pads.size(); ++i) {
    st.frame_st.emplace("fdec_cache_" + std::to_string(i),
                        make_f32({1, ac.d_model, ac.fdec_pads[i]}));
  }

  st.h_frame_count = ac.frame_pre_k_left;
  st.h_frame_buf.assign(static_cast<size_t>(ac.frame_pre_k_left) * ac.d_model,
                        0.0f);

  // Vocoder states
  st.first_emitted = false;
  st.cancelled = false;
  st.used_text_frontend = false;
  st.mel_ctx.Reset(meta.n_mels);
  st.mel_pending.Reset(meta.n_mels);
  if (meta.has_vocoder) {
    const auto& vc = meta.vocoder;
    st.voc_st.emplace("harm_conv1_cache",
                      make_f32({1, vc.dim, vc.harm_conv1_pad}));
    st.voc_st.emplace("harm_conv2_cache",
                      make_f32({1, vc.dim / 2, vc.harm_conv2_pad}));
    st.voc_st.emplace("phi", make_f64({1, 1}, 0.0));
    st.voc_st.emplace("prev_f0", make_f64({1, 1}, -1.0));
    for (size_t i = 0; i < vc.block_pads.size(); ++i) {
      st.voc_st.emplace("block_cache_" + std::to_string(i),
                        make_f32({1, vc.dim, vc.block_pads[i]}));
    }
    const auto& vin = engine_.impl().voc_in_names;
    if (std::find(vin.begin(), vin.end(), "noise_pos") != vin.end()) {
      st.voc_st.emplace("noise_pos", make_i64({1}, 0));
    }
    st.mel_ctx.AppendRepeatCol(meta.mel_mean, vc.k_left);
    st.ola = std::make_unique<StreamingOLA>(meta.n_fft, meta.hop_length);
  }

  st.total_frames = 0;
  st.total_samples = 0;
  st.patches_applied = 0;
  st.patches_clipped_engine = 0;
  st.started = false;
  st.has_ttfa = false;
  st.ttfa_ms = 0.0;
  st.total_ms = 0.0;
}

void AetherStream::PushPhonemes(const int64_t* phoneme_ids,
                                const int64_t* lang_ids,
                                const int64_t* boundary_ids,
                                int32_t count,
                                const AudioChunkCallback& cb) {
  auto& st = *state_;
  if (!st.started) {
    st.started = true;
    st.t_start = std::chrono::steady_clock::now();
  }
  if (count > 0) {
    st.p_buf.insert(st.p_buf.end(), phoneme_ids, phoneme_ids + count);
    st.l_buf.insert(st.l_buf.end(), lang_ids, lang_ids + count);
    st.b_buf.insert(st.b_buf.end(), boundary_ids, boundary_ids + count);
  }
  AdvancePipeline(false, cb);
}

void AetherStream::PatchPhonemes(int64_t from_global_idx,
                                 const int64_t* phoneme_ids,
                                 const int64_t* lang_ids,
                                 const int64_t* boundary_ids,
                                 int32_t count,
                                 const AudioChunkCallback& cb) {
  auto& st = *state_;
  if (!st.started) {
    st.started = true;
    st.t_start = std::chrono::steady_clock::now();
  }

  // Enforce immutability of already-committed phonemes (< committed_phonemes).
  int64_t skip = 0;
  if (from_global_idx < st.committed_phonemes) {
    skip = st.committed_phonemes - from_global_idx;
    st.patches_clipped_engine += 1;
    from_global_idx = st.committed_phonemes;
  }
  const int64_t local_idx = from_global_idx - st.committed_phonemes;
  if (local_idx < 0 || static_cast<size_t>(local_idx) > st.p_buf.size()) {
    // Clamp safely to buffer end
    if (skip < count) {
      st.p_buf.insert(st.p_buf.end(), phoneme_ids + skip, phoneme_ids + count);
      st.l_buf.insert(st.l_buf.end(), lang_ids + skip, lang_ids + count);
      st.b_buf.insert(st.b_buf.end(), boundary_ids + skip,
                      boundary_ids + count);
    }
  } else {
    st.p_buf.resize(static_cast<size_t>(local_idx));
    st.l_buf.resize(static_cast<size_t>(local_idx));
    st.b_buf.resize(static_cast<size_t>(local_idx));
    if (skip < count) {
      st.p_buf.insert(st.p_buf.end(), phoneme_ids + skip, phoneme_ids + count);
      st.l_buf.insert(st.l_buf.end(), lang_ids + skip, lang_ids + count);
      st.b_buf.insert(st.b_buf.end(), boundary_ids + skip,
                      boundary_ids + count);
    }
  }
  st.patches_applied += 1;
  AdvancePipeline(false, cb);
}

void AetherStream::PushText(const std::string& utf8_text,
                            const AudioChunkCallback& cb) {
  auto& st = *state_;
  st.used_text_frontend = true;
  if (!st.started) {
    st.started = true;
    st.t_start = std::chrono::steady_clock::now();
  }
  auto updates = streaming_fe_.PushText(utf8_text, st.committed_phonemes);
  for (const auto& up : updates) {
    if (st.cancelled) break;
    std::vector<int64_t> p, l, b;
    p.reserve(up.tokens.size());
    l.reserve(up.tokens.size());
    b.reserve(up.tokens.size());
    for (const auto& t : up.tokens) {
      p.push_back(t.phoneme_id);
      l.push_back(t.lang_id);
      b.push_back(t.boundary_id);
    }
    if (up.is_patch) {
      PatchPhonemes(up.from_global_idx, p.data(), l.data(), b.data(),
                    static_cast<int32_t>(p.size()), cb);
    } else if (!p.empty()) {
      PushPhonemes(p.data(), l.data(), b.data(),
                   static_cast<int32_t>(p.size()), cb);
    }
  }
}

void AetherStream::Finish(const AudioChunkCallback& cb) {
  auto& st = *state_;
  if (!st.started) {
    st.started = true;
    st.t_start = std::chrono::steady_clock::now();
  }
  if (st.used_text_frontend) {
    auto updates = streaming_fe_.Finish(st.committed_phonemes);
    for (const auto& up : updates) {
      if (st.cancelled) break;
      std::vector<int64_t> p, l, b;
      p.reserve(up.tokens.size());
      l.reserve(up.tokens.size());
      b.reserve(up.tokens.size());
      for (const auto& t : up.tokens) {
        p.push_back(t.phoneme_id);
        l.push_back(t.lang_id);
        b.push_back(t.boundary_id);
      }
      if (up.is_patch) {
        PatchPhonemes(up.from_global_idx, p.data(), l.data(), b.data(),
                      static_cast<int32_t>(p.size()), cb);
      } else if (!p.empty()) {
        PushPhonemes(p.data(), l.data(), b.data(),
                     static_cast<int32_t>(p.size()), cb);
      }
    }
  }
  if (!st.cancelled) {
    AdvancePipeline(true, cb);
  }
  auto now = std::chrono::steady_clock::now();
  st.total_ms =
      std::chrono::duration<double, std::milli>(now - st.t_start).count();
}

void AetherStream::AdvancePipeline(bool is_final,
                                   const AudioChunkCallback& cb) {
  auto& st = *state_;
  if (st.cancelled) return;

  const auto& meta = engine_.meta();
  const auto& ac = meta.acoustic;
  const auto& impl = engine_.impl();
  const int32_t C = ac.chunk_size;
  const int32_t L = ac.lookahead;
  const int32_t D = ac.d_model;
  const int32_t fp_kl = ac.frame_pre_k_left;
  const int32_t fp_la = ac.frame_pre_lookahead;
  const int32_t fp_k = fp_kl + 1 + fp_la;

  auto run_text_step = [&](int32_t win_len, int32_t commit_len) {
    std::vector<int64_t> p_shape = {1, win_len};
    std::vector<int64_t> s1_shape = {1};
    int64_t commit_val = commit_len;
    float speed_val = speed_;

    std::vector<const char*> in_names;
    std::vector<Ort::Value> in_vals;
    in_names.reserve(impl.text_in_names.size());
    in_vals.reserve(impl.text_in_names.size());

    // Temporary copies of the window slice
    std::vector<int64_t> p_win(st.p_buf.begin(), st.p_buf.begin() + win_len);
    std::vector<int64_t> l_win(st.l_buf.begin(), st.l_buf.begin() + win_len);
    std::vector<int64_t> b_win(st.b_buf.begin(), st.b_buf.begin() + win_len);

    for (const auto& name : impl.text_in_names) {
      in_names.push_back(name.c_str());
      if (name == "phoneme_ids") {
        in_vals.push_back(Ort::Value::CreateTensor<int64_t>(
            impl.mem_info, p_win.data(), p_win.size(), p_shape.data(), 2));
      } else if (name == "lang_ids") {
        in_vals.push_back(Ort::Value::CreateTensor<int64_t>(
            impl.mem_info, l_win.data(), l_win.size(), p_shape.data(), 2));
      } else if (name == "boundary_ids") {
        in_vals.push_back(Ort::Value::CreateTensor<int64_t>(
            impl.mem_info, b_win.data(), b_win.size(), p_shape.data(), 2));
      } else if (name == "commit_len") {
        in_vals.push_back(Ort::Value::CreateTensor<int64_t>(
            impl.mem_info, &commit_val, 1, s1_shape.data(), 1));
      } else if (name == "speed") {
        in_vals.push_back(Ort::Value::CreateTensor<float>(
            impl.mem_info, &speed_val, 1, s1_shape.data(), 1));
      } else {
        auto it = st.text_st.find(name);
        if (it == st.text_st.end()) {
          throw std::runtime_error("Missing text_step state tensor: " + name);
        }
        in_vals.push_back(std::move(it->second));
      }
    }

    std::vector<const char*> out_names;
    out_names.reserve(impl.text_out_names.size());
    for (const auto& n : impl.text_out_names) out_names.push_back(n.c_str());

    auto outs = impl.text_sess->Run(Ort::RunOptions{nullptr}, in_names.data(),
                                    in_vals.data(), in_vals.size(),
                                    out_names.data(), out_names.size());

    // Append h_frame [1, F_chunk, D] to st.h_frame_buf
    auto hf_shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
    int32_t f_chunk = static_cast<int32_t>(hf_shape[1]);
    if (f_chunk > 0) {
      const float* hf_ptr = outs[0].GetTensorData<float>();
      st.h_frame_buf.insert(st.h_frame_buf.end(), hf_ptr,
                            hf_ptr + static_cast<size_t>(f_chunk) * D);
      st.h_frame_count += f_chunk;
    }

    // Update recurrent text states zero-copy
    for (size_t i = 2; i < impl.text_out_names.size(); ++i) {
      const std::string& oname = impl.text_out_names[i];
      std::string key =
          (oname.rfind("new_", 0) == 0) ? oname.substr(4) : oname;
      st.text_st[key] = std::move(outs[i]);
    }

    // Pop committed phonemes & advance commit cursor
    st.p_buf.erase(st.p_buf.begin(), st.p_buf.begin() + commit_len);
    st.l_buf.erase(st.l_buf.begin(), st.l_buf.begin() + commit_len);
    st.b_buf.erase(st.b_buf.begin(), st.b_buf.begin() + commit_len);
    st.committed_phonemes += commit_len;
  };

  auto drain_frame_and_vocoder = [&](bool final_flush) {
    if (st.cancelled) return;
    // Stage 2: frame_step -> raw log-mel [1, n_mels, F_emit]
    if (st.h_frame_count >= fp_k) {
      std::vector<int64_t> h_shape = {1, st.h_frame_count, D};
      std::vector<const char*> in_names;
      std::vector<Ort::Value> in_vals;
      in_names.reserve(impl.frame_in_names.size());
      in_vals.reserve(impl.frame_in_names.size());

      for (const auto& name : impl.frame_in_names) {
        in_names.push_back(name.c_str());
        if (name == "h_frame_win") {
          in_vals.push_back(Ort::Value::CreateTensor<float>(
              impl.mem_info, st.h_frame_buf.data(), st.h_frame_buf.size(),
              h_shape.data(), 3));
        } else {
          auto it = st.frame_st.find(name);
          if (it == st.frame_st.end()) {
            throw std::runtime_error("Missing frame_step state tensor: " + name);
          }
          in_vals.push_back(std::move(it->second));
        }
      }

      std::vector<const char*> out_names;
      out_names.reserve(impl.frame_out_names.size());
      for (const auto& n : impl.frame_out_names) out_names.push_back(n.c_str());

      auto outs = impl.frame_sess->Run(Ort::RunOptions{nullptr}, in_names.data(),
                                       in_vals.data(), in_vals.size(),
                                       out_names.data(), out_names.size());

      auto mel_shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
      int32_t f_emit = static_cast<int32_t>(mel_shape[2]);
      if (f_emit > 0) {
        st.mel_pending.Append(outs[0].GetTensorData<float>(), f_emit);
        st.total_frames += f_emit;
      }

      for (size_t i = 1; i < impl.frame_out_names.size(); ++i) {
        const std::string& oname = impl.frame_out_names[i];
        std::string key =
            (oname.rfind("new_", 0) == 0) ? oname.substr(4) : oname;
        st.frame_st[key] = std::move(outs[i]);
      }

      const int32_t keep_f = fp_kl + fp_la;
      if (keep_f > 0 && st.h_frame_count > keep_f) {
        size_t drop = static_cast<size_t>(st.h_frame_count - keep_f) * D;
        st.h_frame_buf.erase(st.h_frame_buf.begin(),
                             st.h_frame_buf.begin() + drop);
        st.h_frame_count = keep_f;
      } else if (keep_f == 0) {
        st.h_frame_buf.clear();
        st.h_frame_count = 0;
      }
    }

    if (!meta.has_vocoder || !impl.voc_sess) return;

    // Stage 3: Dual-threshold low-latency vocoder_step + OLA
    const auto& vc = meta.vocoder;
    const int32_t v_kl = vc.k_left;
    const int32_t v_la = vc.lookahead;
    const int32_t v_keep = v_kl + v_la;
    const int32_t first_m = vc.stream_mel_first_chunk;
    const int32_t steady_m = vc.stream_mel_chunk;

    auto run_vocoder = [&](const MelBuffer& mel_win) -> std::pair<std::vector<float>, int32_t> {
      std::vector<int64_t> m_shape = {1, meta.n_mels, mel_win.frames};
      std::vector<const char*> in_names;
      std::vector<Ort::Value> in_vals;
      in_names.reserve(impl.voc_in_names.size());
      in_vals.reserve(impl.voc_in_names.size());

      for (const auto& name : impl.voc_in_names) {
        in_names.push_back(name.c_str());
        if (name == "mel_win") {
          in_vals.push_back(Ort::Value::CreateTensor<float>(
              impl.mem_info, const_cast<float*>(mel_win.data.data()),
              mel_win.data.size(), m_shape.data(), 3));
        } else {
          auto it = st.voc_st.find(name);
          if (it == st.voc_st.end()) {
            throw std::runtime_error("Missing vocoder_step state tensor: " + name);
          }
          in_vals.push_back(std::move(it->second));
        }
      }

      std::vector<const char*> out_names;
      out_names.reserve(impl.voc_out_names.size());
      for (const auto& n : impl.voc_out_names) out_names.push_back(n.c_str());

      auto outs = impl.voc_sess->Run(Ort::RunOptions{nullptr}, in_names.data(),
                                     in_vals.data(), in_vals.size(),
                                     out_names.data(), out_names.size());

      auto tf_shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
      int32_t n_tf = static_cast<int32_t>(tf_shape[1]);
      const float* tf_ptr = outs[0].GetTensorData<float>();
      std::vector<float> tf(tf_ptr, tf_ptr + static_cast<size_t>(n_tf) * meta.n_fft);

      for (size_t i = 1; i < impl.voc_out_names.size(); ++i) {
        const std::string& oname = impl.voc_out_names[i];
        std::string key =
            (oname.rfind("new_", 0) == 0) ? oname.substr(4) : oname;
        st.voc_st[key] = std::move(outs[i]);
      }
      return {std::move(tf), n_tf};
    };

    auto emit_wav = [&](const std::vector<float>& wc, bool final_flag) {
      if (wc.empty() && !final_flag) return;
      if (!wc.empty()) {
        if (!st.has_ttfa) {
          st.has_ttfa = true;
          auto now = std::chrono::steady_clock::now();
          st.ttfa_ms =
              std::chrono::duration<double, std::milli>(now - st.t_start).count();
        }
        st.total_samples += static_cast<int64_t>(wc.size());
        st.first_emitted = true;
      }
      if (cb) {
        bool cont = cb(wc.empty() ? nullptr : wc.data(),
                       static_cast<int32_t>(wc.size()), final_flag);
        if (!cont) st.cancelled = true;
      }
    };

    while (!st.cancelled) {
      const int32_t m_step = st.first_emitted ? steady_m : first_m;
      if (st.mel_pending.frames < m_step) break;
      st.mel_pending.PopFrontInto(m_step, st.mel_ctx);
      if (st.mel_ctx.frames >= v_keep + 1) {
        auto [tf, n_tf] = run_vocoder(st.mel_ctx);
        st.mel_ctx.KeepLast(v_keep);
        auto wc = st.ola->Push(tf.data(), n_tf, false);
        if (!wc.empty()) emit_wav(wc, false);
      }
    }

    if (final_flush && !st.cancelled) {
      if (st.mel_pending.frames > 0) {
        st.mel_pending.PopFrontInto(st.mel_pending.frames, st.mel_ctx);
      }
      if (v_la > 0) {
        st.mel_ctx.AppendRepeatCol(meta.mel_mean, v_la);
      }
      std::vector<float> tf;
      int32_t n_tf = 0;
      if (st.mel_ctx.frames >= v_keep + 1) {
        auto res = run_vocoder(st.mel_ctx);
        tf = std::move(res.first);
        n_tf = res.second;
      }
      auto wc = st.ola->Push(tf.empty() ? nullptr : tf.data(), n_tf, true);
      emit_wav(wc, true);
    }
  };

  // Stage 1: Commit chunks whenever uncommitted buffer has >= C + cur_la phonemes
  // (Chunk 0 uses progressive first_lookahead L0 <= L for ~2x faster English TTFA,
  // steady chunks use full L), immediately draining frame_step + vocoder_step.
  const int32_t L0 = (ac.first_lookahead >= 1 && ac.first_lookahead <= L)
                         ? ac.first_lookahead
                         : L;
  while (!st.cancelled) {
    const int32_t cur_la = (st.committed_phonemes == 0) ? L0 : L;
    if (static_cast<int32_t>(st.p_buf.size()) < C + cur_la) break;
    run_text_step(C + cur_la, C);
    drain_frame_and_vocoder(false);
  }
  if (is_final && !st.cancelled) {
    while (!st.p_buf.empty()) {
      const int32_t cur_la = (st.committed_phonemes == 0) ? L0 : L;
      int32_t rem = static_cast<int32_t>(st.p_buf.size());
      int32_t c_len = std::min(C, rem);
      int32_t win_end = std::min(rem, c_len + cur_la);
      run_text_step(win_end, c_len);
    }
    if (fp_la > 0) {
      st.h_frame_buf.insert(st.h_frame_buf.end(),
                            static_cast<size_t>(fp_la) * D, 0.0f);
      st.h_frame_count += fp_la;
    }
    drain_frame_and_vocoder(true);
  }
}

StreamStats AetherStream::GetStats() const {
  const auto& st = *state_;
  StreamStats s;
  s.committed_phonemes = st.committed_phonemes;
  s.uncommitted_phonemes = static_cast<int64_t>(st.p_buf.size());
  s.total_phonemes = s.committed_phonemes + s.uncommitted_phonemes;
  s.total_frames = st.total_frames;
  s.total_samples = st.total_samples;
  s.speculative_emits = streaming_fe_.speculative_emits();
  s.patches_applied = st.patches_applied;
  s.patches_clipped_by_commit =
      streaming_fe_.patches_clipped() + st.patches_clipped_engine;
  s.ttfa_ms = st.has_ttfa ? st.ttfa_ms : st.total_ms;
  s.total_ms = st.total_ms;
  return s;
}

}  // namespace aethertts
