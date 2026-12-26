#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "aethertts/c_api.h"
#include "aethertts/lexicon_frontend.h"
#include "aethertts/meta.h"

namespace {

bool WriteWav16(const std::string& path,
                const std::vector<float>& samples,
                int32_t sample_rate) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs.is_open()) return false;
  const uint16_t num_channels = 1;
  const uint16_t bits_per_sample = 16;
  const uint32_t byte_rate = sample_rate * num_channels * (bits_per_sample / 8);
  const uint16_t block_align = num_channels * (bits_per_sample / 8);
  const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * 2);
  const uint32_t riff_size = 36 + data_bytes;

  ofs.write("RIFF", 4);
  ofs.write(reinterpret_cast<const char*>(&riff_size), 4);
  ofs.write("WAVE", 4);
  ofs.write("fmt ", 4);
  uint32_t fmt_size = 16;
  uint16_t audio_fmt = 1;
  ofs.write(reinterpret_cast<const char*>(&fmt_size), 4);
  ofs.write(reinterpret_cast<const char*>(&audio_fmt), 2);
  ofs.write(reinterpret_cast<const char*>(&num_channels), 2);
  ofs.write(reinterpret_cast<const char*>(&sample_rate), 4);
  ofs.write(reinterpret_cast<const char*>(&byte_rate), 4);
  ofs.write(reinterpret_cast<const char*>(&block_align), 2);
  ofs.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
  ofs.write("data", 4);
  ofs.write(reinterpret_cast<const char*>(&data_bytes), 4);

  std::vector<int16_t> pcm(samples.size());
  constexpr float kKnee = 0.92f;
  constexpr float kCeil = 0.99f;
  constexpr float kSpan = kCeil - kKnee;
  for (size_t i = 0; i < samples.size(); ++i) {
    float v = samples[i];
    float a = std::fabs(v);
    if (a > kKnee) {
      float lim = kKnee + kSpan * std::tanh((a - kKnee) / kSpan);
      v = (v >= 0.0f) ? lim : -lim;
    }
    v = std::max(-1.0f, std::min(1.0f, v));
    pcm[i] = static_cast<int16_t>(std::lround(v * 32767.0f));
  }
  if (!pcm.empty()) {
    ofs.write(reinterpret_cast<const char*>(pcm.data()),
              static_cast<std::streamsize>(data_bytes));
  }
  return ofs.good();
}

struct CollectCtx {
  std::vector<float> wav;
  int32_t n_chunks = 0;
};

int32_t OnAudioChunk(const float* samples,
                     int32_t n_samples,
                     int32_t /*is_final*/,
                     void* user_data) {
  auto* ctx = static_cast<CollectCtx*>(user_data);
  if (samples && n_samples > 0) {
    ctx->wav.insert(ctx->wav.end(), samples, samples + n_samples);
    ctx->n_chunks += 1;
  }
  return 1;
}

void PrintUsage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --model-dir <dir>      ONNX export dir (default: ./onnx_export)\n"
            << "  --lexicon-dir <dir>    Lexicon dir (default: <model-dir>/lexicon)\n"
            << "  --text <utf8>          Input text to synthesize (required)\n"
            << "  --out <path.wav>       Output 24kHz WAV path (default: out_cpp.wav)\n"
            << "  --speed <float>        Speech speed multiplier (default: 1.0)\n"
            << "  --threads <int>        CPU threads (default: 2)\n"
            << "  --w8a32 / --int8       Prefer W8A32 / INT8 quantized models (default)\n"
            << "  --w8a8                 Run the INT8 weights as W8A8 (int8 GEMM, dynamically quantized\n"
            << "                         activations): lower memory, output differs from W8A32\n"
            << "  --fp32                 Use FP32 models instead of W8A32 / INT8\n"
            << "  --stream-chars <int>   Simulate LLM streaming by pushing N UTF-8 chars per step (0=all at once)\n"
            << "  --phonemes             Only run the text frontend: print phoneme ids (with lang/boundary) and exit\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = "./onnx_export";
  std::string lexicon_dir;
  std::string text;
  std::string out_path = "out_cpp.wav";
  float speed = 1.0f;
  int32_t threads = 2;
  int32_t use_int8 = 1;
  int32_t stream_chars = 0;
  bool phonemes_only = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (arg == "--lexicon-dir" && i + 1 < argc) lexicon_dir = argv[++i];
    else if (arg == "--text" && i + 1 < argc) text = argv[++i];
    else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (arg == "--speed" && i + 1 < argc) speed = std::stof(argv[++i]);
    else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    else if (arg == "--fp32") use_int8 = 0;
    else if (arg == "--int8" || arg == "--w8a32") use_int8 = 1;
    else if (arg == "--w8a8") use_int8 = 2;
    else if (arg == "--stream-chars" && i + 1 < argc) stream_chars = std::stoi(argv[++i]);
    else if (arg == "--phonemes") phonemes_only = true;
    else if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      return 0;
    }
  }

  if (text.empty()) {
    PrintUsage(argv[0]);
    return 1;
  }

  AetherTtsConfig cfg;
  AetherTtsDefaultConfig(&cfg);
  cfg.model_dir = model_dir.c_str();
  cfg.lexicon_dir = lexicon_dir.empty() ? nullptr : lexicon_dir.c_str();
  cfg.use_int8 = use_int8;
  cfg.num_threads = threads;

  AetherTtsEngine* engine = AetherTtsCreateEngine(&cfg);
  if (!engine) {
    std::cerr << "[Error] Failed to create engine: " << AetherTtsLastError() << "\n";
    return 1;
  }

  if (phonemes_only) {
    // 只跑前端：打印 TN / G2P 结果，便于排查数字、时间、缩写等读法
    aethertts::ModelMeta meta;
    try {
      meta = aethertts::LoadModelMeta(model_dir + "/onnx_meta.json");
    } catch (const std::exception& e) {
      std::cerr << "[Error] " << e.what() << "\n";
      AetherTtsDestroyEngine(engine);
      return 1;
    }
    const int32_t n = AetherTtsTextToPhonemes(engine, text.c_str(), 0, nullptr, nullptr, nullptr);
    std::vector<int64_t> p(n), l(n), b(n);
    AetherTtsTextToPhonemes(engine, text.c_str(), n, p.data(), l.data(), b.data());
    std::cout << "lang=" << AetherTtsGetLanguage(engine) << " | " << n << " tokens\n";
    for (int32_t i = 0; i < n; ++i) {
      if (i) std::cout << ' ';
      if (b[i] >= 2 && i > 1) std::cout << "| ";  // 韵律词 / 短语边界
      std::cout << meta.vocab[static_cast<size_t>(p[i])];
      if (l[i]) std::cout << "(l=" << l[i] << ')';
    }
    std::cout << "\n";
    AetherTtsDestroyEngine(engine);
    return 0;
  }

  AetherTtsStream* stream = AetherTtsCreateStream(engine, speed);
  if (!stream) {
    std::cerr << "[Error] Failed to create stream: " << AetherTtsLastError() << "\n";
    AetherTtsDestroyEngine(engine);
    return 1;
  }

  CollectCtx ctx;
  int32_t first_audio_char = -1;
  if (stream_chars > 0) {
    auto cps = aethertts::LexiconFrontend::DecodeUtf8(text);
    for (size_t i = 0; i < cps.size(); i += static_cast<size_t>(stream_chars)) {
      size_t end = std::min(cps.size(), i + static_cast<size_t>(stream_chars));
      std::vector<char32_t> slice(cps.begin() + i, cps.begin() + end);
      std::string piece = aethertts::LexiconFrontend::EncodeUtf8(slice);
      if (AetherTtsStreamPushText(stream, piece.c_str(), OnAudioChunk, &ctx) != 0) {
        std::cerr << "[Error] PushText failed: " << AetherTtsLastError() << "\n";
        return 1;
      }
      if (first_audio_char < 0 && !ctx.wav.empty()) {
        first_audio_char = static_cast<int32_t>(end);
      }
    }
  } else {
    if (AetherTtsStreamPushText(stream, text.c_str(), OnAudioChunk, &ctx) != 0) {
      std::cerr << "[Error] PushText failed: " << AetherTtsLastError() << "\n";
      return 1;
    }
  }

  if (AetherTtsStreamFinish(stream, OnAudioChunk, &ctx) != 0) {
    std::cerr << "[Error] Finish failed: " << AetherTtsLastError() << "\n";
    return 1;
  }

  AetherTtsStreamStats stats{};
  AetherTtsStreamGetStats(stream, &stats);
  int32_t sr = AetherTtsGetSampleRate(engine);
  const char* q_scheme = AetherTtsGetQuantizationScheme(engine);

  if (!WriteWav16(out_path, ctx.wav, sr)) {
    std::cerr << "[Error] Failed to write WAV: " << out_path << "\n";
    return 1;
  }

  double audio_sec = std::max(static_cast<double>(ctx.wav.size()) / sr, 1e-6);
  double rtf = (stats.total_ms / 1000.0) / audio_sec;

  std::cout << "[C++ Streaming ONNX | " << (q_scheme ? q_scheme : "fp32")
            << "] phonemes=" << stats.total_phonemes
            << " | frames=" << stats.total_frames
            << " | chunks=" << ctx.n_chunks
            << " | audio=" << audio_sec << "s"
            << " | TTFA=" << stats.ttfa_ms << "ms"
            << " | total=" << stats.total_ms << "ms"
            << " | RTF=" << rtf
            << " | patches=" << stats.patches_applied
            << " (clipped=" << stats.patches_clipped_by_commit << ")";
  if (first_audio_char > 0) {
    std::cout << " | first_audio_at_char=" << first_audio_char;
  }
  std::cout << " -> " << out_path << "\n";

  AetherTtsDestroyStream(stream);
  AetherTtsDestroyEngine(engine);
  return 0;
}
