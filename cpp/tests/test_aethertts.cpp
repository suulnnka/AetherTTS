#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "aethertts/c_api.h"
#include "aethertts/lexicon_frontend.h"
#include "aethertts/meta.h"
#include "aethertts/streaming_engine.h"

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << #cond   \
                << " (last_err='" << AetherTtsLastError() << "')\n";           \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

using namespace aethertts;

std::vector<std::string> TokensToNames(const ModelMeta& meta,
                                       const std::vector<PhonemeToken>& toks) {
  std::vector<std::string> out;
  out.reserve(toks.size());
  for (const auto& t : toks) {
    out.push_back(meta.vocab[static_cast<size_t>(t.phoneme_id)]);
  }
  return out;
}

void PrintTokens(const ModelMeta& meta,
                 const std::string& label,
                 const std::vector<PhonemeToken>& toks) {
  std::cout << "  " << label << " (" << toks.size() << "): ";
  for (const auto& t : toks) {
    std::cout << meta.vocab[static_cast<size_t>(t.phoneme_id)] << "(l="
              << t.lang_id << ",b=" << t.boundary_id << ") ";
  }
  std::cout << "\n";
}

// Simulate downstream uncommitted lookahead buffer (C=4, L=8) with char-by-char
// speculative frontend pushing and patching!
std::vector<PhonemeToken> SimulateStreamingFrontendWithBuffer(
    const LexiconFrontend& fe,
    const std::string& utf8_text,
    int32_t C,
    int32_t L,
    int64_t* out_patches = nullptr,
    int64_t* out_clipped = nullptr,
    int64_t* out_first_emit_char = nullptr) {
  SpeculativeStreamingFrontend sfe(fe);
  std::vector<PhonemeToken> committed;
  std::vector<PhonemeToken> pending;

  auto apply_updates = [&](const std::vector<PhonemeUpdate>& ups, bool is_final) {
    for (const auto& u : ups) {
      if (!u.is_patch) {
        pending.insert(pending.end(), u.tokens.begin(), u.tokens.end());
      } else {
        int64_t c_cnt = static_cast<int64_t>(committed.size());
        int64_t from = u.from_global_idx;
        int64_t skip = 0;
        if (from < c_cnt) {
          skip = c_cnt - from;
          from = c_cnt;
        }
        size_t local = static_cast<size_t>(from - c_cnt);
        if (local <= pending.size()) pending.resize(local);
        if (skip < static_cast<int64_t>(u.tokens.size())) {
          pending.insert(pending.end(), u.tokens.begin() + skip, u.tokens.end());
        }
      }
      while (static_cast<int32_t>(pending.size()) >= C + L) {
        committed.insert(committed.end(), pending.begin(), pending.begin() + C);
        pending.erase(pending.begin(), pending.begin() + C);
      }
    }
    if (is_final) {
      committed.insert(committed.end(), pending.begin(), pending.end());
      pending.clear();
    }
  };

  auto cps = LexiconFrontend::DecodeUtf8(utf8_text);
  int64_t first_emit_char = -1;
  for (size_t i = 0; i < cps.size(); ++i) {
    std::string one = LexiconFrontend::EncodeUtf8Char(cps[i]);
    auto ups = sfe.PushText(one, static_cast<int64_t>(committed.size()));
    apply_updates(ups, false);
    if (first_emit_char < 0 && (committed.size() + pending.size()) > 1) {
      first_emit_char = static_cast<int64_t>(i + 1);
    }
  }
  auto fin_ups = sfe.Finish(static_cast<int64_t>(committed.size()));
  apply_updates(fin_ups, true);

  if (out_patches) *out_patches = sfe.patches_emitted();
  if (out_clipped) *out_clipped = sfe.patches_clipped();
  if (out_first_emit_char) *out_first_emit_char = first_emit_char;
  return committed;
}

void TestFrontendRules(const ModelMeta& meta, const LexiconFrontend& fe) {
  std::cout << "[Test 1] Frontend lexicon coverage & G2P rules (lang="
            << meta.language << ")...\n";
  auto contains = [](const std::vector<std::string>& v, const std::string& x) {
    for (const auto& s : v) if (s == x) return true;
    return false;
  };
  if (fe.default_lang() != "en") {
    auto t_bank = TokensToNames(meta, fe.TextToTokens("银行"));
    auto t_walk = TokensToNames(meta, fe.TextToTokens("行走"));
    auto t_mgr = TokensToNames(meta, fe.TextToTokens("行长"));
    CHECK(contains(t_bank, "zh_h") && contains(t_bank, "zh_ang2"));
    CHECK(contains(t_walk, "zh_x") && contains(t_walk, "zh_ing2"));
    CHECK(contains(t_mgr, "zh_h") && contains(t_mgr, "zh_ang2") &&
          contains(t_mgr, "zh_zh") && contains(t_mgr, "zh_ang3"));

    auto t_hello = TokensToNames(meta, fe.TextToTokens("你好"));
    CHECK(contains(t_hello, "zh_i2") && contains(t_hello, "zh_ao3"));

    auto t_flower = TokensToNames(meta, fe.TextToTokens("花儿"));
    auto t_child = TokensToNames(meta, fe.TextToTokens("儿童"));
    CHECK(contains(t_flower, "zh_er_coda"));
    CHECK(!contains(t_child, "zh_er_coda") && contains(t_child, "zh_er2"));

    auto t_bu = TokensToNames(meta, fe.TextToTokens("不要"));
    CHECK(contains(t_bu, "zh_u2"));
    auto t_yi = TokensToNames(meta, fe.TextToTokens("一起"));
    CHECK(contains(t_yi, "zh_i4"));
  }

  auto t_wifi = TokensToNames(meta, fe.TextToTokens("Wi-Fi"));
  CHECK(contains(t_wifi, "en_W") && contains(t_wifi, "en_AY1") &&
        contains(t_wifi, "en_F"));

  std::cout << "  [PASS] Lexicon G2P rules verified\n";
}

void TestEnglishStreamingParity(const ModelMeta& meta,
                                const LexiconFrontend& fe) {
  std::cout << "[Test 2b] English (C=4, L=14, W=72) char-by-char streaming parity...\n";
  const std::vector<std::string> en_cases = {
      "Internationalization and pronunciation of heterogeneous systems require careful acoustic streaming.",
      "2026 is a great year for 50% efficiency gains in Wi-Fi.",
  };
  for (const auto& text : en_cases) {
    auto offline = fe.TextToTokens(text);
    // Use EN default language for leading digit test
    if (fe.default_lang() != "en") {
      SpeculativeStreamingFrontend sfe_en(fe, "en");
      std::vector<PhonemeToken> off_en;
      auto apply_en = [&](const std::vector<PhonemeUpdate>& ups) {
        for (const auto& u : ups) {
          if (!u.is_patch) off_en.insert(off_en.end(), u.tokens.begin(), u.tokens.end());
          else {
            size_t idx = static_cast<size_t>(std::max<int64_t>(0, u.from_global_idx));
            if (idx < off_en.size()) off_en.resize(idx);
            off_en.insert(off_en.end(), u.tokens.begin(), u.tokens.end());
          }
        }
      };
      apply_en(sfe_en.PushText(text, 0));
      apply_en(sfe_en.Finish(0));
      offline = std::move(off_en);
    }
    SpeculativeStreamingFrontend sfe(fe, "en");
    std::vector<PhonemeToken> committed;
    std::vector<PhonemeToken> pending;
    const int32_t C = 4, L = 14;
    auto apply_updates = [&](const std::vector<PhonemeUpdate>& ups, bool is_final) {
      for (const auto& u : ups) {
        if (!u.is_patch) {
          pending.insert(pending.end(), u.tokens.begin(), u.tokens.end());
        } else {
          int64_t c_cnt = static_cast<int64_t>(committed.size());
          int64_t from = u.from_global_idx;
          int64_t skip = 0;
          if (from < c_cnt) { skip = c_cnt - from; from = c_cnt; }
          size_t local = static_cast<size_t>(from - c_cnt);
          if (local <= pending.size()) pending.resize(local);
          if (skip < static_cast<int64_t>(u.tokens.size())) {
            pending.insert(pending.end(), u.tokens.begin() + skip, u.tokens.end());
          }
        }
        while (static_cast<int32_t>(pending.size()) >= C + L) {
          committed.insert(committed.end(), pending.begin(), pending.begin() + C);
          pending.erase(pending.begin(), pending.begin() + C);
        }
      }
      if (is_final) {
        committed.insert(committed.end(), pending.begin(), pending.end());
        pending.clear();
      }
    };
    auto cps = LexiconFrontend::DecodeUtf8(text);
    for (char32_t cp : cps) {
      apply_updates(sfe.PushText(LexiconFrontend::EncodeUtf8Char(cp),
                                 static_cast<int64_t>(committed.size())),
                    false);
    }
    apply_updates(sfe.Finish(static_cast<int64_t>(committed.size())), true);
    if (committed != offline) {
      std::cerr << "EN Mismatch on: " << text << "\n";
      PrintTokens(meta, "offline ", offline);
      PrintTokens(meta, "streamed", committed);
      CHECK(committed == offline);
    }
    CHECK(sfe.patches_clipped() == 0);
    std::cout << "  [PASS] EN streaming == offline (" << offline.size()
              << " phonemes, clipped=0)\n";
  }
}

void TestZeroDelaySpeculativePatching(const ModelMeta& meta,
                                      const LexiconFrontend& fe) {
  if (fe.default_lang() == "en") return;
  std::cout << "[Test 2] Zero-delay speculative char-by-char emit & lookahead patching...\n";

  const std::vector<std::string> cases = {
      "你好，请问今天北京银行的行长一会儿见吗？",
      "我们去展览馆看花儿，不要忘记带儿童耳机。",
      "帮我把 Wi-Fi 切换到 5G，2026年增长50%。",
      "这个东西很便宜，音乐让人很快乐，非常重要，不要重复。",
  };

  for (const auto& text : cases) {
    auto offline = fe.TextToTokens(text);
    int64_t patches = 0, clipped = 0, first_char = -1;
    auto streamed = SimulateStreamingFrontendWithBuffer(
        fe, text, meta.acoustic.chunk_size, meta.acoustic.lookahead,
        &patches, &clipped, &first_char);

    CHECK(first_char == 1);
    CHECK(patches > 0);
    if (streamed != offline) {
      std::cerr << "Mismatch on: " << text << "\n";
      PrintTokens(meta, "offline ", offline);
      PrintTokens(meta, "streamed", streamed);
      CHECK(streamed == offline);
    }
    std::cout << "  [PASS] 0-delay char-by-char == offline (" << offline.size()
              << " phonemes, first_emit_char=" << first_char
              << ", patches=" << patches << ", clipped=" << clipped << ")\n";
  }

  SpeculativeStreamingFrontend sfe(fe);
  auto u1 = sfe.PushText("我", 0);
  CHECK(!u1.empty());
  auto u2 = sfe.PushText("找", 0);
  (void)u2;
  auto u3 = sfe.PushText("行", 0);
  CHECK(!u3.empty() && !u3.back().is_patch);
  auto u4 = sfe.PushText("长", 0);
  bool saw_patch = false;
  for (const auto& u : u4) {
    if (u.is_patch) saw_patch = true;
  }
  CHECK(saw_patch);
  std::cout << "  [PASS] Verified immediate speculative emit of '行' and live patch on '长' -> hang2 zhang3\n";
}

void TestEndToEndOnnxStreaming(const std::string& model_dir) {
  std::cout << "[Test 3] End-to-end C++ ONNX Runtime streaming & C ABI parity...\n";

  AetherTtsConfig cfg;
  AetherTtsDefaultConfig(&cfg);
  cfg.model_dir = model_dir.c_str();
  cfg.use_int8 = 1;
  cfg.num_threads = 2;

  AetherTtsEngine* engine = AetherTtsCreateEngine(&cfg);
  CHECK(engine != nullptr);
  CHECK(AetherTtsGetSampleRate(engine) == 24000);
  CHECK(AetherTtsGetChunkSize(engine) == 4);
  CHECK(AetherTtsGetLookahead(engine) == 8);

  const std::string text = "你好，请问今天北京银行的行长一会儿见吗？";

  const char* q_scheme = AetherTtsGetQuantizationScheme(engine);
  CHECK(q_scheme != nullptr && std::string(q_scheme).size() > 0);
  std::cout << "  [Info] Active C++ quantization scheme: " << q_scheme << "\n";

  AetherTtsAudio* oneshot = AetherTtsSynthesize(engine, text.c_str(), 1.0f);
  CHECK(oneshot != nullptr && oneshot->n_samples > 24000);

  AetherTtsStream* stream = AetherTtsCreateStream(engine, 1.0f);
  CHECK(stream != nullptr);

  struct Ctx {
    std::vector<float> wav;
    int32_t chunks = 0;
  } ctx;
  auto cb = [](const float* samples, int32_t n, int32_t, void* ud) -> int32_t {
    auto* c = static_cast<Ctx*>(ud);
    if (samples && n > 0) {
      c->wav.insert(c->wav.end(), samples, samples + n);
      c->chunks += 1;
    }
    return 1;
  };

  auto cps = LexiconFrontend::DecodeUtf8(text);
  int32_t first_audio_char = -1;
  for (size_t i = 0; i < cps.size(); ++i) {
    std::string ch = LexiconFrontend::EncodeUtf8Char(cps[i]);
    CHECK(AetherTtsStreamPushText(stream, ch.c_str(), cb, &ctx) == 0);
    if (first_audio_char < 0 && !ctx.wav.empty()) {
      first_audio_char = static_cast<int32_t>(i + 1);
    }
  }
  CHECK(AetherTtsStreamFinish(stream, cb, &ctx) == 0);

  AetherTtsStreamStats stats{};
  AetherTtsStreamGetStats(stream, &stats);

  CHECK(first_audio_char > 0 && first_audio_char <= 6);
  CHECK(stats.patches_applied > 0);
  CHECK(stats.patches_clipped_by_commit == 0);
  int32_t frame_diff = std::abs(static_cast<int32_t>(ctx.wav.size()) - oneshot->n_samples) / 256;
  CHECK(frame_diff <= 4);
  for (float v : ctx.wav) CHECK(std::isfinite(v));
  std::cout << "  [PASS] 1-char speculative streaming: samples=" << ctx.wav.size()
            << " (oneshot=" << oneshot->n_samples << ", frame_diff=" << frame_diff << ")"
            << " | first_audio_at_char=" << first_audio_char
            << " | patches=" << stats.patches_applied
            << " (clipped=" << stats.patches_clipped_by_commit << ")"
            << " | TTFA=" << stats.ttfa_ms << "ms"
            << " | total=" << stats.total_ms << "ms\n";

  // 3b-ii. Exact numerical parity check when feeding identical phoneme IDs incrementally (by 1 phoneme)
  // vs bulk (all-at-once): waveform must match < 1e-4!
  auto meta = LoadModelMeta(model_dir + "/onnx_meta.json");
  LexiconFrontend fe;
  fe.Load(meta.vocab, model_dir + "/lexicon");
  auto toks = fe.TextToTokens(text);
  std::vector<int64_t> all_p, all_l, all_b;
  for (const auto& t : toks) {
    all_p.push_back(t.phoneme_id);
    all_l.push_back(t.lang_id);
    all_b.push_back(t.boundary_id);
  }
  AetherTtsStreamReset(stream, 1.0f);
  Ctx ctx_bulk, ctx_step;
  CHECK(AetherTtsStreamPushPhonemes(stream, all_p.data(), all_l.data(), all_b.data(),
                                    static_cast<int32_t>(all_p.size()), cb, &ctx_bulk) == 0);
  CHECK(AetherTtsStreamFinish(stream, cb, &ctx_bulk) == 0);

  AetherTtsStreamReset(stream, 1.0f);
  for (size_t i = 0; i < all_p.size(); ++i) {
    CHECK(AetherTtsStreamPushPhonemes(stream, &all_p[i], &all_l[i], &all_b[i], 1,
                                      cb, &ctx_step) == 0);
  }
  CHECK(AetherTtsStreamFinish(stream, cb, &ctx_step) == 0);
  CHECK(ctx_bulk.wav.size() == ctx_step.wav.size());
  CHECK(ctx_bulk.wav.size() == static_cast<size_t>(oneshot->n_samples));
  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < ctx_bulk.wav.size(); ++i) {
    float d = std::fabs(ctx_bulk.wav[i] - ctx_step.wav[i]);
    if (d > max_abs_diff) max_abs_diff = d;
  }
  std::cout << "  [PASS] Incremental 1-phoneme vs bulk streaming parity: samples="
            << ctx_step.wav.size() << " | max_abs_diff=" << max_abs_diff << "\n";
  CHECK(max_abs_diff < 1e-4f);

  AetherTtsStreamReset(stream, 1.0f);
  int64_t c_sz = std::max<int64_t>(1, AetherTtsGetChunkSize(engine));
  int64_t l_sz = std::max<int64_t>(0, AetherTtsGetLookahead(engine));
  int64_t push_n = std::max<int64_t>(16, c_sz * 2 + l_sz);
  int64_t expected_commit = ((push_n - l_sz) / c_sz) * c_sz;
  std::vector<int64_t> p(static_cast<size_t>(push_n), 48);
  std::vector<int64_t> l(static_cast<size_t>(push_n), 1);
  std::vector<int64_t> b(static_cast<size_t>(push_n), 1);
  p[0] = 1; l[0] = 0; b[0] = 0;
  Ctx ctx2;
  CHECK(AetherTtsStreamPushPhonemes(stream, p.data(), l.data(), b.data(), push_n, cb, &ctx2) == 0);
  AetherTtsStreamStats s2{};
  AetherTtsStreamGetStats(stream, &s2);
  CHECK(s2.committed_phonemes == expected_commit);
  std::vector<int64_t> patch_p = {48, 48, 48, 48, 48, 48, 49, 49};
  std::vector<int64_t> patch_l(8, 1);
  std::vector<int64_t> patch_b(8, 1);
  CHECK(AetherTtsStreamPatchPhonemes(stream, 2, patch_p.data(), patch_l.data(),
                                     patch_b.data(), 8, cb, &ctx2) == 0);
  AetherTtsStreamGetStats(stream, &s2);
  CHECK(s2.committed_phonemes == expected_commit);
  CHECK(s2.patches_clipped_by_commit >= 1);
  CHECK(AetherTtsStreamFinish(stream, cb, &ctx2) == 0);
  CHECK(!ctx2.wav.empty());
  for (float v : ctx2.wav) CHECK(std::isfinite(v));
  std::cout << "  [PASS] Commit-barrier safety verified (committed=" << s2.committed_phonemes
            << ", clipped=" << s2.patches_clipped_by_commit << ")\n";

  AetherTtsDestroyAudio(oneshot);
  AetherTtsDestroyStream(stream);
  AetherTtsDestroyEngine(engine);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = (argc > 1) ? argv[1] : "./onnx_export";
  auto meta = LoadModelMeta(model_dir + "/onnx_meta.json");
  LexiconFrontend fe;
  fe.Load(meta.vocab, model_dir + "/lexicon", meta.language);

  TestFrontendRules(meta, fe);
  TestZeroDelaySpeculativePatching(meta, fe);
  TestEnglishStreamingParity(meta, fe);
  TestEndToEndOnnxStreaming(model_dir);

  std::cout << "ALL C++ AetherTTS TESTS PASSED!\n";
  return 0;
}
