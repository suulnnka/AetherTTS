#include "aethertts/c_api.h"

#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "aethertts/streaming_engine.h"

namespace {

thread_local std::string g_last_error;

void ClearError() { g_last_error.clear(); }
void SetError(const std::string& msg) { g_last_error = msg; }

struct AetherAudioHolder {
  AetherTtsAudio header{};
  std::vector<float> buf;
};

}  // namespace

struct AetherTtsEngine {
  std::unique_ptr<aethertts::AetherEngine> impl;
};

struct AetherTtsStream {
  std::unique_ptr<aethertts::AetherStream> impl;
};

extern "C" {

void AetherTtsDefaultConfig(AetherTtsConfig* config) {
  if (!config) return;
  std::memset(config, 0, sizeof(AetherTtsConfig));
  config->use_int8 = 1;
  config->num_threads = 2;
  config->provider = "cpu";
}

AetherTtsEngine* AetherTtsCreateEngine(const AetherTtsConfig* config) {
  ClearError();
  if (!config || !config->model_dir || !config->model_dir[0]) {
    SetError("AetherTtsCreateEngine: config.model_dir is required");
    return nullptr;
  }
  try {
    aethertts::EngineOptions opts;
    opts.model_dir = config->model_dir;
    if (config->lexicon_dir && config->lexicon_dir[0]) {
      opts.lexicon_dir = config->lexicon_dir;
    }
    opts.use_int8 = (config->use_int8 != 0);
    opts.int8_activations = (config->use_int8 == 2);
    opts.num_threads = config->num_threads > 0 ? config->num_threads : 2;
    if (config->provider && config->provider[0]) {
      opts.provider = config->provider;
    }
    auto handle = std::make_unique<AetherTtsEngine>();
    handle->impl = std::make_unique<aethertts::AetherEngine>(opts);
    return handle.release();
  } catch (const std::exception& e) {
    SetError(e.what());
    return nullptr;
  } catch (...) {
    SetError("Unknown C++ exception in AetherTtsCreateEngine");
    return nullptr;
  }
}

void AetherTtsDestroyEngine(AetherTtsEngine* engine) { delete engine; }

int32_t AetherTtsGetSampleRate(const AetherTtsEngine* engine) {
  return (engine && engine->impl) ? engine->impl->meta().sample_rate : 0;
}

int32_t AetherTtsGetChunkSize(const AetherTtsEngine* engine) {
  return (engine && engine->impl) ? engine->impl->meta().acoustic.chunk_size
                                  : 0;
}

int32_t AetherTtsGetLookahead(const AetherTtsEngine* engine) {
  return (engine && engine->impl) ? engine->impl->meta().acoustic.lookahead : 0;
}

const char* AetherTtsGetQuantizationScheme(const AetherTtsEngine* engine) {
  return (engine && engine->impl)
             ? engine->impl->quantization_scheme().c_str()
             : "fp32";
}

const char* AetherTtsGetLanguage(const AetherTtsEngine* engine) {
  return (engine && engine->impl) ? engine->impl->meta().language.c_str() : "bilingual";
}

int32_t AetherTtsTextToPhonemes(const AetherTtsEngine* engine,
                                const char* utf8_text,
                                int32_t max_count,
                                int64_t* phoneme_ids,
                                int64_t* lang_ids,
                                int64_t* boundary_ids) {
  ClearError();
  if (!engine || !engine->impl || !utf8_text) {
    SetError("AetherTtsTextToPhonemes: invalid arguments");
    return -1;
  }
  try {
    const auto toks = engine->impl->frontend().TextToTokens(utf8_text);
    const int32_t n = static_cast<int32_t>(toks.size());
    if (max_count >= n && phoneme_ids && lang_ids && boundary_ids) {
      for (int32_t i = 0; i < n; ++i) {
        phoneme_ids[i] = toks[i].phoneme_id;
        lang_ids[i] = toks[i].lang_id;
        boundary_ids[i] = toks[i].boundary_id;
      }
    }
    return n;
  } catch (const std::exception& e) {
    SetError(e.what());
    return -1;
  } catch (...) {
    SetError("Unknown C++ exception in AetherTtsTextToPhonemes");
    return -1;
  }
}

AetherTtsAudio* AetherTtsSynthesize(const AetherTtsEngine* engine,
                                    const char* utf8_text,
                                    float speed) {
  ClearError();
  if (!engine || !engine->impl || !utf8_text) {
    SetError("AetherTtsSynthesize: invalid arguments");
    return nullptr;
  }
  try {
    auto holder = std::make_unique<AetherAudioHolder>();
    holder->buf = engine->impl->Synthesize(utf8_text, speed);
    holder->header.samples = holder->buf.empty() ? nullptr : holder->buf.data();
    holder->header.n_samples = static_cast<int32_t>(holder->buf.size());
    holder->header.sample_rate = engine->impl->meta().sample_rate;
    return &holder.release()->header;
  } catch (const std::exception& e) {
    SetError(e.what());
    return nullptr;
  } catch (...) {
    SetError("Unknown C++ exception in AetherTtsSynthesize");
    return nullptr;
  }
}

void AetherTtsDestroyAudio(AetherTtsAudio* audio) {
  if (!audio) return;
  auto* holder = reinterpret_cast<AetherAudioHolder*>(audio);
  delete holder;
}

AetherTtsStream* AetherTtsCreateStream(const AetherTtsEngine* engine,
                                       float speed) {
  ClearError();
  if (!engine || !engine->impl) {
    SetError("AetherTtsCreateStream: engine is NULL");
    return nullptr;
  }
  try {
    auto handle = std::make_unique<AetherTtsStream>();
    handle->impl = std::make_unique<aethertts::AetherStream>(*engine->impl, speed);
    return handle.release();
  } catch (const std::exception& e) {
    SetError(e.what());
    return nullptr;
  } catch (...) {
    SetError("Unknown C++ exception in AetherTtsCreateStream");
    return nullptr;
  }
}

void AetherTtsDestroyStream(AetherTtsStream* stream) { delete stream; }

void AetherTtsStreamReset(AetherTtsStream* stream, float speed) {
  if (!stream || !stream->impl) return;
  stream->impl->Reset(speed);
}

int32_t AetherTtsStreamPushText(AetherTtsStream* stream,
                                const char* utf8_text,
                                AetherTtsAudioCallback callback,
                                void* user_data) {
  ClearError();
  if (!stream || !stream->impl || !utf8_text) {
    SetError("AetherTtsStreamPushText: invalid arguments");
    return -1;
  }
  try {
    aethertts::AudioChunkCallback cb;
    if (callback) {
      cb = [=](const float* samples, int32_t n, bool is_final) {
        return callback(samples, n, is_final ? 1 : 0, user_data) != 0;
      };
    }
    stream->impl->PushText(utf8_text, cb);
    return 0;
  } catch (const std::exception& e) {
    SetError(e.what());
    return -1;
  } catch (...) {
    SetError("Unknown C++ exception in AetherTtsStreamPushText");
    return -1;
  }
}

int32_t AetherTtsStreamFinish(AetherTtsStream* stream,
                              AetherTtsAudioCallback callback,
                              void* user_data) {
  ClearError();
  if (!stream || !stream->impl) {
    SetError("AetherTtsStreamFinish: stream is NULL");
    return -1;
  }
  try {
    aethertts::AudioChunkCallback cb;
    if (callback) {
      cb = [=](const float* samples, int32_t n, bool is_final) {
        return callback(samples, n, is_final ? 1 : 0, user_data) != 0;
      };
    }
    stream->impl->Finish(cb);
    return 0;
  } catch (const std::exception& e) {
    SetError(e.what());
    return -1;
  } catch (...) {
    SetError("Unknown C++ exception in AetherTtsStreamFinish");
    return -1;
  }
}

int32_t AetherTtsStreamPushPhonemes(AetherTtsStream* stream,
                                    const int64_t* phoneme_ids,
                                    const int64_t* lang_ids,
                                    const int64_t* boundary_ids,
                                    int32_t count,
                                    AetherTtsAudioCallback callback,
                                    void* user_data) {
  ClearError();
  if (!stream || !stream->impl ||
      (count > 0 && (!phoneme_ids || !lang_ids || !boundary_ids))) {
    SetError("AetherTtsStreamPushPhonemes: invalid arguments");
    return -1;
  }
  try {
    aethertts::AudioChunkCallback cb;
    if (callback) {
      cb = [=](const float* samples, int32_t n, bool is_final) {
        return callback(samples, n, is_final ? 1 : 0, user_data) != 0;
      };
    }
    stream->impl->PushPhonemes(phoneme_ids, lang_ids, boundary_ids, count, cb);
    return 0;
  } catch (const std::exception& e) {
    SetError(e.what());
    return -1;
  } catch (...) {
    SetError("Unknown C++ exception in AetherTtsStreamPushPhonemes");
    return -1;
  }
}

int32_t AetherTtsStreamPatchPhonemes(AetherTtsStream* stream,
                                     int64_t from_global_idx,
                                     const int64_t* phoneme_ids,
                                     const int64_t* lang_ids,
                                     const int64_t* boundary_ids,
                                     int32_t count,
                                     AetherTtsAudioCallback callback,
                                     void* user_data) {
  ClearError();
  if (!stream || !stream->impl ||
      (count > 0 && (!phoneme_ids || !lang_ids || !boundary_ids))) {
    SetError("AetherTtsStreamPatchPhonemes: invalid arguments");
    return -1;
  }
  try {
    aethertts::AudioChunkCallback cb;
    if (callback) {
      cb = [=](const float* samples, int32_t n, bool is_final) {
        return callback(samples, n, is_final ? 1 : 0, user_data) != 0;
      };
    }
    stream->impl->PatchPhonemes(from_global_idx, phoneme_ids, lang_ids,
                                boundary_ids, count, cb);
    return 0;
  } catch (const std::exception& e) {
    SetError(e.what());
    return -1;
  } catch (...) {
    SetError("Unknown C++ exception in AetherTtsStreamPatchPhonemes");
    return -1;
  }
}

void AetherTtsStreamGetStats(const AetherTtsStream* stream,
                             AetherTtsStreamStats* out_stats) {
  if (!stream || !stream->impl || !out_stats) return;
  auto s = stream->impl->GetStats();
  out_stats->total_phonemes = s.total_phonemes;
  out_stats->committed_phonemes = s.committed_phonemes;
  out_stats->uncommitted_phonemes = s.uncommitted_phonemes;
  out_stats->total_frames = s.total_frames;
  out_stats->total_samples = s.total_samples;
  out_stats->speculative_emits = s.speculative_emits;
  out_stats->patches_applied = s.patches_applied;
  out_stats->patches_clipped_by_commit = s.patches_clipped_by_commit;
  out_stats->ttfa_ms = s.ttfa_ms;
  out_stats->total_ms = s.total_ms;
}

const char* AetherTtsLastError(void) { return g_last_error.c_str(); }

}  // extern "C"
