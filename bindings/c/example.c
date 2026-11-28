#include <stdio.h>
#include <stdlib.h>

#include "aethertts/c_api.h"

typedef struct {
  int64_t total_samples;
  int32_t chunks;
} Ctx;

static int32_t on_audio(const float* samples,
                        int32_t n_samples,
                        int32_t is_final,
                        void* user_data) {
  Ctx* ctx = (Ctx*)user_data;
  if (samples && n_samples > 0) {
    ctx->total_samples += n_samples;
    ctx->chunks += 1;
  }
  (void)is_final;
  return 1;
}

int main(int argc, char** argv) {
  const char* model_dir = (argc > 1) ? argv[1] : "./onnx_export";

  AetherTtsConfig cfg;
  AetherTtsDefaultConfig(&cfg);
  cfg.model_dir = model_dir;
  cfg.use_int8 = 1;
  cfg.num_threads = 2;

  AetherTtsEngine* engine = AetherTtsCreateEngine(&cfg);
  if (!engine) {
    fprintf(stderr, "CreateEngine failed: %s\n", AetherTtsLastError());
    return 1;
  }

  AetherTtsStream* stream = AetherTtsCreateStream(engine, 1.0f);
  Ctx ctx = {0, 0};

  /* Simulate streaming LLM tokens (zero CJK frontend delay + lookahead patching) */
  const char* pieces[] = {"你", "好", "，", "我", "找", "银", "行", "行", "长", "。"};
  const size_t n = sizeof(pieces) / sizeof(pieces[0]);
  for (size_t i = 0; i < n; ++i) {
    if (AetherTtsStreamPushText(stream, pieces[i], on_audio, &ctx) != 0) {
      fprintf(stderr, "PushText failed: %s\n", AetherTtsLastError());
      return 1;
    }
  }
  if (AetherTtsStreamFinish(stream, on_audio, &ctx) != 0) {
    fprintf(stderr, "Finish failed: %s\n", AetherTtsLastError());
    return 1;
  }

  AetherTtsStreamStats stats;
  AetherTtsStreamGetStats(stream, &stats);
  printf("[C11 Example] sr=%d | phonemes=%lld | chunks=%d | samples=%lld | "
         "patches=%lld | TTFA=%.1fms | total=%.1fms\n",
         AetherTtsGetSampleRate(engine), (long long)stats.total_phonemes,
         ctx.chunks, (long long)ctx.total_samples,
         (long long)stats.patches_applied, stats.ttfa_ms, stats.total_ms);

  AetherTtsDestroyStream(stream);
  AetherTtsDestroyEngine(engine);
  return 0;
}
