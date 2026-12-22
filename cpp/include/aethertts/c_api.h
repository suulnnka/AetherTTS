#ifndef AETHERTTS_C_API_H_
#define AETHERTTS_C_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#ifdef AETHERTTS_BUILD_SHARED_LIBS
#define AETHERTTS_API __declspec(dllexport)
#elif defined(AETHERTTS_USE_SHARED_LIBS)
#define AETHERTTS_API __declspec(dllimport)
#else
#define AETHERTTS_API
#endif
#else
#define AETHERTTS_API __attribute__((visibility("default")))
#endif

typedef struct AetherTtsEngine AetherTtsEngine;
typedef struct AetherTtsStream AetherTtsStream;

typedef struct AetherTtsConfig {
  /* Directory containing onnx_meta.json, *_step[.int8].onnx, and lexicon/ */
  const char* model_dir;
  /* Optional override directory for zh_chars.tsv / zh_words.tsv / en_words.tsv.
     If NULL or empty, defaults to "<model_dir>/lexicon". */
  const char* lexicon_dir;
  /* 0 = use FP32 *.onnx; 1 = prefer *.int8.onnx (default); 2 = run the same INT8 weights as
     W8A8, i.e. ONNX Runtime's int8 GEMM with dynamically quantized activations (about a third
     less resident memory, but the output is no longer FP32-equivalent; needs the W8A32 export) */
  int32_t use_int8;
  /* Intra-op CPU threads for ONNX Runtime (default 2 when <= 0) */
  int32_t num_threads;
  /* Execution provider: NULL or "cpu" (future: "coreml", "nnapi", "cuda") */
  const char* provider;
} AetherTtsConfig;

typedef struct AetherTtsAudio {
  const float* samples;
  int32_t n_samples;
  int32_t sample_rate;
} AetherTtsAudio;

typedef struct AetherTtsStreamStats {
  int64_t total_phonemes;
  int64_t committed_phonemes;
  int64_t uncommitted_phonemes;
  int64_t total_frames;
  int64_t total_samples;
  int64_t speculative_emits;
  int64_t patches_applied;
  int64_t patches_clipped_by_commit;
  double ttfa_ms;
  double total_ms;
} AetherTtsStreamStats;

/* Streaming audio callback.
   Return 1 to continue synthesis, 0 to cancel early. */
typedef int32_t (*AetherTtsAudioCallback)(const float* samples,
                                          int32_t n_samples,
                                          int32_t is_final,
                                          void* user_data);

/* Fill config with sensible defaults. */
AETHERTTS_API void AetherTtsDefaultConfig(AetherTtsConfig* config);

/* Create / destroy a reusable, thread-safe engine holding ONNX sessions & lexicon. */
AETHERTTS_API AetherTtsEngine* AetherTtsCreateEngine(
    const AetherTtsConfig* config);
AETHERTTS_API void AetherTtsDestroyEngine(AetherTtsEngine* engine);

/* Query engine metadata. */
AETHERTTS_API int32_t AetherTtsGetSampleRate(const AetherTtsEngine* engine);
AETHERTTS_API int32_t AetherTtsGetChunkSize(const AetherTtsEngine* engine);
AETHERTTS_API int32_t AetherTtsGetLookahead(const AetherTtsEngine* engine);
/* Active quantization scheme: "w8a32_qad", "w8a32", "w8a8_qad", "w8a8", "int8", or "fp32". */
AETHERTTS_API const char* AetherTtsGetQuantizationScheme(
    const AetherTtsEngine* engine);
/* Model language from onnx_meta.json: "zh", "en", or "bilingual". */
AETHERTTS_API const char* AetherTtsGetLanguage(const AetherTtsEngine* engine);

/* Text -> phoneme ids with the engine's built-in frontend (no model run).
   Returns the total token count (including <bos>/<eos>). If max_count >= total
   and the buffers are non-NULL, fills phoneme_ids / lang_ids / boundary_ids
   (each max_count entries). Useful for debugging and Python<->C++ parity tests. */
AETHERTTS_API int32_t AetherTtsTextToPhonemes(
    const AetherTtsEngine* engine,
    const char* utf8_text,
    int32_t max_count,
    int64_t* phoneme_ids,
    int64_t* lang_ids,
    int64_t* boundary_ids);

/* One-shot synthesis (convenience wrapper over streaming engine). */
AETHERTTS_API AetherTtsAudio* AetherTtsSynthesize(
    const AetherTtsEngine* engine,
    const char* utf8_text,
    float speed);
AETHERTTS_API void AetherTtsDestroyAudio(AetherTtsAudio* audio);

/* True bidirectional streaming session API (zero-delay speculative frontend +
   uncommitted lookahead phoneme patching). One stream per utterance. */
AETHERTTS_API AetherTtsStream* AetherTtsCreateStream(
    const AetherTtsEngine* engine,
    float speed);
AETHERTTS_API void AetherTtsDestroyStream(AetherTtsStream* stream);
AETHERTTS_API void AetherTtsStreamReset(AetherTtsStream* stream, float speed);

/* Push incremental UTF-8 text (even 1 character at a time from an LLM).
   Zero frontend holdback for CJK: phonemes are speculatively pushed into the
   downstream L=8 lookahead buffer immediately, and patched in-place if later
   characters change pronunciation/sandhi/erhua/word-boundaries before commit.
   Returns 0 on success, non-zero on error. */
AETHERTTS_API int32_t AetherTtsStreamPushText(
    AetherTtsStream* stream,
    const char* utf8_text,
    AetherTtsAudioCallback callback,
    void* user_data);

/* Signal end of text stream, emit <eos>, and flush all remaining audio.
   Returns 0 on success, non-zero on error. */
AETHERTTS_API int32_t AetherTtsStreamFinish(
    AetherTtsStream* stream,
    AetherTtsAudioCallback callback,
    void* user_data);

/* Low-level phoneme push & uncommitted lookahead patch APIs (for custom frontends
   or direct inspection of the speculative patch protocol). */
AETHERTTS_API int32_t AetherTtsStreamPushPhonemes(
    AetherTtsStream* stream,
    const int64_t* phoneme_ids,
    const int64_t* lang_ids,
    const int64_t* boundary_ids,
    int32_t count,
    AetherTtsAudioCallback callback,
    void* user_data);

AETHERTTS_API int32_t AetherTtsStreamPatchPhonemes(
    AetherTtsStream* stream,
    int64_t from_global_idx,
    const int64_t* phoneme_ids,
    const int64_t* lang_ids,
    const int64_t* boundary_ids,
    int32_t count,
    AetherTtsAudioCallback callback,
    void* user_data);

AETHERTTS_API void AetherTtsStreamGetStats(
    const AetherTtsStream* stream,
    AetherTtsStreamStats* out_stats);

/* Last error message on the current thread (empty string if none). */
AETHERTTS_API const char* AetherTtsLastError(void);

#ifdef __cplusplus
}
#endif

#endif  // AETHERTTS_C_API_H_
