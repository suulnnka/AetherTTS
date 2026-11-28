#define NAPI_VERSION 6
#include <node_api.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "aethertts/c_api.h"

typedef struct {
  AetherTtsEngine* ptr;
} EngineBox;

typedef struct {
  AetherTtsStream* ptr;
  napi_ref engine_ref;
} StreamBox;

typedef struct {
  napi_env env;
  napi_value cb;
  napi_value chunks_arr;
  uint32_t chunk_idx;
  int has_cb;
  int has_exception;
} JsCallbackCtx;

static void ThrowError(napi_env env, const char* msg) {
  napi_throw_error(env, NULL, (msg && msg[0]) ? msg : "AetherTTS native error");
}

static char* DupJsString(napi_env env, napi_value val) {
  size_t len = 0;
  if (napi_get_value_string_utf8(env, val, NULL, 0, &len) != napi_ok) {
    return NULL;
  }
  char* buf = (char*)malloc(len + 1);
  if (!buf) return NULL;
  size_t written = 0;
  napi_get_value_string_utf8(env, val, buf, len + 1, &written);
  buf[written] = '\0';
  return buf;
}

static int ExtractInt64Array(napi_env env,
                             napi_value val,
                             int64_t** out_data,
                             int32_t* out_len) {
  bool is_typed = false;
  napi_is_typedarray(env, val, &is_typed);
  if (is_typed) {
    napi_typedarray_type ttype;
    size_t len = 0;
    void* data = NULL;
    napi_value ab;
    size_t byte_off = 0;
    if (napi_get_typedarray_info(env, val, &ttype, &len, &data, &ab, &byte_off) != napi_ok) {
      return 0;
    }
    int64_t* buf = (int64_t*)malloc((len > 0 ? len : 1) * sizeof(int64_t));
    if (!buf) return 0;
    if (ttype == napi_bigint64_array) {
      memcpy(buf, data, len * sizeof(int64_t));
    } else if (ttype == napi_int32_array) {
      const int32_t* src = (const int32_t*)data;
      for (size_t i = 0; i < len; ++i) buf[i] = (int64_t)src[i];
    } else if (ttype == napi_uint32_array) {
      const uint32_t* src = (const uint32_t*)data;
      for (size_t i = 0; i < len; ++i) buf[i] = (int64_t)src[i];
    } else {
      free(buf);
      return 0;
    }
    *out_data = buf;
    *out_len = (int32_t)len;
    return 1;
  }

  bool is_arr = false;
  napi_is_array(env, val, &is_arr);
  if (!is_arr) return 0;
  uint32_t len = 0;
  napi_get_array_length(env, val, &len);
  int64_t* buf = (int64_t*)malloc((len > 0 ? len : 1) * sizeof(int64_t));
  if (!buf) return 0;
  for (uint32_t i = 0; i < len; ++i) {
    napi_value elem;
    napi_get_element(env, val, i, &elem);
    int64_t v = 0;
    if (napi_get_value_int64(env, elem, &v) != napi_ok) {
      bool lossless = false;
      if (napi_get_value_bigint_int64(env, elem, &v, &lossless) != napi_ok) {
        free(buf);
        return 0;
      }
    }
    buf[i] = v;
  }
  *out_data = buf;
  *out_len = (int32_t)len;
  return 1;
}

static napi_value MakeFloat32Array(napi_env env,
                                   const float* samples,
                                   int32_t n_samples) {
  size_t byte_len = (n_samples > 0) ? ((size_t)n_samples * sizeof(float)) : 0;
  void* dst = NULL;
  napi_value ab;
  napi_create_arraybuffer(env, byte_len, &dst, &ab);
  if (byte_len > 0 && samples && dst) {
    memcpy(dst, samples, byte_len);
  }
  napi_value f32;
  napi_create_typedarray(env, napi_float32_array,
                         n_samples > 0 ? (size_t)n_samples : 0, ab, 0, &f32);
  return f32;
}

static int32_t OnAudioBridge(const float* samples,
                             int32_t n_samples,
                             int32_t is_final,
                             void* user_data) {
  JsCallbackCtx* ctx = (JsCallbackCtx*)user_data;
  if (!ctx || ctx->has_exception) return 0;

  napi_handle_scope scope;
  napi_open_handle_scope(ctx->env, &scope);

  int32_t cont = 1;
  if (ctx->has_cb) {
    napi_value f32 = MakeFloat32Array(ctx->env, samples, n_samples);
    napi_value fin_v;
    napi_get_boolean(ctx->env, is_final != 0, &fin_v);
    napi_value argv[2] = {f32, fin_v};
    napi_value global, ret;
    napi_get_global(ctx->env, &global);
    napi_status st = napi_call_function(ctx->env, global, ctx->cb, 2, argv, &ret);
    if (st != napi_ok) {
      ctx->has_exception = 1;
      cont = 0;
    } else {
      napi_valuetype rtype;
      napi_typeof(ctx->env, ret, &rtype);
      if (rtype == napi_boolean) {
        bool b = true;
        napi_get_value_bool(ctx->env, ret, &b);
        if (!b) cont = 0;
      }
    }
  } else if (samples && n_samples > 0) {
    napi_value f32 = MakeFloat32Array(ctx->env, samples, n_samples);
    napi_set_element(ctx->env, ctx->chunks_arr, ctx->chunk_idx++, f32);
  }

  napi_close_handle_scope(ctx->env, scope);
  return cont;
}

static void FinalizeEngine(napi_env env, void* data, void* hint) {
  (void)env;
  (void)hint;
  EngineBox* box = (EngineBox*)data;
  if (box) {
    if (box->ptr) {
      AetherTtsDestroyEngine(box->ptr);
      box->ptr = NULL;
    }
    free(box);
  }
}

static void FinalizeStream(napi_env env, void* data, void* hint) {
  (void)hint;
  StreamBox* box = (StreamBox*)data;
  if (box) {
    if (box->ptr) {
      AetherTtsDestroyStream(box->ptr);
      box->ptr = NULL;
    }
    if (box->engine_ref) {
      napi_delete_reference(env, box->engine_ref);
      box->engine_ref = NULL;
    }
    free(box);
  }
}

/* createEngine(modelDir, lexiconDir, useInt8, numThreads, provider) -> External */
static napi_value JsCreateEngine(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value argv[5];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  if (argc < 1) {
    ThrowError(env, "createEngine requires at least modelDir");
    return NULL;
  }

  AetherTtsConfig cfg;
  AetherTtsDefaultConfig(&cfg);

  char* model_dir = DupJsString(env, argv[0]);
  char* lexicon_dir = NULL;
  char* provider = NULL;

  if (argc >= 2) {
    napi_valuetype t;
    napi_typeof(env, argv[1], &t);
    if (t == napi_string) lexicon_dir = DupJsString(env, argv[1]);
  }
  if (argc >= 3) {
    bool use_int8 = true;
    if (napi_get_value_bool(env, argv[2], &use_int8) == napi_ok) {
      cfg.use_int8 = use_int8 ? 1 : 0;
    }
  }
  if (argc >= 4) {
    int32_t threads = 2;
    if (napi_get_value_int32(env, argv[3], &threads) == napi_ok) {
      cfg.num_threads = threads;
    }
  }
  if (argc >= 5) {
    napi_valuetype t;
    napi_typeof(env, argv[4], &t);
    if (t == napi_string) provider = DupJsString(env, argv[4]);
  }

  cfg.model_dir = model_dir;
  cfg.lexicon_dir = (lexicon_dir && lexicon_dir[0]) ? lexicon_dir : NULL;
  cfg.provider = (provider && provider[0]) ? provider : "cpu";

  AetherTtsEngine* eng = AetherTtsCreateEngine(&cfg);
  free(model_dir);
  free(lexicon_dir);
  free(provider);

  if (!eng) {
    ThrowError(env, AetherTtsLastError());
    return NULL;
  }

  EngineBox* box = (EngineBox*)calloc(1, sizeof(EngineBox));
  box->ptr = eng;
  napi_value ext;
  napi_create_external(env, box, FinalizeEngine, NULL, &ext);
  return ext;
}

static EngineBox* UnwrapEngine(napi_env env, napi_value v) {
  EngineBox* box = NULL;
  if (napi_get_value_external(env, v, (void**)&box) != napi_ok || !box || !box->ptr) {
    ThrowError(env, "AetherTtsEngine handle is closed or invalid");
    return NULL;
  }
  return box;
}

static StreamBox* UnwrapStream(napi_env env, napi_value v) {
  StreamBox* box = NULL;
  if (napi_get_value_external(env, v, (void**)&box) != napi_ok || !box || !box->ptr) {
    ThrowError(env, "AetherTtsStream handle is closed or invalid");
    return NULL;
  }
  return box;
}

static napi_value JsDestroyEngine(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  EngineBox* box = NULL;
  if (argc >= 1 && napi_get_value_external(env, argv[0], (void**)&box) == napi_ok && box && box->ptr) {
    AetherTtsDestroyEngine(box->ptr);
    box->ptr = NULL;
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value JsGetEngineInfo(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  EngineBox* box = UnwrapEngine(env, argv[0]);
  if (!box) return NULL;

  napi_value obj, sr, cs, la;
  napi_create_object(env, &obj);
  napi_create_int32(env, AetherTtsGetSampleRate(box->ptr), &sr);
  napi_create_int32(env, AetherTtsGetChunkSize(box->ptr), &cs);
  napi_create_int32(env, AetherTtsGetLookahead(box->ptr), &la);
  napi_set_named_property(env, obj, "sampleRate", sr);
  napi_set_named_property(env, obj, "chunkSize", cs);
  napi_set_named_property(env, obj, "lookahead", la);
  return obj;
}

static napi_value JsSynthesize(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value argv[3];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  if (argc < 2) {
    ThrowError(env, "synthesize requires (engine, text, speed?)");
    return NULL;
  }
  EngineBox* box = UnwrapEngine(env, argv[0]);
  if (!box) return NULL;

  char* text = DupJsString(env, argv[1]);
  if (!text) {
    ThrowError(env, "text must be a string");
    return NULL;
  }
  double speed = 1.0;
  if (argc >= 3) napi_get_value_double(env, argv[2], &speed);

  AetherTtsAudio* audio = AetherTtsSynthesize(box->ptr, text, (float)speed);
  free(text);
  if (!audio) {
    ThrowError(env, AetherTtsLastError());
    return NULL;
  }
  napi_value out = MakeFloat32Array(env, audio->samples, audio->n_samples);
  AetherTtsDestroyAudio(audio);
  return out;
}

static napi_value JsCreateStream(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  if (argc < 1) {
    ThrowError(env, "createStream requires (engine, speed?)");
    return NULL;
  }
  EngineBox* ebox = UnwrapEngine(env, argv[0]);
  if (!ebox) return NULL;
  double speed = 1.0;
  if (argc >= 2) napi_get_value_double(env, argv[1], &speed);

  AetherTtsStream* s = AetherTtsCreateStream(ebox->ptr, (float)speed);
  if (!s) {
    ThrowError(env, AetherTtsLastError());
    return NULL;
  }

  StreamBox* sbox = (StreamBox*)calloc(1, sizeof(StreamBox));
  sbox->ptr = s;
  napi_create_reference(env, argv[0], 1, &sbox->engine_ref);

  napi_value ext;
  napi_create_external(env, sbox, FinalizeStream, NULL, &ext);
  return ext;
}

static napi_value JsDestroyStream(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  StreamBox* box = NULL;
  if (argc >= 1 && napi_get_value_external(env, argv[0], (void**)&box) == napi_ok && box) {
    if (box->ptr) {
      AetherTtsDestroyStream(box->ptr);
      box->ptr = NULL;
    }
    if (box->engine_ref) {
      napi_delete_reference(env, box->engine_ref);
      box->engine_ref = NULL;
    }
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value JsStreamReset(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  StreamBox* box = UnwrapStream(env, argv[0]);
  if (!box) return NULL;
  double speed = 1.0;
  if (argc >= 2) napi_get_value_double(env, argv[1], &speed);
  AetherTtsStreamReset(box->ptr, (float)speed);
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static void InitCbCtx(napi_env env,
                      JsCallbackCtx* ctx,
                      int has_cb_arg,
                      napi_value cb_val) {
  memset(ctx, 0, sizeof(*ctx));
  ctx->env = env;
  if (has_cb_arg) {
    napi_valuetype t;
    napi_typeof(env, cb_val, &t);
    if (t == napi_function) {
      ctx->has_cb = 1;
      ctx->cb = cb_val;
    }
  }
  napi_create_array(env, &ctx->chunks_arr);
}

static napi_value JsStreamPushText(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value argv[3];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  if (argc < 2) {
    ThrowError(env, "streamPushText requires (stream, text, onChunk?)");
    return NULL;
  }
  StreamBox* box = UnwrapStream(env, argv[0]);
  if (!box) return NULL;
  char* text = DupJsString(env, argv[1]);
  if (!text) {
    ThrowError(env, "text must be a string");
    return NULL;
  }

  JsCallbackCtx ctx;
  InitCbCtx(env, &ctx, argc >= 3, argc >= 3 ? argv[2] : NULL);

  int32_t rc = AetherTtsStreamPushText(box->ptr, text, OnAudioBridge, &ctx);
  free(text);
  if (ctx.has_exception) return NULL;
  if (rc != 0) {
    ThrowError(env, AetherTtsLastError());
    return NULL;
  }
  return ctx.chunks_arr;
}

static napi_value JsStreamFinish(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  if (argc < 1) {
    ThrowError(env, "streamFinish requires (stream, onChunk?)");
    return NULL;
  }
  StreamBox* box = UnwrapStream(env, argv[0]);
  if (!box) return NULL;

  JsCallbackCtx ctx;
  InitCbCtx(env, &ctx, argc >= 2, argc >= 2 ? argv[1] : NULL);

  int32_t rc = AetherTtsStreamFinish(box->ptr, OnAudioBridge, &ctx);
  if (ctx.has_exception) return NULL;
  if (rc != 0) {
    ThrowError(env, AetherTtsLastError());
    return NULL;
  }
  return ctx.chunks_arr;
}

static napi_value JsStreamPushPhonemes(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value argv[5];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  if (argc < 4) {
    ThrowError(env, "streamPushPhonemes requires (stream, phonemeIds, langIds, boundaryIds, onChunk?)");
    return NULL;
  }
  StreamBox* box = UnwrapStream(env, argv[0]);
  if (!box) return NULL;

  int64_t *p = NULL, *l = NULL, *b = NULL;
  int32_t np = 0, nl = 0, nb = 0;
  if (!ExtractInt64Array(env, argv[1], &p, &np) ||
      !ExtractInt64Array(env, argv[2], &l, &nl) ||
      !ExtractInt64Array(env, argv[3], &b, &nb) ||
      np != nl || np != nb) {
    free(p);
    free(l);
    free(b);
    ThrowError(env, "phonemeIds, langIds, boundaryIds must be equal-length arrays");
    return NULL;
  }

  JsCallbackCtx ctx;
  InitCbCtx(env, &ctx, argc >= 5, argc >= 5 ? argv[4] : NULL);
  int32_t rc = AetherTtsStreamPushPhonemes(box->ptr, p, l, b, np, OnAudioBridge, &ctx);
  free(p);
  free(l);
  free(b);
  if (ctx.has_exception) return NULL;
  if (rc != 0) {
    ThrowError(env, AetherTtsLastError());
    return NULL;
  }
  return ctx.chunks_arr;
}

static napi_value JsStreamPatchPhonemes(napi_env env, napi_callback_info info) {
  size_t argc = 6;
  napi_value argv[6];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  if (argc < 5) {
    ThrowError(env, "streamPatchPhonemes requires (stream, fromGlobalIdx, phonemeIds, langIds, boundaryIds, onChunk?)");
    return NULL;
  }
  StreamBox* box = UnwrapStream(env, argv[0]);
  if (!box) return NULL;

  int64_t from_idx = 0;
  if (napi_get_value_int64(env, argv[1], &from_idx) != napi_ok) {
    ThrowError(env, "fromGlobalIdx must be an integer");
    return NULL;
  }

  int64_t *p = NULL, *l = NULL, *b = NULL;
  int32_t np = 0, nl = 0, nb = 0;
  if (!ExtractInt64Array(env, argv[2], &p, &np) ||
      !ExtractInt64Array(env, argv[3], &l, &nl) ||
      !ExtractInt64Array(env, argv[4], &b, &nb) ||
      np != nl || np != nb) {
    free(p);
    free(l);
    free(b);
    ThrowError(env, "phonemeIds, langIds, boundaryIds must be equal-length arrays");
    return NULL;
  }

  JsCallbackCtx ctx;
  InitCbCtx(env, &ctx, argc >= 6, argc >= 6 ? argv[5] : NULL);
  int32_t rc = AetherTtsStreamPatchPhonemes(box->ptr, from_idx, p, l, b, np, OnAudioBridge, &ctx);
  free(p);
  free(l);
  free(b);
  if (ctx.has_exception) return NULL;
  if (rc != 0) {
    ThrowError(env, AetherTtsLastError());
    return NULL;
  }
  return ctx.chunks_arr;
}

static napi_value JsStreamGetStats(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
  StreamBox* box = UnwrapStream(env, argv[0]);
  if (!box) return NULL;

  AetherTtsStreamStats s;
  AetherTtsStreamGetStats(box->ptr, &s);

  napi_value obj;
  napi_create_object(env, &obj);
  napi_value v;
#define SET_I64(key, field)                              \
  do {                                                   \
    napi_create_double(env, (double)(s.field), &v);      \
    napi_set_named_property(env, obj, key, v);           \
  } while (0)
#define SET_F64(key, field)                              \
  do {                                                   \
    napi_create_double(env, s.field, &v);                \
    napi_set_named_property(env, obj, key, v);           \
  } while (0)

  SET_I64("totalPhonemes", total_phonemes);
  SET_I64("committedPhonemes", committed_phonemes);
  SET_I64("uncommittedPhonemes", uncommitted_phonemes);
  SET_I64("totalFrames", total_frames);
  SET_I64("totalSamples", total_samples);
  SET_I64("speculativeEmits", speculative_emits);
  SET_I64("patchesApplied", patches_applied);
  SET_I64("patchesClippedByCommit", patches_clipped_by_commit);
  SET_F64("ttfaMs", ttfa_ms);
  SET_F64("totalMs", total_ms);
#undef SET_I64
#undef SET_F64
  return obj;
}

static napi_value Init(napi_env env, napi_value exports) {
  napi_property_descriptor props[] = {
      {"createEngine", 0, JsCreateEngine, 0, 0, 0, napi_default, 0},
      {"destroyEngine", 0, JsDestroyEngine, 0, 0, 0, napi_default, 0},
      {"getEngineInfo", 0, JsGetEngineInfo, 0, 0, 0, napi_default, 0},
      {"synthesize", 0, JsSynthesize, 0, 0, 0, napi_default, 0},
      {"createStream", 0, JsCreateStream, 0, 0, 0, napi_default, 0},
      {"destroyStream", 0, JsDestroyStream, 0, 0, 0, napi_default, 0},
      {"streamReset", 0, JsStreamReset, 0, 0, 0, napi_default, 0},
      {"streamPushText", 0, JsStreamPushText, 0, 0, 0, napi_default, 0},
      {"streamFinish", 0, JsStreamFinish, 0, 0, 0, napi_default, 0},
      {"streamPushPhonemes", 0, JsStreamPushPhonemes, 0, 0, 0, napi_default, 0},
      {"streamPatchPhonemes", 0, JsStreamPatchPhonemes, 0, 0, 0, napi_default, 0},
      {"streamGetStats", 0, JsStreamGetStats, 0, 0, 0, napi_default, 0},
  };
  napi_define_properties(env, exports, sizeof(props) / sizeof(props[0]), props);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
