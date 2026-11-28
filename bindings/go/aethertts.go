package aethertts

/*
#cgo CFLAGS: -I${SRCDIR}/../../cpp/include
#cgo LDFLAGS: -L${SRCDIR}/../../cpp/build -laethertts_c_api -Wl,-rpath,${SRCDIR}/../../cpp/build
#include <stdlib.h>
#include "aethertts/c_api.h"

extern int32_t goAetherAudioBridge(float* samples, int32_t n_samples, int32_t is_final, void* user_data);

static int32_t c_audio_trampoline(const float* samples, int32_t n_samples, int32_t is_final, void* user_data) {
  return goAetherAudioBridge((float*)samples, n_samples, is_final, user_data);
}

static int32_t c_push_text(AetherTtsStream* s, const char* txt, void* ud) {
  return AetherTtsStreamPushText(s, txt, c_audio_trampoline, ud);
}

static int32_t c_finish(AetherTtsStream* s, void* ud) {
  return AetherTtsStreamFinish(s, c_audio_trampoline, ud);
}
*/
import "C"
import (
	"errors"
	"runtime/cgo"
	"unsafe"
)

type Config struct {
	ModelDir   string
	LexiconDir string
	UseInt8    bool
	NumThreads int
	Provider   string
}

type StreamStats struct {
	TotalPhonemes          int64
	CommittedPhonemes      int64
	UncommittedPhonemes    int64
	TotalFrames            int64
	TotalSamples           int64
	SpeculativeEmits       int64
	PatchesApplied         int64
	PatchesClippedByCommit int64
	TtfaMs                 float64
	TotalMs                float64
}

type AudioCallback func(samples []float32, isFinal bool) bool

//export goAetherAudioBridge
func goAetherAudioBridge(samples *C.float, nSamples C.int32_t, isFinal C.int32_t, userData unsafe.Pointer) C.int32_t {
	if userData == nil {
		return 1
	}
	h := cgo.Handle(userData)
	cb := h.Value().(AudioCallback)
	var slice []float32
	if samples != nil && nSamples > 0 {
		raw := unsafe.Slice((*float32)(unsafe.Pointer(samples)), int(nSamples))
		slice = make([]float32, len(raw))
		copy(slice, raw)
	}
	if cb(slice, isFinal != 0) {
		return 1
	}
	return 0
}

type Engine struct {
	ptr *C.AetherTtsEngine
}

func NewEngine(cfg Config) (*Engine, error) {
	var cCfg C.AetherTtsConfig
	C.AetherTtsDefaultConfig(&cCfg)

	cModel := C.CString(cfg.ModelDir)
	defer C.free(unsafe.Pointer(cModel))
	cCfg.model_dir = cModel

	if cfg.LexiconDir != "" {
		cLex := C.CString(cfg.LexiconDir)
		defer C.free(unsafe.Pointer(cLex))
		cCfg.lexicon_dir = cLex
	}
	if cfg.UseInt8 {
		cCfg.use_int8 = 1
	} else {
		cCfg.use_int8 = 0
	}
	if cfg.NumThreads > 0 {
		cCfg.num_threads = C.int32_t(cfg.NumThreads)
	}
	if cfg.Provider != "" {
		cProv := C.CString(cfg.Provider)
		defer C.free(unsafe.Pointer(cProv))
		cCfg.provider = cProv
	}

	ptr := C.AetherTtsCreateEngine(&cCfg)
	if ptr == nil {
		return nil, errors.New(C.GoString(C.AetherTtsLastError()))
	}
	return &Engine{ptr: ptr}, nil
}

func (e *Engine) Close() {
	if e.ptr != nil {
		C.AetherTtsDestroyEngine(e.ptr)
		e.ptr = nil
	}
}

func (e *Engine) SampleRate() int {
	return int(C.AetherTtsGetSampleRate(e.ptr))
}

func (e *Engine) NewStream(speed float32) (*Stream, error) {
	ptr := C.AetherTtsCreateStream(e.ptr, C.float(speed))
	if ptr == nil {
		return nil, errors.New(C.GoString(C.AetherTtsLastError()))
	}
	return &Stream{ptr: ptr}, nil
}

type Stream struct {
	ptr *C.AetherTtsStream
}

func (s *Stream) Close() {
	if s.ptr != nil {
		C.AetherTtsDestroyStream(s.ptr)
		s.ptr = nil
	}
}

func (s *Stream) Reset(speed float32) {
	C.AetherTtsStreamReset(s.ptr, C.float(speed))
}

func (s *Stream) PushText(text string, cb AudioCallback) error {
	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))
	h := cgo.NewHandle(cb)
	defer h.Delete()
	if C.c_push_text(s.ptr, cText, unsafe.Pointer(h)) != 0 {
		return errors.New(C.GoString(C.AetherTtsLastError()))
	}
	return nil
}

func (s *Stream) Finish(cb AudioCallback) error {
	h := cgo.NewHandle(cb)
	defer h.Delete()
	if C.c_finish(s.ptr, unsafe.Pointer(h)) != 0 {
		return errors.New(C.GoString(C.AetherTtsLastError()))
	}
	return nil
}

func (s *Stream) Stats() StreamStats {
	var cs C.AetherTtsStreamStats
	C.AetherTtsStreamGetStats(s.ptr, &cs)
	return StreamStats{
		TotalPhonemes:          int64(cs.total_phonemes),
		CommittedPhonemes:      int64(cs.committed_phonemes),
		UncommittedPhonemes:    int64(cs.uncommitted_phonemes),
		TotalFrames:            int64(cs.total_frames),
		TotalSamples:           int64(cs.total_samples),
		SpeculativeEmits:       int64(cs.speculative_emits),
		PatchesApplied:         int64(cs.patches_applied),
		PatchesClippedByCommit: int64(cs.patches_clipped_by_commit),
		TtfaMs:                 float64(cs.ttfa_ms),
		TotalMs:                float64(cs.total_ms),
	}
}
