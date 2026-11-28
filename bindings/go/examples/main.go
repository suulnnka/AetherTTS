package main

import (
	"fmt"
	"log"
	"os"

	aethertts "github.com/suulnnka/AetherTTS/bindings/go"
)

func main() {
	modelDir := "../../onnx_export"
	if len(os.Args) > 1 {
		modelDir = os.Args[1]
	}
	eng, err := aethertts.NewEngine(aethertts.Config{
		ModelDir:   modelDir,
		UseInt8:    true,
		NumThreads: 2,
	})
	if err != nil {
		log.Fatalf("NewEngine: %v", err)
	}
	defer eng.Close()

	stream, err := eng.NewStream(1.0)
	if err != nil {
		log.Fatalf("NewStream: %v", err)
	}
	defer stream.Close()

	var totalSamples int
	var chunks int
	cb := func(samples []float32, isFinal bool) bool {
		if len(samples) > 0 {
			totalSamples += len(samples)
			chunks++
		}
		return true
	}

	text := "你好，请问今天北京银行的行长一会儿见吗？"
	for _, r := range text {
		if err := stream.PushText(string(r), cb); err != nil {
			log.Fatalf("PushText: %v", err)
		}
	}
	if err := stream.Finish(cb); err != nil {
		log.Fatalf("Finish: %v", err)
	}

	st := stream.Stats()
	dur := float64(totalSamples) / float64(eng.SampleRate())
	fmt.Printf("[Go cgo Streaming] sr=%d | phonemes=%d | chunks=%d | audio=%.2fs | TTFA=%.1fms | total=%.1fms | RTF=%.3f | patches=%d\n",
		eng.SampleRate(), st.TotalPhonemes, chunks, dur, st.TtfaMs, st.TotalMs, (st.TotalMs/1000.0)/dur, st.PatchesApplied)
}
