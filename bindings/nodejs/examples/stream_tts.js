'use strict';

const assert = require('assert');
const { AetherTtsEngine, saveWav } = require('..');

const modelDir = process.argv[2] || '../../onnx_export';
const outWav = process.argv[3] || '/tmp/out_nodejs_stream.wav';
const text = '你好，请问今天北京银行的行长一会儿见吗？帮我把 Wi-Fi 切换到 5G。';

const engine = new AetherTtsEngine({
  modelDir,
  useInt8: true,
  numThreads: 2,
});

// 1. One-shot synthesis
const oneshot = engine.synthesize(text, 1.0);
assert(oneshot instanceof Float32Array && oneshot.length > 24000);

// 2. True 1-char LLM streaming (zero CJK frontend delay + live lookahead patching)
const stream = engine.createStream(1.0);
const chunks = [];
let totalSamples = 0;
let firstAudioChar = -1;

const onChunk = (samples, _isFinal) => {
  if (samples.length > 0) {
    chunks.push(samples);
    totalSamples += samples.length;
  }
  return true;
};

const chars = Array.from(text);
for (let i = 0; i < chars.length; i++) {
  stream.pushText(chars[i], onChunk);
  if (firstAudioChar < 0 && totalSamples > 0) {
    firstAudioChar = i + 1;
  }
}
stream.finish(onChunk);

const st = stream.stats();
assert(firstAudioChar > 0 && firstAudioChar <= 6);
assert(st.patchesApplied > 0);
assert(st.patchesClippedByCommit === 0);

saveWav(outWav, chunks, engine.sampleRate);
const durSec = totalSamples / engine.sampleRate;
const rtf = (st.totalMs / 1000.0) / Math.max(durSec, 1e-6);

console.log(
  `[Node.js N-API Streaming] sr=${engine.sampleRate} | phonemes=${st.totalPhonemes} | ` +
    `chunks=${chunks.length} | audio=${durSec.toFixed(2)}s | TTFA=${st.ttfaMs.toFixed(1)}ms | ` +
    `total=${st.totalMs.toFixed(1)}ms | RTF=${rtf.toFixed(3)} | ` +
    `patches=${st.patchesApplied} (clipped=${st.patchesClippedByCommit}) | ` +
    `first_audio_at_char=${firstAudioChar} -> ${outWav}`
);

// 3. Verify low-level pushPhonemes + patchPhonemes commit barrier
stream.reset(1.0);
const p = new Array(16).fill(48);
const l = new Array(16).fill(1);
const b = new Array(16).fill(1);
p[0] = 1; l[0] = 0; b[0] = 0;
stream.pushPhonemes(p, l, b);
assert.strictEqual(stream.stats().committedPhonemes, 8);
stream.patchPhonemes(2, [48, 48, 48, 48, 48, 48, 49, 49], l.slice(0, 8), b.slice(0, 8));
assert.strictEqual(stream.stats().committedPhonemes, 8);
assert(stream.stats().patchesClippedByCommit >= 1);
const tail = stream.finish();
assert(tail.length > 0);
console.log('[Node.js N-API] Low-level pushPhonemes/patchPhonemes & commit-barrier verified!');

stream.close();
engine.close();
