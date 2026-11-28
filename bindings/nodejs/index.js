'use strict';

const fs = require('fs');
const path = require('path');

function loadNativeAddon() {
  const candidates = [
    path.join(__dirname, 'build', 'aethertts_node.node'),
    path.join(__dirname, 'build', 'Release', 'aethertts_node.node'),
    path.join(__dirname, 'build', 'Debug', 'aethertts_node.node'),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) {
      return require(p);
    }
  }
  throw new Error(
    'aethertts_node.node not found. Please build the N-API addon first:\n' +
      '  cd bindings/nodejs && npm run build'
  );
}

const native = loadNativeAddon();

class AetherTtsStream {
  /**
   * @param {AetherTtsEngine} engine
   * @param {number} [speed=1.0]
   */
  constructor(engine, speed = 1.0) {
    this._engine = engine;
    this._handle = native.createStream(engine._handle, speed);
  }

  /**
   * Push incremental UTF-8 text (supports 1 char at a time with 0-char CJK delay
   * and automatic in-place lookahead phoneme patching).
   * @param {string} text
   * @param {(samples: Float32Array, isFinal: boolean) => (boolean | void)} [onChunk]
   * @returns {Float32Array[]}
   */
  pushText(text, onChunk) {
    return native.streamPushText(this._handle, String(text), onChunk);
  }

  /**
   * Emit <eos> and flush all remaining audio chunks.
   * @param {(samples: Float32Array, isFinal: boolean) => (boolean | void)} [onChunk]
   * @returns {Float32Array[]}
   */
  finish(onChunk) {
    return native.streamFinish(this._handle, onChunk);
  }

  /**
   * Low-level phoneme push API.
   * @param {BigInt64Array | Int32Array | number[]} phonemeIds
   * @param {BigInt64Array | Int32Array | number[]} langIds
   * @param {BigInt64Array | Int32Array | number[]} boundaryIds
   * @param {(samples: Float32Array, isFinal: boolean) => (boolean | void)} [onChunk]
   * @returns {Float32Array[]}
   */
  pushPhonemes(phonemeIds, langIds, boundaryIds, onChunk) {
    return native.streamPushPhonemes(
      this._handle,
      phonemeIds,
      langIds,
      boundaryIds,
      onChunk
    );
  }

  /**
   * Low-level uncommitted lookahead phoneme patch API.
   * Already-committed phonemes (< committedPhonemes) are strictly frozen.
   * @param {number} fromGlobalIdx
   * @param {BigInt64Array | Int32Array | number[]} phonemeIds
   * @param {BigInt64Array | Int32Array | number[]} langIds
   * @param {BigInt64Array | Int32Array | number[]} boundaryIds
   * @param {(samples: Float32Array, isFinal: boolean) => (boolean | void)} [onChunk]
   * @returns {Float32Array[]}
   */
  patchPhonemes(fromGlobalIdx, phonemeIds, langIds, boundaryIds, onChunk) {
    return native.streamPatchPhonemes(
      this._handle,
      fromGlobalIdx,
      phonemeIds,
      langIds,
      boundaryIds,
      onChunk
    );
  }

  /** @param {number} [speed=1.0] */
  reset(speed = 1.0) {
    native.streamReset(this._handle, speed);
  }

  stats() {
    return native.streamGetStats(this._handle);
  }

  close() {
    if (this._handle) {
      native.destroyStream(this._handle);
      this._handle = null;
    }
  }
}

class AetherTtsEngine {
  /**
   * @param {{
   *   modelDir: string,
   *   lexiconDir?: string,
   *   useInt8?: boolean,
   *   numThreads?: number,
   *   provider?: string,
   * }} config
   */
  constructor(config = {}) {
    if (!config.modelDir) {
      throw new Error('AetherTtsEngine requires config.modelDir');
    }
    const modelDir = path.resolve(config.modelDir);
    const lexiconDir = config.lexiconDir ? path.resolve(config.lexiconDir) : null;
    const useInt8 = config.useInt8 !== undefined ? Boolean(config.useInt8) : true;
    const numThreads = config.numThreads !== undefined ? Number(config.numThreads) : 2;
    const provider = config.provider || 'cpu';

    this._handle = native.createEngine(
      modelDir,
      lexiconDir,
      useInt8,
      numThreads,
      provider
    );
    const info = native.getEngineInfo(this._handle);
    this.sampleRate = info.sampleRate;
    this.chunkSize = info.chunkSize;
    this.lookahead = info.lookahead;
  }

  /**
   * One-shot synthesis returning float32 PCM samples.
   * @param {string} text
   * @param {number} [speed=1.0]
   * @returns {Float32Array}
   */
  synthesize(text, speed = 1.0) {
    return native.synthesize(this._handle, String(text), speed);
  }

  /**
   * Create a bidirectional streaming synthesis session.
   * @param {number} [speed=1.0]
   * @returns {AetherTtsStream}
   */
  createStream(speed = 1.0) {
    return new AetherTtsStream(this, speed);
  }

  close() {
    if (this._handle) {
      native.destroyEngine(this._handle);
      this._handle = null;
    }
  }
}

/**
 * Pure Node.js 16-bit mono PCM WAV writer (zero dependencies).
 * @param {string} filePath
 * @param {Float32Array | Float32Array[]} samplesOrChunks
 * @param {number} [sampleRate=24000]
 */
function saveWav(filePath, samplesOrChunks, sampleRate = 24000) {
  const chunks = Array.isArray(samplesOrChunks) ? samplesOrChunks : [samplesOrChunks];
  let totalSamples = 0;
  for (const c of chunks) totalSamples += c.length;

  const dataBytes = totalSamples * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0, 4, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 4, 'ascii');
  buf.write('fmt ', 12, 4, 'ascii');
  buf.writeUInt32LE(16, 16); // PCM fmt chunk size
  buf.writeUInt16LE(1, 20);  // PCM format
  buf.writeUInt16LE(1, 22);  // Mono
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 4, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);

  let off = 44;
  for (const c of chunks) {
    for (let i = 0; i < c.length; i++) {
      let v = c[i];
      if (v > 1.0) v = 1.0;
      else if (v < -1.0) v = -1.0;
      buf.writeInt16LE(Math.round(v * 32767.0), off);
      off += 2;
    }
  }
  fs.writeFileSync(filePath, buf);
}

module.exports = {
  AetherTtsEngine,
  AetherTtsStream,
  saveWav,
};
