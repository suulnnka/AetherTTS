export interface AetherTtsConfig {
  /** Directory containing onnx_meta.json, *_step[.int8].onnx, and lexicon/ */
  modelDir: string;
  /** Optional override directory containing zh_chars.tsv, zh_words.tsv, en_words.tsv */
  lexiconDir?: string;
  /** Prefer *.int8.onnx quantized models (default: true) */
  useInt8?: boolean;
  /** CPU intra-op threads for ONNX Runtime (default: 2) */
  numThreads?: number;
  /** Execution provider (default: "cpu") */
  provider?: string;
}

export interface AetherTtsStreamStats {
  totalPhonemes: number;
  committedPhonemes: number;
  uncommittedPhonemes: number;
  totalFrames: number;
  totalSamples: number;
  speculativeEmits: number;
  patchesApplied: number;
  patchesClippedByCommit: number;
  ttfaMs: number;
  totalMs: number;
}

/** Return `false` to cancel streaming early. */
export type AudioChunkCallback = (samples: Float32Array, isFinal: boolean) => boolean | void;

export type Int64ArrayLike = BigInt64Array | Int32Array | number[];

export class AetherTtsStream {
  pushText(text: string, onChunk?: AudioChunkCallback): Float32Array[];
  finish(onChunk?: AudioChunkCallback): Float32Array[];
  pushPhonemes(
    phonemeIds: Int64ArrayLike,
    langIds: Int64ArrayLike,
    boundaryIds: Int64ArrayLike,
    onChunk?: AudioChunkCallback
  ): Float32Array[];
  patchPhonemes(
    fromGlobalIdx: number,
    phonemeIds: Int64ArrayLike,
    langIds: Int64ArrayLike,
    boundaryIds: Int64ArrayLike,
    onChunk?: AudioChunkCallback
  ): Float32Array[];
  reset(speed?: number): void;
  stats(): AetherTtsStreamStats;
  close(): void;
}

export class AetherTtsEngine {
  readonly sampleRate: number;
  readonly chunkSize: number;
  readonly lookahead: number;

  constructor(config: AetherTtsConfig);
  synthesize(text: string, speed?: number): Float32Array;
  createStream(speed?: number): AetherTtsStream;
  close(): void;
}

export function saveWav(
  filePath: string,
  samplesOrChunks: Float32Array | Float32Array[],
  sampleRate?: number
): void;
