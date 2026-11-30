/**
 * anotheropencc — Zero-dependency TypeScript AOCC02/AOCC03 INT8 inference engine.
 * Works in Node.js, Bun, Deno, and Browsers using the exact same .aocc binary as the Rust crate.
 */

const CJK_START = 0x4e00;
const CJK_END = 0x9fff;
const CJK_LEN = CJK_END - CJK_START + 1;

const PAD_ID = 0;
const BOS_ID = 1;
const EOS_ID = 2;
const UNK_ID = 3;
const ENG_ID = 4;
const NUM_ID = 5;

const MASK64 = 0xffffffffffffffffn;
const M1 = 0x9e3779b97f4a7c15n;
const M2 = 0xbf58476d1ce4e5b9n;
const M3 = 0x94d049bb133111ebn;
const M4 = 0x517cc1b727220a95n;

export interface CandidateScore {
  char: string;
  prob: number;
}

export interface AmbiguousDecision {
  src: string;
  dst: string;
  candidates: CandidateScore[];
}

export interface ConvertResult {
  text: string;
  chars: string[];
  decisions: Map<number, AmbiguousDecision>;
}

function mixHash(x: bigint, mask: bigint): number {
  x = (x ^ (x >> 30n)) & MASK64;
  x = (x * M2) & MASK64;
  x = (x ^ (x >> 27n)) & MASK64;
  return Number(x & mask);
}

function computeNgramHashes(ambIdx: number, win: Uint16Array, mask: bigint): number[] {
  const a = BigInt(ambIdx);
  const l3 = BigInt(win[1]);
  const l2 = BigInt(win[2]);
  const l1 = BigInt(win[3]);
  const r1 = BigInt(win[4]);
  const r2 = BigInt(win[5]);
  const r3 = BigInt(win[6]);
  const am1 = (a * M1) & MASK64;
  return [
    mixHash(am1 ^ ((l1 * M2) & MASK64) ^ 1n, mask),
    mixHash(am1 ^ ((r1 * M3) & MASK64) ^ 2n, mask),
    mixHash(am1 ^ ((l1 * M2) & MASK64) ^ ((r1 * M3) & MASK64) ^ 3n, mask),
    mixHash(am1 ^ ((l2 * M4) & MASK64) ^ ((l1 * M2) & MASK64) ^ 4n, mask),
    mixHash(am1 ^ ((r1 * M3) & MASK64) ^ ((r2 * M4) & MASK64) ^ 5n, mask),
    mixHash(am1 ^ ((l3 * M3) & MASK64) ^ ((l2 * M4) & MASK64) ^ ((l1 * M2) & MASK64) ^ 6n, mask),
    mixHash(am1 ^ ((r1 * M2) & MASK64) ^ ((r2 * M4) & MASK64) ^ ((r3 * M3) & MASK64) ^ 7n, mask),
  ];
}

function isAsciiAlpha(cp: number): boolean {
  return (cp >= 65 && cp <= 90) || (cp >= 97 && cp <= 122);
}

function isAsciiDigit(cp: number): boolean {
  return cp >= 48 && cp <= 57;
}

export class AoccConverter {
  readonly vocabSize: number;
  readonly embedDim: number;
  readonly window: number;
  readonly h1: number;
  readonly h2: number;
  readonly numAmb: number;
  readonly totalSlots: number;
  readonly numExtraConv: number;
  readonly numExtraEmb: number;
  readonly inDim: number;

  private readonly cjkConvLut: Uint32Array;
  private readonly extraConv: Uint32Array;
  private readonly cjkEmbLut: Uint16Array;
  private readonly extraEmb: Uint32Array;
  private readonly ambMeta: Uint16Array;
  private readonly ambDefEmb: Uint16Array;
  private readonly candChars: Uint32Array;

  private readonly embedQ: Int8Array;
  private readonly embedS: Float32Array;
  private readonly fc1Q: Int8Array;
  private readonly fc1S: Float32Array;
  private readonly fc1B: Float32Array;
  private readonly fc2Q: Int8Array;
  private readonly fc2S: Float32Array;
  private readonly fc2B: Float32Array;
  private readonly outQ: Int8Array;
  private readonly outS: Float32Array;
  private readonly outB: Float32Array;

  private readonly ngramBuckets: number;
  private readonly ngramArity: number;
  private readonly ngramQ: Int8Array | null;
  private readonly ngramScale: number;

  private readonly _x: Float32Array;
  private readonly _h1: Float32Array;
  private readonly _h2: Float32Array;

  /** Create a converter from an ArrayBuffer or Uint8Array (e.g. Node Buffer or fetch().arrayBuffer()). */
  static fromBytes(data: ArrayBuffer | Uint8Array): AoccConverter {
    if (data instanceof ArrayBuffer) {
      return new AoccConverter(data);
    }
    const ab = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
    return new AoccConverter(ab);
  }

  constructor(arrayBuffer: ArrayBuffer) {
    const dv = new DataView(arrayBuffer);
    const magic = String.fromCharCode(
      dv.getUint8(0), dv.getUint8(1), dv.getUint8(2),
      dv.getUint8(3), dv.getUint8(4), dv.getUint8(5)
    );
    if (magic !== "AOCC03" && magic !== "AOCC02") {
      throw new Error(`Unsupported AOCC magic: ${magic}`);
    }
    const hasNgram = magic === "AOCC03";
    const h = (idx: number): number => dv.getUint32(8 + idx * 4, true);

    this.vocabSize = h(0);
    this.embedDim = h(1);
    this.window = h(2);
    this.h1 = h(3);
    this.h2 = h(4);
    this.numAmb = h(5);
    this.totalSlots = h(6);
    this.numExtraConv = h(7);
    this.numExtraEmb = h(8);
    this.inDim = 2 * this.window * this.embedDim;

    this.cjkConvLut = new Uint32Array(arrayBuffer, h(9), CJK_LEN);
    this.extraConv = new Uint32Array(arrayBuffer, h(10), this.numExtraConv * 2);
    this.cjkEmbLut = new Uint16Array(arrayBuffer, h(11), CJK_LEN);
    this.extraEmb = new Uint32Array(arrayBuffer, h(12), this.numExtraEmb * 2);
    this.ambMeta = new Uint16Array(arrayBuffer, h(13), this.numAmb * 2);
    this.ambDefEmb = new Uint16Array(arrayBuffer, h(14), this.numAmb);
    this.candChars = new Uint32Array(arrayBuffer, h(15), this.totalSlots);

    this.embedQ = new Int8Array(arrayBuffer, h(16), this.vocabSize * this.embedDim);
    this.embedS = new Float32Array(arrayBuffer, h(17), this.vocabSize);
    this.fc1Q = new Int8Array(arrayBuffer, h(18), this.h1 * this.inDim);
    this.fc1S = new Float32Array(arrayBuffer, h(19), this.h1);
    this.fc1B = new Float32Array(arrayBuffer, h(20), this.h1);
    this.fc2Q = new Int8Array(arrayBuffer, h(21), this.h2 * this.h1);
    this.fc2S = new Float32Array(arrayBuffer, h(22), this.h2);
    this.fc2B = new Float32Array(arrayBuffer, h(23), this.h2);
    this.outQ = new Int8Array(arrayBuffer, h(24), this.totalSlots * this.h2);
    this.outS = new Float32Array(arrayBuffer, h(25), this.totalSlots);
    this.outB = new Float32Array(arrayBuffer, h(26), this.totalSlots);

    if (hasNgram) {
      this.ngramBuckets = h(28);
      this.ngramArity = h(29);
      this.ngramQ = new Int8Array(arrayBuffer, h(30), this.ngramBuckets * this.ngramArity);
      this.ngramScale = dv.getFloat32(8 + 31 * 4, true);
    } else {
      this.ngramBuckets = 0;
      this.ngramArity = 0;
      this.ngramQ = null;
      this.ngramScale = 0;
    }

    this._x = new Float32Array(this.inDim);
    this._h1 = new Float32Array(this.h1);
    this._h2 = new Float32Array(this.h2);
  }

  private lookupConv(cp: number): number {
    if (cp >= CJK_START && cp <= CJK_END) {
      return this.cjkConvLut[cp - CJK_START];
    }
    let lo = 0;
    let hi = this.numExtraConv - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const k = this.extraConv[mid * 2];
      if (k === cp) return this.extraConv[mid * 2 + 1];
      if (k < cp) lo = mid + 1;
      else hi = mid - 1;
    }
    return 0;
  }

  private lookupEmb(cp: number): number {
    if (cp >= CJK_START && cp <= CJK_END) {
      return this.cjkEmbLut[cp - CJK_START];
    }
    let lo = 0;
    let hi = this.numExtraEmb - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const k = this.extraEmb[mid * 2];
      if (k === cp) return this.extraEmb[mid * 2 + 1];
      if (k < cp) lo = mid + 1;
      else hi = mid - 1;
    }
    return UNK_ID;
  }

  private disambiguate(
    tokIds: number[],
    tokPos: number,
    ambIdx: number
  ): { char: string; candidates: CandidateScore[] } {
    const d = this.embedDim;
    const w = this.window;
    const inDim = this.inDim;
    const L = tokIds.length;
    const x = this._x;
    const h1 = this._h1;
    const h2 = this._h2;
    const winIds = new Uint16Array(8);

    let slot = 0;
    for (let off = -w; off <= w; off++) {
      if (off === 0) continue;
      const pos = tokPos + off;
      let tid: number;
      if (pos < 0) tid = pos === -1 ? BOS_ID : PAD_ID;
      else if (pos >= L) tid = pos === L ? EOS_ID : PAD_ID;
      else tid = tokIds[pos];
      winIds[slot] = tid;
      const base = slot * d;
      if (tid === PAD_ID || tid >= this.vocabSize) {
        x.fill(0, base, base + d);
      } else {
        const sc = this.embedS[tid];
        const eBase = tid * d;
        for (let j = 0; j < d; j++) {
          x[base + j] = this.embedQ[eBase + j] * sc;
        }
      }
      slot++;
    }

    for (let r = 0; r < this.h1; r++) {
      let sum = 0.0;
      const rowBase = r * inDim;
      for (let j = 0; j < inDim; j++) {
        sum += x[j] * this.fc1Q[rowBase + j];
      }
      const acc = sum * this.fc1S[r] + this.fc1B[r];
      h1[r] = acc > 0 ? acc : 0;
    }

    for (let r = 0; r < this.h2; r++) {
      let sum = 0.0;
      const rowBase = r * this.h1;
      for (let j = 0; j < this.h1; j++) {
        sum += h1[j] * this.fc2Q[rowBase + j];
      }
      const acc = sum * this.fc2S[r] + this.fc2B[r];
      h2[r] = acc > 0 ? acc : 0;
    }

    const candOff = this.ambMeta[ambIdx * 2];
    const candCnt = this.ambMeta[ambIdx * 2 + 1];
    const scores = new Float32Array(candCnt);

    let ngBonus: Float32Array | null = null;
    if (this.ngramBuckets > 0 && this.ngramQ) {
      ngBonus = new Float32Array(candCnt);
      const hashes = computeNgramHashes(ambIdx, winIds, BigInt(this.ngramBuckets - 1));
      const na = this.ngramArity;
      for (let hi = 0; hi < 7; hi++) {
        const base = hashes[hi] * na;
        for (let k = 0; k < candCnt; k++) {
          ngBonus[k] += this.ngramQ[base + k];
        }
      }
      for (let k = 0; k < candCnt; k++) {
        ngBonus[k] *= this.ngramScale;
      }
    }

    let bestK = 0;
    let bestScore = -Infinity;
    for (let k = 0; k < candCnt; k++) {
      const sIdx = candOff + k;
      let sum = 0.0;
      const rowBase = sIdx * this.h2;
      for (let j = 0; j < this.h2; j++) {
        sum += h2[j] * this.outQ[rowBase + j];
      }
      const sc = sum * this.outS[sIdx] + this.outB[sIdx] + (ngBonus ? ngBonus[k] : 0);
      scores[k] = sc;
      if (sc > bestScore) {
        bestScore = sc;
        bestK = k;
      }
    }

    let expSum = 0;
    const probs = new Float32Array(candCnt);
    for (let k = 0; k < candCnt; k++) {
      const e = Math.exp(scores[k] - bestScore);
      probs[k] = e;
      expSum += e;
    }
    const candidates: CandidateScore[] = [];
    for (let k = 0; k < candCnt; k++) {
      candidates.push({
        char: String.fromCodePoint(this.candChars[candOff + k]),
        prob: probs[k] / expSum,
      });
    }
    candidates.sort((a, b) => b.prob - a.prob);

    return {
      char: String.fromCodePoint(this.candChars[candOff + bestK]),
      candidates,
    };
  }

  /** Convert string and return detailed per-ambiguous-character candidate probabilities. */
  convertDetailed(input: string): ConvertResult {
    const cps = Array.from(input, (ch) => ch.codePointAt(0)!);
    const tokIds: number[] = [];
    const outChars: string[] = [];
    const ambPositions: Array<{ outIdx: number; tokIdx: number; ambIdx: number; src: string }> = [];

    let i = 0;
    const n = cps.length;
    while (i < n) {
      const cp = cps[i];
      if (isAsciiAlpha(cp)) {
        tokIds.push(ENG_ID);
        while (i < n && isAsciiAlpha(cps[i])) {
          outChars.push(String.fromCodePoint(cps[i]));
          i++;
        }
      } else if (isAsciiDigit(cp)) {
        tokIds.push(NUM_ID);
        while (i < n && isAsciiDigit(cps[i])) {
          outChars.push(String.fromCodePoint(cps[i]));
          i++;
        }
      } else {
        const v = this.lookupConv(cp);
        const tokIdx = tokIds.length;
        const outIdx = outChars.length;
        if ((v & 0x80000000) !== 0) {
          const ambIdx = v & 0x7fffffff;
          tokIds.push(this.ambDefEmb[ambIdx]);
          outChars.push(String.fromCodePoint(cp));
          ambPositions.push({ outIdx, tokIdx, ambIdx, src: String.fromCodePoint(cp) });
        } else if (v !== 0) {
          const tid = this.lookupEmb(v);
          tokIds.push(tid !== UNK_ID ? tid : this.lookupEmb(cp));
          outChars.push(String.fromCodePoint(v));
        } else {
          tokIds.push(this.lookupEmb(cp));
          outChars.push(String.fromCodePoint(cp));
        }
        i++;
      }
    }

    const decisions = new Map<number, AmbiguousDecision>();
    for (const pos of ambPositions) {
      const res = this.disambiguate(tokIds, pos.tokIdx, pos.ambIdx);
      outChars[pos.outIdx] = res.char;
      decisions.set(pos.outIdx, {
        src: pos.src,
        dst: res.char,
        candidates: res.candidates,
      });
    }

    return {
      text: outChars.join(""),
      chars: outChars,
      decisions,
    };
  }

  /** Convert Simplified / mixed Chinese string to Hong Kong Traditional Chinese. */
  convert(input: string): string {
    return this.convertDetailed(input).text;
  }
}
