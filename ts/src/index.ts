/**
 * anotheropencc — Zero-dependency TypeScript bidirectional AOCC04 INT8 inference engine.
 * Supports both `s2hk` (Simplified -> HK Traditional) and `hk2s` (HK Traditional -> Simplified)
 * in a single 2.18 MB model sharing one character embedding table.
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

export type Direction = "s2hk" | "hk2s";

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

interface DirHead {
  prepass1to1: boolean;
  h1: number;
  h2: number;
  numAmb: number;
  totalSlots: number;
  numExtraConv: number;
  ngramBuckets: number;
  ngramArity: number;
  ngramScale: number;

  cjkConvLut: Uint32Array;
  extraConv: Uint32Array;
  ambMeta: Uint16Array;
  ambDefEmb: Uint16Array;
  candChars: Uint32Array;

  fc1Q: Int8Array;
  fc1S: Float32Array;
  fc1B: Float32Array;
  fc2Q: Int8Array;
  fc2S: Float32Array;
  fc2B: Float32Array;
  outQ: Int8Array;
  outS: Float32Array;
  outB: Float32Array;
  ngramQ: Int8Array;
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

function parseDirHead(ab: ArrayBuffer, dv: DataView, hdrOff: number, inDim: number): DirHead {
  const h = (idx: number): number => dv.getUint32(hdrOff + idx * 4, true);
  const prepass1to1 = (h(0) & 1) !== 0;
  const h1 = h(1);
  const h2 = h(2);
  const numAmb = h(3);
  const totalSlots = h(4);
  const numExtraConv = h(5);
  const ngramBuckets = h(6);
  const ngramArity = h(7);
  const ngramScale = dv.getFloat32(hdrOff + 23 * 4, true);

  return {
    prepass1to1,
    h1,
    h2,
    numAmb,
    totalSlots,
    numExtraConv,
    ngramBuckets,
    ngramArity,
    ngramScale,
    cjkConvLut: new Uint32Array(ab, h(8), CJK_LEN),
    extraConv: new Uint32Array(ab, h(9), numExtraConv * 2),
    ambMeta: new Uint16Array(ab, h(10), numAmb * 2),
    ambDefEmb: new Uint16Array(ab, h(11), numAmb),
    candChars: new Uint32Array(ab, h(12), totalSlots),
    fc1Q: new Int8Array(ab, h(13), h1 * inDim),
    fc1S: new Float32Array(ab, h(14), h1),
    fc1B: new Float32Array(ab, h(15), h1),
    fc2Q: new Int8Array(ab, h(16), h2 * h1),
    fc2S: new Float32Array(ab, h(17), h2),
    fc2B: new Float32Array(ab, h(18), h2),
    outQ: new Int8Array(ab, h(19), totalSlots * h2),
    outS: new Float32Array(ab, h(20), totalSlots),
    outB: new Float32Array(ab, h(21), totalSlots),
    ngramQ: new Int8Array(ab, h(22), ngramBuckets * ngramArity),
  };
}

export class AoccConverter {
  readonly vocabSize: number;
  readonly embedDim: number;
  readonly window: number;
  readonly inDim: number;

  private readonly numExtraEmb: number;
  private readonly cjkEmbLut: Uint16Array;
  private readonly extraEmb: Uint32Array;
  private readonly embedQ: Int8Array;
  private readonly embedS: Float32Array;

  private readonly s2hkHead: DirHead;
  private readonly hk2sHead: DirHead | null;

  private readonly _x: Float32Array;
  private readonly _h1: Float32Array;
  private readonly _h2: Float32Array;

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
    if (magic !== "AOCC04") {
      throw new Error(`Unsupported AOCC magic: ${magic} (expected AOCC04)`);
    }
    const h = (idx: number): number => dv.getUint32(8 + idx * 4, true);

    this.vocabSize = h(0);
    this.embedDim = h(1);
    this.window = h(2);
    const numDirs = h(3);
    this.numExtraEmb = h(4);
    this.inDim = 2 * this.window * this.embedDim;

    this.cjkEmbLut = new Uint16Array(arrayBuffer, h(5), CJK_LEN);
    this.extraEmb = new Uint32Array(arrayBuffer, h(6), this.numExtraEmb * 2);
    this.embedQ = new Int8Array(arrayBuffer, h(7), this.vocabSize * this.embedDim);
    this.embedS = new Float32Array(arrayBuffer, h(8), this.vocabSize);

    this.s2hkHead = parseDirHead(arrayBuffer, dv, 64, this.inDim);
    this.hk2sHead = numDirs >= 2 ? parseDirHead(arrayBuffer, dv, 160, this.inDim) : null;

    const maxH1 = Math.max(this.s2hkHead.h1, this.hk2sHead?.h1 ?? 0);
    const maxH2 = Math.max(this.s2hkHead.h2, this.hk2sHead?.h2 ?? 0);
    this._x = new Float32Array(this.inDim);
    this._h1 = new Float32Array(maxH1);
    this._h2 = new Float32Array(maxH2);
  }

  private lookupConv(dir: DirHead, cp: number): number {
    if (cp >= CJK_START && cp <= CJK_END) {
      return dir.cjkConvLut[cp - CJK_START];
    }
    let lo = 0;
    let hi = dir.numExtraConv - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const k = dir.extraConv[mid * 2];
      if (k === cp) return dir.extraConv[mid * 2 + 1];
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
    dir: DirHead,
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

    for (let r = 0; r < dir.h1; r++) {
      let sum = 0.0;
      const rowBase = r * inDim;
      for (let j = 0; j < inDim; j++) {
        sum += x[j] * dir.fc1Q[rowBase + j];
      }
      const acc = sum * dir.fc1S[r] + dir.fc1B[r];
      h1[r] = acc > 0 ? acc : 0;
    }

    for (let r = 0; r < dir.h2; r++) {
      let sum = 0.0;
      const rowBase = r * dir.h1;
      for (let j = 0; j < dir.h1; j++) {
        sum += h1[j] * dir.fc2Q[rowBase + j];
      }
      const acc = sum * dir.fc2S[r] + dir.fc2B[r];
      h2[r] = acc > 0 ? acc : 0;
    }

    const candOff = dir.ambMeta[ambIdx * 2];
    const candCnt = dir.ambMeta[ambIdx * 2 + 1];
    const scores = new Float32Array(candCnt);

    let ngBonus: Float32Array | null = null;
    if (dir.ngramBuckets > 0) {
      ngBonus = new Float32Array(candCnt);
      const hashes = computeNgramHashes(ambIdx, winIds, BigInt(dir.ngramBuckets - 1));
      const na = dir.ngramArity;
      for (let hi = 0; hi < 7; hi++) {
        const base = hashes[hi] * na;
        for (let k = 0; k < candCnt; k++) {
          ngBonus[k] += dir.ngramQ[base + k];
        }
      }
      for (let k = 0; k < candCnt; k++) {
        ngBonus[k] *= dir.ngramScale;
      }
    }

    let bestK = 0;
    let bestScore = -Infinity;
    for (let k = 0; k < candCnt; k++) {
      const sIdx = candOff + k;
      let sum = 0.0;
      const rowBase = sIdx * dir.h2;
      for (let j = 0; j < dir.h2; j++) {
        sum += h2[j] * dir.outQ[rowBase + j];
      }
      const sc = sum * dir.outS[sIdx] + dir.outB[sIdx] + (ngBonus ? ngBonus[k] : 0);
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
        char: String.fromCodePoint(dir.candChars[candOff + k]),
        prob: probs[k] / expSum,
      });
    }
    candidates.sort((a, b) => b.prob - a.prob);

    return {
      char: String.fromCodePoint(dir.candChars[candOff + bestK]),
      candidates,
    };
  }

  convertDetailed(input: string, direction: Direction = "s2hk"): ConvertResult {
    const dir = direction === "hk2s" ? this.hk2sHead : this.s2hkHead;
    if (!dir) {
      throw new Error("This model does not contain an hk2s head");
    }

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
        const v = this.lookupConv(dir, cp);
        const tokIdx = tokIds.length;
        const outIdx = outChars.length;
        if ((v & 0x80000000) !== 0) {
          const ambIdx = v & 0x7fffffff;
          tokIds.push(dir.ambDefEmb[ambIdx]);
          outChars.push(String.fromCodePoint(cp));
          ambPositions.push({ outIdx, tokIdx, ambIdx, src: String.fromCodePoint(cp) });
        } else if (v !== 0) {
          const embCp = dir.prepass1to1 ? v : cp;
          const tid = this.lookupEmb(embCp);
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
      const res = this.disambiguate(dir, tokIds, pos.tokIdx, pos.ambIdx);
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

  convert(input: string, direction: Direction = "s2hk"): string {
    return this.convertDetailed(input, direction).text;
  }

  s2hk(input: string): string {
    return this.convert(input, "s2hk");
  }

  hk2s(input: string): string {
    return this.convert(input, "hk2s");
  }
}
