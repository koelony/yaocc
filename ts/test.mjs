import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { AoccConverter } from "./src/index.ts";

const modelBuf = fs.readFileSync(new URL("../models/s2hk.aocc", import.meta.url));
const conv = AoccConverter.fromBytes(modelBuf);

test("Cantonese A-not-A, code-switching, and proper nouns", () => {
  assert.equal(conv.convert("去唔去游水"), "去唔去游水");
  assert.equal(conv.convert("冲唔冲凉"), "沖唔沖涼");
  assert.equal(conv.convert("干唔干净"), "乾唔乾淨");
  assert.equal(conv.convert("系唔系呀"), "係唔係呀");
  assert.equal(conv.convert("佢系咪已经 send 咗 email"), "佢係咪已經 send 咗 email");
  assert.equal(conv.convert("我做晒功课喇"), "我做晒功課喇");
  assert.equal(conv.convert("余文乐系香港演员"), "余文樂係香港演員");
  assert.equal(conv.convert("陶杰今日写咗篇专栏"), "陶傑今日寫咗篇專欄");
  assert.equal(conv.convert("周杰伦嚟香港开演唱会"), "周杰倫嚟香港開演唱會");
  assert.equal(conv.convert("李连杰拍过好多功夫片"), "李連杰拍過好多功夫片");
  assert.equal(conv.convert("佢读计算机系"), "佢讀計算機系");
});
