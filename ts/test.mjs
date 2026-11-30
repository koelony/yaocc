import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { AoccConverter } from "./src/index.ts";

const modelBuf = fs.readFileSync(new URL("../models/anotheropencc.aocc", import.meta.url));
const conv = AoccConverter.fromBytes(modelBuf);

test("s2hk: Cantonese A-not-A, code-switching, and proper nouns", () => {
  assert.equal(conv.s2hk("去唔去游水"), "去唔去游水");
  assert.equal(conv.s2hk("冲唔冲凉"), "沖唔沖涼");
  assert.equal(conv.s2hk("干唔干净"), "乾唔乾淨");
  assert.equal(conv.s2hk("系唔系呀"), "係唔係呀");
  assert.equal(conv.s2hk("佢系咪已经 send 咗 email"), "佢係咪已經 send 咗 email");
  assert.equal(conv.s2hk("我做晒功课喇"), "我做晒功課喇");
  assert.equal(conv.s2hk("余文乐系香港演员"), "余文樂係香港演員");
  assert.equal(conv.s2hk("陶杰今日写咗篇专栏"), "陶傑今日寫咗篇專欄");
  assert.equal(conv.s2hk("周杰伦嚟香港开演唱会"), "周杰倫嚟香港開演唱會");
  assert.equal(conv.s2hk("李连杰拍过好多功夫片"), "李連杰拍過好多功夫片");
  assert.equal(conv.s2hk("太阳系有八大行星"), "太陽系有八大行星");
  assert.equal(conv.s2hk("我哋保持联系"), "我哋保持聯繫");
});

test("hk2s: Traditional -> Simplified disambiguation (shared embeddings)", () => {
  assert.equal(conv.hk2s("乾隆皇帝去過江南"), "乾隆皇帝去过江南");
  assert.equal(conv.hk2s("呢間房好乾淨"), "呢间房好干净");
  assert.equal(conv.hk2s("扭轉乾坤"), "扭转乾坤");
  assert.equal(conv.hk2s("佢係著名作家"), "佢系著名作家");
  assert.equal(conv.hk2s("佢已經睡著咗"), "佢已经睡着咗");
  assert.equal(conv.hk2s("反覆思考呢個問題"), "反复思考呢个问题");
  assert.equal(conv.hk2s("覆蓋全香港"), "覆盖全香港");
  assert.equal(conv.hk2s("一片狼藉"), "一片狼藉");
  assert.equal(conv.hk2s("憑藉努力成功"), "凭借努力成功");
  assert.equal(conv.hk2s("去瞭望台睇風景"), "去瞭望台睇风景");
  assert.equal(conv.hk2s("我好瞭解佢"), "我好了解佢");
  assert.equal(conv.hk2s("佢係咪已經 send 咗 email"), "佢系咪已经 send 咗 email");
});
