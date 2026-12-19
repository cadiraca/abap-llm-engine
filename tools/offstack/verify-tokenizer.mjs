import "../../output/init.mjs";
import assert from "node:assert/strict";
import {readFileSync, writeFileSync} from "node:fs";
import {loadTokenizer} from "./tokenizer.mjs";

const filename = process.argv[2] || ".models/smollm2-135m/tokenizer.json";
const reference = JSON.parse(readFileSync(new URL("./fixtures/tokenizer-cases.json", import.meta.url), "utf8"));
const started = performance.now();
const asset = await loadTokenizer(filename, abap);
assert.equal(asset.sha256, reference.tokenizer_sha256);
const table = ids => {
  const result = abap.Classes.ZCL_LLM_BPE_TOKENIZER.ty_token_ids.clone();
  ids.forEach(id => result.append(new abap.types.Integer().set(id)));
  return result;
};
const decode = async (ids, skip) => (await asset.tokenizer.decode({it_token_ids: ids,
  iv_skip_special_tokens: skip ? abap.builtin.abap_true : abap.builtin.abap_false})).get();
for (const [index, example] of reference.cases.entries()) {
  const ids = await asset.tokenizer.encode({iv_text: new abap.types.String().set(example.text)});
  assert.deepEqual(ids.array().map(x => x.get()), example.ids, `Encoding case ${index}: ${JSON.stringify(example.text)}`);
  assert.equal(await decode(ids, true), example.decoded, `Roundtrip case ${index}`);
  assert.equal(await decode(ids, false), example.decoded_with_specials, `Special-token roundtrip case ${index}`);
}
for (const [index, example] of reference.decode_cases.entries()) {
  const ids = table(example.ids);
  assert.equal(await decode(ids, true), example.decoded, `Decoding case ${index}: ${example.ids}`);
  assert.equal(await decode(ids, false), example.decoded_with_specials, `Special-token decoding case ${index}`);
}
const result = {passed: true, model: reference.model, revision: reference.revision,
  tokenizer_sha256: asset.sha256, reference: reference.reference, seed: reference.seed,
  encoding_cases: reference.cases.length, decoding_cases: reference.decode_cases.length,
  vocabulary_size: asset.vocab_size, merges: asset.merges, special_tokens: asset.specials,
  elapsed_s: (performance.now() - started) / 1000, node: process.version,
  tokenizer_execution: "ABAP", host_responsibility: "JSON asset loading only"};
writeFileSync(new URL("../../docs/evidence/tokenizer-parity.json", import.meta.url), JSON.stringify(result, null, 2) + "\n");
console.log(JSON.stringify(result, null, 2));
