import "../../output/init.mjs";
import {test} from "node:test";
import assert from "node:assert/strict";
import {mkdtempSync, writeFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {loadTokenizer} from "./tokenizer.mjs";

function asset() {
  return {normalizer: null, post_processor: null, truncation: null, padding: null,
    model: {type: "BPE", dropout: null, unk_token: null, continuing_subword_prefix: null,
      end_of_word_suffix: null, fuse_unk: false, byte_fallback: false, ignore_merges: false,
      vocab: {a: 0, b: 1, ab: 2, "<s>": 3}, merges: ["a b"]},
    decoder: {type: "ByteLevel"}, pre_tokenizer: {type: "Sequence", pretokenizers: [
      {type: "Digits", individual_digits: true}, {type: "ByteLevel", add_prefix_space: false, use_regex: true}]},
    added_tokens: [{id: 3, content: "<s>", single_word: false, lstrip: false, rstrip: false, normalized: false, special: true}]};
}

test("asset loader supplies vocabulary, ranked merges and specials to ABAP", async () => {
  const directory = mkdtempSync(join(tmpdir(), "llm-tokenizer-"));
  try {
    const filename = join(directory, "tokenizer.json");
    writeFileSync(filename, JSON.stringify(asset()));
    const loaded = await loadTokenizer(filename, abap);
    const encoded = await loaded.tokenizer.encode({iv_text: new abap.types.String().set("<s>ab")});
    assert.deepEqual(encoded.array().map(id => id.get()), [3, 2]);
    assert.equal((await loaded.tokenizer.decode({it_token_ids: encoded})).get(), "ab");
    assert.equal(loaded.vocab_size, 4);
  } finally { rmSync(directory, {recursive: true}); }
});

test("asset loader rejects unsupported profiles and malformed model data", async () => {
  const directory = mkdtempSync(join(tmpdir(), "llm-tokenizer-"));
  const filename = join(directory, "tokenizer.json");
  const rejects = async (change, pattern) => {
    const input = asset();
    change(input);
    writeFileSync(filename, JSON.stringify(input));
    await assert.rejects(loadTokenizer(filename, abap), pattern);
  };
  try {
    await rejects(x => { x.pre_tokenizer.pretokenizers[1].add_prefix_space = true; }, /Unsupported tokenizer/);
    await rejects(x => { x.model.vocab.ab = 5; }, /contiguous/);
    await rejects(x => { x.model.merges[0] = "a missing"; }, /Invalid merge/);
    await rejects(x => { x.added_tokens[0].lstrip = true; }, /Unsupported added-token/);
  } finally { rmSync(directory, {recursive: true}); }
});
