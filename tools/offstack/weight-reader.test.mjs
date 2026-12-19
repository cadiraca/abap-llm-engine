import "../../output/init.mjs";
import {test} from "node:test";
import assert from "node:assert/strict";
import {mkdtempSync, writeFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {WeightReader} from "./weight-reader.mjs";

function fixture() {
  const directory = mkdtempSync(join(tmpdir(), "llm-weights-"));
  const path = join(directory, "weights.safetensors");
  const header = Buffer.from(JSON.stringify({weight: {
    dtype: "BF16", shape: [3, 2], data_offsets: [0, 12],
  }}));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  const data = Buffer.alloc(12);
  [1, -2, 0.5, 4, 8, 16].forEach((value, index) => {
    const scratch = Buffer.alloc(4);
    scratch.writeFloatLE(value);
    data.writeUInt16LE(scratch.readUInt32LE() >>> 16, index * 2);
  });
  writeFileSync(path, Buffer.concat([length, header, data]));
  return {directory, path};
}

test("BF16 reader selects bounded rows and transposes them", async () => {
  const {directory, path} = fixture();
  const reader = new WeightReader(path, abap);
  try {
    const tensor = await reader.readTensor("weight", 1, 2, true);
    assert.deepEqual((await tensor.get().zif_llm_tensor$get_shape()).array().map(x => x.get()), [2, 2]);
    assert.deepEqual((await tensor.get().zif_llm_tensor$get_data()).array().map(x => x.getRaw()), [0.5, 8, 4, 16]);
    assert.equal(reader.bytesRead, 8);
    assert.equal(reader.maxTensorElements, 4);
  } finally {
    reader.close();
    rmSync(directory, {recursive: true});
  }
});

test("BF16 reader rejects missing tensors, invalid ranges, and truncated data", async () => {
  const {directory, path} = fixture();
  const reader = new WeightReader(path, abap);
  try {
    await assert.rejects(reader.readTensor("missing", 0, 1, false), /missing tensor/);
    await assert.rejects(reader.readTensor("weight", -1, 1, false), /Invalid row/);
    await assert.rejects(reader.readTensor("weight", 2, 2, false), /bounds/);
    assert.equal(reader.bytesRead, 0);
    reader.size--;
    await assert.rejects(reader.readTensor("weight", 0, 1, false), /bounds/);
  } finally {
    reader.close();
    rmSync(directory, {recursive: true});
  }
});
