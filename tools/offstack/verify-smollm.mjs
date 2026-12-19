import "../../output/init.mjs";
import {readFileSync, writeFileSync, createReadStream} from "node:fs";
import {createHash} from "node:crypto";
import {resolve} from "node:path";
import {WeightReader} from "./weight-reader.mjs";
import {loadTokenizer} from "./tokenizer.mjs";
import assert from "node:assert/strict";

const directory = resolve(process.argv[2] || ".models/smollm2-135m");
const referenceFile = process.argv[3] || "reference.json";
const reference = JSON.parse(readFileSync(resolve(directory, referenceFile), "utf8"));
const checkpoint = resolve(directory, "model.safetensors");
const hash = createHash("sha256");
for await (const bytes of createReadStream(checkpoint)) hash.update(bytes);
if (hash.digest("hex") !== reference.checkpoint_sha256) throw new Error("Checkpoint differs from reference");
const config = reference.config;
if (config.hidden_size !== 576 || config.num_hidden_layers !== 30 || !config.tie_word_embeddings || config.rope_interleaved) {
  throw new Error("This verification gate expects the pinned SmolLM2-135M configuration");
}
if (!reference.token_ids.length) throw new Error("Empty reference prompt");
const tokenizerAsset = await loadTokenizer(resolve(directory, "tokenizer.json"), abap);
assert.equal(tokenizerAsset.sha256, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c");
const encoded = await tokenizerAsset.tokenizer.encode({iv_text: new abap.types.String().set(reference.prompt)});
const inputTokenIds = encoded.array().map(value => value.get());
assert.deepEqual(inputTokenIds, reference.token_ids, "ABAP prompt tokenization differs from reference");
const started = performance.now();
let peakHeap = 0;
let loadedLayer = -1;
const memory = () => {
  peakHeap = Math.max(peakHeap, process.memoryUsage().heapUsed);
  return Math.round(process.memoryUsage().heapUsed / 2 ** 20);
};
globalThis.llmWeightReader = new WeightReader(checkpoint, abap, ({name, start}) => {
  memory();
  const layer = name.match(/^model\.layers\.(\d+)\./)?.[1];
  if (layer !== undefined && Number(layer) !== loadedLayer) {
    loadedLayer = Number(layer);
    globalThis.gc?.();
  }
  if (name === "model.embed_tokens.weight" && start % 4096 === 0) {
    globalThis.gc?.();
    console.log(JSON.stringify({head_row: start, heap_MiB: memory()}));
  }
});
const numeric = async tensor => (await tensor.get().zif_llm_tensor$get_data()).array().map(value => value.getRaw());
const traces = [];
let position = 0;
let layer = 0;
const forward = abap.Classes.ZCL_LLM_TRANSFORMER_BLOCK.prototype.forward;
abap.Classes.ZCL_LLM_TRANSFORMER_BLOCK.prototype.forward = async function(input) {
  const output = await forward.call(this, input);
  const actual = await numeric(output);
  const expected = reference.layer_states[position][layer];
  const error = Math.max(...actual.map((value, index) => Math.abs(value - expected[index])));
  const trace = {position, layer, max_abs_error: error, heap_MiB: memory(), elapsed_s: (performance.now() - started) / 1000};
  console.log(JSON.stringify(trace));
  traces.push(trace);
  if (!Number.isFinite(error) || error > 1e-8) throw new Error(`Layer ${layer} differs from reference: ${error}`);
  layer++;
  return output;
};

try {
  const modelConfig = abap.Classes.ZCL_LLM_ENGINE.ty_model_config.clone();
  const fields = modelConfig.get();
  for (const [name, value] of Object.entries({
    vocab_size: config.vocab_size, hidden_size: config.hidden_size,
    intermediate_size: config.intermediate_size, num_layers: config.num_hidden_layers,
    num_heads: config.num_attention_heads, num_kv_heads: config.num_key_value_heads,
    head_dim: config.hidden_size / config.num_attention_heads, max_position: config.max_position_embeddings,
    rms_norm_eps: config.rms_norm_eps, rope_theta: config.rope_theta,
    rope_split: "X", tie_embeddings: "X",
  })) fields[name].set(value);
  const engine = await new abap.Classes.ZCL_LLM_ENGINE().constructor_({is_config: modelConfig});
  await engine.set_tokenizer({io_tokenizer: tokenizerAsset.tokenizer});
  await engine.set_weight_reader({io_reader: new abap.Classes.ZCL_LLM_FILE_WEIGHTS()});
  const caches = abap.Classes.ZCL_LLM_ENGINE.ty_kv_caches.clone();
  let logits;
  for (position = 0; position < inputTokenIds.length; position++) {
    layer = 0;
    const ids = abap.Classes.ZCL_LLM_BPE_TOKENIZER.ty_token_ids.clone();
    ids.append(new abap.types.Integer().set(inputTokenIds[position]));
    logits = await engine.forward_pass({it_token_ids: ids, iv_position: new abap.types.Integer().set(position), ct_kv_caches: caches});
  }
  const actual = await numeric(logits);
  if (actual.length !== config.vocab_size) throw new Error("Incomplete vocabulary logits");
  const error = Math.max(...actual.map((value, index) => Math.abs(value - reference.logits[index])));
  const sampler = new abap.Classes.ZCL_LLM_SAMPLER();
  const winner = (await sampler.sample({io_logits: logits, iv_temperature: new abap.types.Float().set(0)})).get();
  const winnerIds = abap.Classes.ZCL_LLM_BPE_TOKENIZER.ty_token_ids.clone();
  winnerIds.append(new abap.types.Integer().set(winner));
  const decodedWinner = (await tokenizerAsset.tokenizer.decode({it_token_ids: winnerIds})).get();
  const passed = Number.isFinite(error) && error <= 1e-8 && winner === reference.next_token_id
    && decodedWinner === reference.next_token;
  const summary = {passed, model: reference.model, revision: reference.revision, checkpoint_sha256: reference.checkpoint_sha256,
    node: process.version, platform: process.platform, architecture: process.arch,
    prompt: reference.prompt, input_token_ids: inputTokenIds, next_token_id: winner,
    expected_next_token_id: reference.next_token_id, next_token: decodedWinner,
    max_abs_logit_error: error, elapsed_s: (performance.now() - started) / 1000,
    sampled_peak_heap_MiB: peakHeap / 2 ** 20, process_max_RSS_MiB: process.resourceUsage().maxRSS / 1024,
    weight_bytes_read: llmWeightReader.bytesRead, largest_tensor_elements: llmWeightReader.maxTensorElements,
    reference_arithmetic: reference.reference, tokenizer: "ABAP byte-level BPE",
    tokenizer_sha256: tokenizerAsset.sha256,
    traces};
  writeFileSync(resolve(directory, referenceFile.replace(/\.json$/, "") + "-abap-result.json"), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify({...summary, traces: undefined}, null, 2));
  if (!passed) throw new Error("ABAP logits/token differ from reference");
} finally {
  llmWeightReader.close();
  delete globalThis.llmWeightReader;
}
