import "../../output/init.mjs";
import {readFileSync, writeFileSync, createReadStream} from "node:fs";
import {createHash} from "node:crypto";
import {resolve} from "node:path";
import {WeightReader} from "./weight-reader.mjs";
import {loadTokenizer} from "./tokenizer.mjs";
import assert from "node:assert/strict";

const directory = resolve(process.argv[2] || ".models/smollm2-135m");
const referenceFile = process.argv[3] || "reference-generate.json";
const reference = JSON.parse(readFileSync(resolve(directory, referenceFile), "utf8"));
const checkpoint = resolve(directory, "model.safetensors");
const hash = createHash("sha256");
for await (const bytes of createReadStream(checkpoint)) hash.update(bytes);
if (hash.digest("hex") !== reference.checkpoint_sha256) throw new Error("Checkpoint differs from reference");
const config = reference.config;
if (config.hidden_size !== 576 || config.num_hidden_layers !== 30 || !config.tie_word_embeddings || config.rope_interleaved) {
  throw new Error("This verification gate expects the pinned SmolLM2-135M configuration");
}
if (!reference.prompt_token_ids.length) throw new Error("Empty reference prompt");
if (!reference.steps.length) throw new Error("Reference has no generation steps");
const tokenizerAsset = await loadTokenizer(resolve(directory, "tokenizer.json"), abap);
assert.equal(tokenizerAsset.sha256, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c");
const encoded = await tokenizerAsset.tokenizer.encode({iv_text: new abap.types.String().set(reference.prompt)});
const inputTokenIds = encoded.array().map(value => value.get());
assert.deepEqual(inputTokenIds, reference.prompt_token_ids, "ABAP prompt tokenization differs from reference");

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
  }
});

try {
  const modelConfig = abap.Classes.ZCL_LLM_ENGINE.ty_model_config.clone();
  const fields = modelConfig.get();
  for (const [name, value] of Object.entries({
    vocab_size: config.vocab_size, hidden_size: config.hidden_size,
    intermediate_size: config.intermediate_size, num_layers: config.num_hidden_layers,
    num_heads: config.num_attention_heads, num_kv_heads: config.num_key_value_heads,
    head_dim: config.hidden_size / config.num_attention_heads, max_position: config.max_position_embeddings,
    rms_norm_eps: config.rms_norm_eps, rope_theta: config.rope_theta,
    rope_split: "X", tie_embeddings: "X", eos_token_id: config.eos_token_id,
  })) fields[name].set(value);
  const engine = await new abap.Classes.ZCL_LLM_ENGINE().constructor_({is_config: modelConfig});
  await engine.set_tokenizer({io_tokenizer: tokenizerAsset.tokenizer});
  await engine.set_weight_reader({io_reader: new abap.Classes.ZCL_LLM_FILE_WEIGHTS()});

  const requestedSteps = reference.steps.length;
  const result = (await engine.generate_greedy({
    iv_prompt: new abap.types.String().set(reference.prompt),
    iv_max_tokens: new abap.types.Integer().set(requestedSteps),
  })).get();

  const steps = result.steps.array();
  const generatedTokenIds = result.generated_token_ids.array().map(value => value.get());
  const stoppedOnEos = result.stopped_on_eos.get() === "X";
  const generatedText = result.text.get();

  const stepResults = [];
  let worstError = 0;
  for (let i = 0; i < steps.length; i++) {
    const row = steps[i].get();
    const winner = row.next_token_id.get();
    const logits = row.logits.array().map(value => value.getRaw());
    const expected = reference.steps[i];
    if (logits.length !== config.vocab_size) throw new Error(`Step ${i} incomplete vocabulary logits`);
    const error = Math.max(...logits.map((value, index) => Math.abs(value - expected.logits[index])));
    worstError = Math.max(worstError, error);
    const tokenMatches = winner === expected.next_token_id;
    const logitsMatch = Number.isFinite(error) && error <= 1e-8;
    const entry = {step: i, position: row.position.get(), winner, expected: expected.next_token_id,
      token_matches: tokenMatches, max_abs_logit_error: error, logits_match: logitsMatch,
      heap_MiB: memory(), elapsed_s: (performance.now() - started) / 1000};
    console.log(JSON.stringify(entry));
    stepResults.push(entry);
    if (!logitsMatch) throw new Error(`Step ${i} logits differ from reference: ${error}`);
    if (!tokenMatches) throw new Error(`Step ${i} token differs: got ${winner}, expected ${expected.next_token_id}`);
  }

  const enoughTokens = generatedTokenIds.length >= 5 || stoppedOnEos;
  const tokensMatch = JSON.stringify(generatedTokenIds) === JSON.stringify(reference.generated_token_ids);
  const passed = enoughTokens && tokensMatch && stepResults.every(entry => entry.token_matches && entry.logits_match);

  const summary = {passed, model: reference.model, revision: reference.revision,
    checkpoint_sha256: reference.checkpoint_sha256,
    node: process.version, platform: process.platform, architecture: process.arch,
    prompt: reference.prompt, prompt_token_ids: inputTokenIds,
    requested_steps: requestedSteps, generated_token_ids: generatedTokenIds,
    expected_generated_token_ids: reference.generated_token_ids,
    generated_text: generatedText, expected_generated_text: reference.generated_text,
    stopped_on_eos: stoppedOnEos, eos_token_id: config.eos_token_id,
    max_position_embeddings: config.max_position_embeddings,
    enough_tokens: enoughTokens, tokens_match: tokensMatch,
    max_abs_logit_error: worstError, elapsed_s: (performance.now() - started) / 1000,
    sampled_peak_heap_MiB: peakHeap / 2 ** 20, process_max_RSS_MiB: process.resourceUsage().maxRSS / 1024,
    weight_bytes_read: llmWeightReader.bytesRead, largest_tensor_elements: llmWeightReader.maxTensorElements,
    reference_arithmetic: reference.reference, tokenizer: "ABAP byte-level BPE",
    tokenizer_sha256: tokenizerAsset.sha256,
    steps: stepResults};
  writeFileSync(resolve(directory, referenceFile.replace(/\.json$/, "") + "-abap-result.json"), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify({...summary, steps: undefined}, null, 2));
  if (!passed) throw new Error("ABAP generation differs from reference");
} finally {
  llmWeightReader.close();
  delete globalThis.llmWeightReader;
}
