// T04 — Profile and improve the measured bottleneck (Node-measured, NOT SAP).
// Separates the four cost areas of a short ABAP generation — loading,
// representation conversion, numerical operations and output projection — so the
// largest measured cost can be identified and optimized while reference results
// are preserved. All numbers below are Node measurements and must be kept
// distinct from any future SAP measurement.
import "../../output/init.mjs";
import {readFileSync, writeFileSync, createReadStream} from "node:fs";
import {createHash} from "node:crypto";
import {resolve} from "node:path";
import {WeightReader, readerProfile, resetReaderProfile} from "./weight-reader.mjs";
import {loadTokenizer} from "./tokenizer.mjs";
import assert from "node:assert/strict";

const directory = resolve(process.argv[2] || ".models/smollm2-135m");
const referenceFile = process.argv[3] || "reference-generate.json";
// A short generation keeps the full 30-layer streamed forward tractable. Each
// step still streams every layer, so 2 steps is the minimum that exercises both
// the prefill read path and the autoregressive read path.
const steps = Number(process.argv[4] || 2);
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
if (steps < 2 || steps > reference.steps.length) {
  throw new Error(`Requested ${steps} steps; reference provides ${reference.steps.length}`);
}

const tokenizerAsset = await loadTokenizer(resolve(directory, "tokenizer.json"), abap);
assert.equal(tokenizerAsset.sha256, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c");
const encoded = await tokenizerAsset.tokenizer.encode({iv_text: new abap.types.String().set(reference.prompt)});
const inputTokenIds = encoded.array().map(value => value.get());
assert.deepEqual(inputTokenIds, reference.prompt_token_ids, "ABAP prompt tokenization differs from reference");

// ---------------------------------------------------------------------------
// Four-area cost accounting.
//   loading                 — disk reads inside WeightReader.read (readerProfile.load_ms)
//   representation_conversion — BF16->boxed-Float append loop (readerProfile.convert_ms)
//   numerical_operations    — ZCL_LLM_TENSOR matmul (wall time around the matmul method)
//   output_projection       — reads of the chunked LM head (name reuses the tie weight,
//                             multi-row => head chunk; the matmul of each chunk is counted
//                             under numerical_operations, so this is the head read/convert
//                             time attributed by stage).
// loading and representation_conversion are split by the weight reader; numerical
// operations are measured by wrapping the transpiled matmul; the output-projection
// read cost is attributed by tensor name here.
resetReaderProfile();

let matmulMs = 0;
let matmulCalls = 0;
const matmulProto = abap.Classes.ZCL_LLM_TENSOR.prototype;
const originalMatmul = matmulProto.zif_llm_tensor$matmul;
matmulProto.zif_llm_tensor$matmul = async function (...args) {
  const t0 = performance.now();
  try {
    return await originalMatmul.apply(this, args);
  } finally {
    matmulMs += performance.now() - t0;
    matmulCalls += 1;
  }
};

// Output-projection cost attributed by tensor name. tie_embeddings=X means the LM
// head reuses "model.embed_tokens.weight"; multi-row reads are head chunks, a
// single row at the token position is the embedding lookup. The head read/convert
// cost is the loading+conversion time accumulated while head chunks are being read.
// onRead fires immediately BEFORE each read, so we snapshot the reader counters at
// the first head chunk and again once a non-head read follows; the difference is the
// head's share of the loading+conversion work. (The head matmul is counted under
// numerical_operations, which is the arithmetic cost the acceptance asks to separate.)
let headLoadBaseline = null;
let headConvertBaseline = null;
let headLoadMs = 0;
let headConvertMs = 0;
let headReads = 0;
let headElements = 0;
let sawHead = false;

function closeHeadWindow() {
  if (headLoadBaseline !== null) {
    headLoadMs += readerProfile.load_ms - headLoadBaseline;
    headConvertMs += readerProfile.convert_ms - headConvertBaseline;
    headLoadBaseline = null;
    headConvertBaseline = null;
  }
}

const started = performance.now();

globalThis.llmWeightReader = new WeightReader(checkpoint, abap, ({name, rows, elements}) => {
  const isTie = name === "model.embed_tokens.weight" || name === "lm_head.weight";
  const isHeadChunk = isTie && rows > 1;
  if (isHeadChunk) {
    if (headLoadBaseline === null) {
      // close the previous head window (the read that just finished) first
      headLoadBaseline = readerProfile.load_ms;
      headConvertBaseline = readerProfile.convert_ms;
    }
    sawHead = true;
    headReads += 1;
    headElements += elements;
  } else {
    closeHeadWindow();
  }
});

let passed = false;
let result;
let generatedTokenIds = [];
let stoppedOnEos = false;
let generatedText = "";
const stepResults = [];
let worstError = 0;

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

  result = (await engine.generate_greedy({
    iv_prompt: new abap.types.String().set(reference.prompt),
    iv_max_tokens: new abap.types.Integer().set(steps),
  })).get();

  const rows = result.steps.array();
  generatedTokenIds = result.generated_token_ids.array().map(value => value.get());
  stoppedOnEos = result.stopped_on_eos.get() === "X";
  generatedText = result.text.get();

  for (let i = 0; i < rows.length; i++) {
    const row = rows[i].get();
    const winner = row.next_token_id.get();
    const logits = row.logits.array().map(value => value.getRaw());
    const expected = reference.steps[i];
    if (logits.length !== config.vocab_size) throw new Error(`Step ${i} incomplete vocabulary logits`);
    const error = Math.max(...logits.map((value, index) => Math.abs(value - expected.logits[index])));
    worstError = Math.max(worstError, error);
    const entry = {step: i, position: row.position.get(), winner, expected: expected.next_token_id,
      token_matches: winner === expected.next_token_id,
      max_abs_logit_error: error, logits_match: Number.isFinite(error) && error <= 1e-8,
      elapsed_s: (performance.now() - started) / 1000};
    console.log(JSON.stringify(entry));
    stepResults.push(entry);
  }

  closeHeadWindow(); // attribute the final head window (last read has no follower)
  const elapsedMs = performance.now() - started;

  // The head's loading+conversion is a subset of the reader-wide totals. To keep
  // the four areas non-overlapping, loading/representation_conversion are reported
  // for the NON-head (layer + embed + norm) reads, and output_projection carries
  // the head's loading+conversion. numerical_operations (matmul) spans everything.
  const areas = {
    loading_ms: Math.round(readerProfile.load_ms - headLoadMs),
    representation_conversion_ms: Math.round(readerProfile.convert_ms - headConvertMs),
    numerical_operations_ms: Math.round(matmulMs),
    output_projection_ms: Math.round(headLoadMs + headConvertMs),
  };
  // The dominant area by measured wall time.
  const ranked = Object.entries(areas).sort((a, b) => b[1] - a[1]);
  const largest = ranked[0][0];

  const tokensMatchPrefix =
    JSON.stringify(generatedTokenIds) === JSON.stringify(reference.generated_token_ids.slice(0, generatedTokenIds.length));
  const stepsOk = stepResults.every(entry => entry.token_matches && entry.logits_match) &&
    (generatedTokenIds.length >= steps || stoppedOnEos);
  passed = tokensMatchPrefix && stepsOk;

  const summary = {
    passed,
    measurement_environment: "Node",
    note: "All times, reads and memory below are Node measurements and are NOT SAP measurements.",
    model: reference.model, revision: reference.revision, checkpoint_sha256: reference.checkpoint_sha256,
    node: process.version, platform: process.platform, architecture: process.arch,
    prompt: reference.prompt, prompt_token_ids: inputTokenIds,
    requested_steps: steps, generated_token_ids: generatedTokenIds,
    generated_text: generatedText, stopped_on_eos: stoppedOnEos,
    elapsed_s: elapsedMs / 1000,
    cost_areas_ms: areas,
    cost_area_ranking: ranked.map(([area, ms]) => ({area, ms, share: elapsedMs ? ms / elapsedMs : 0})),
    largest_measured_cost: largest,
    detail: {
      load_calls: readerProfile.load_calls,
      convert_elements: readerProfile.convert_elements,
      matmul_calls: matmulCalls,
      head_reads: headReads,
      head_elements: headElements,
      head_loading_ms: Math.round(headLoadMs),
      head_conversion_ms: Math.round(headConvertMs),
      saw_head: sawHead,
      weight_bytes_read: llmWeightReader.bytesRead,
      largest_tensor_elements: llmWeightReader.maxTensorElements,
    },
    throughput: {
      tokens: generatedTokenIds.length,
      tokens_per_min: elapsedMs ? (generatedTokenIds.length / (elapsedMs / 60000)) : 0,
      ms_per_token: generatedTokenIds.length ? elapsedMs / generatedTokenIds.length : 0,
    },
    max_abs_logit_error: worstError,
    tokenizer_sha256: tokenizerAsset.sha256,
    reference_arithmetic: reference.reference,
    steps: stepResults,
  };
  const outName = referenceFile.replace(/\.json$/, "") + "-profile.json";
  writeFileSync(resolve(directory, outName), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify({...summary, steps: undefined}, null, 2));
  if (!passed) throw new Error("Profiling run lost reference parity");
} finally {
  matmulProto.zif_llm_tensor$matmul = originalMatmul;
  llmWeightReader.close();
  delete globalThis.llmWeightReader;
}
