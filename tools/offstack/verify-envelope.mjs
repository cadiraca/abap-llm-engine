// T03 — Reproducible memory and failure envelope (Node-measured, NOT SAP).
// Records per-stage time/reads/memory for a short ABAP generation, checks the
// one-layer weight lifetime and bounded embedding/head requests, and proves that
// missing tensors, invalid dimensions, malformed artifacts and invalid input fail
// clearly. All numbers below are Node measurements and must be kept distinct from
// any future SAP measurement.
import "../../output/init.mjs";
import {readFileSync, writeFileSync, createReadStream, mkdtempSync} from "node:fs";
import {createHash} from "node:crypto";
import {resolve, join} from "node:path";
import {tmpdir} from "node:os";
import {WeightReader} from "./weight-reader.mjs";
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
// Expected geometry for the bounded-request checks.
const HIDDEN = config.hidden_size;                         // 576
const VOCAB = config.vocab_size;                           // 49152
const INTERMEDIATE = config.intermediate_size;             // 1536
const HEAD_CHUNK = 256;                                    // mv_head_chunk default
const LAYER_MAX_ELEMENTS = INTERMEDIATE * HIDDEN;          // 884736 (mlp proj)
const HEAD_CHUNK_MAX_ELEMENTS = HEAD_CHUNK * HIDDEN;       // 147456
const EMBED_ROW_ELEMENTS = HIDDEN;                         // 576
const FULL_HEAD_ELEMENTS = VOCAB * HIDDEN;                 // 28311552 — must never be read whole

// ---------------------------------------------------------------------------
// Per-stage instrumentation. onRead fires immediately before each tensor read,
// so it marks stage boundaries. We bucket by read name into the four streamed
// stages and accumulate reads/bytes/elements/time per stage. Per-stage time is
// coarse (wall time attributed to the read that follows the previous boundary),
// so we also report total elapsed.
const BF16_BYTES = 2;
const stages = {
  embed_row: makeStage(),
  layer_load: makeStage(),
  final_norm: makeStage(),
  lm_head_chunk: makeStage(),
};
// Each entry is the tensor-read count of one completed per-layer visit. A
// streamed layer reads exactly 9 tensors: input_layernorm, post_attention_
// layernorm, self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj. Every completed
// visit must be 9. The in-flight visit is finalized on layer change.
const READS_PER_LAYER_VISIT = 9;
const layerVisits = [];
let currentVisitReads = 0;
const memorySamples = [];
let peakHeap = 0;
let loadedLayer = -1;
let lastReadAt = null;

function makeStage() {
  return {reads: 0, bytes: 0, max_elements: 0, wall_ms: 0, first_ms: null, last_ms: null};
}
function memory() {
  const heapUsed = process.memoryUsage().heapUsed;
  peakHeap = Math.max(peakHeap, heapUsed);
  return Math.round(heapUsed / 2 ** 20);
}
function classify(name, start) {
  const layer = name.match(/^model\.layers\.(\d+)\./)?.[1];
  if (layer !== undefined) return {stage: "layer_load", layer: Number(layer)};
  if (name === "model.norm.weight") return {stage: "final_norm"};
  // tie_embeddings=X: both the embed row and the LM head reuse this name.
  // A single row at the token position is the embedding row; multi-row chunks
  // are the projection head.
  if (name === "model.embed_tokens.weight" || name === "lm_head.weight") {
    return {stage: "embed_row_or_head"};
  }
  return {stage: "other"};
}

const boundedViolations = [];
const started = performance.now();

globalThis.llmWeightReader = new WeightReader(checkpoint, abap, ({name, start, rows, elements}) => {
  const now = performance.now();
  const heap = memory();
  const info = classify(name, start);

  // Resolve the ambiguous tie-weight name into embed_row vs lm_head_chunk.
  let stageKey = info.stage;
  if (stageKey === "embed_row_or_head") {
    stageKey = rows === 1 ? "embed_row" : "lm_head_chunk";
  }

  if (stages[stageKey]) {
    const s = stages[stageKey];
    s.reads += 1;
    s.bytes += elements * BF16_BYTES;
    s.max_elements = Math.max(s.max_elements, elements);
    if (s.first_ms === null) s.first_ms = now - started;
    s.last_ms = now - started;
    if (lastReadAt !== null) s.wall_ms += now - lastReadAt;
  }
  lastReadAt = now;

  // Bounded-request checks, recorded as violations rather than thrown mid-read
  // so the summary can report every breach.
  if (stageKey === "embed_row" && elements > EMBED_ROW_ELEMENTS) {
    boundedViolations.push(`embed row read ${elements} > ${EMBED_ROW_ELEMENTS}`);
  }
  if (stageKey === "lm_head_chunk" && elements > HEAD_CHUNK_MAX_ELEMENTS) {
    boundedViolations.push(`lm head chunk ${elements} > ${HEAD_CHUNK_MAX_ELEMENTS}`);
  }
  if (stageKey === "layer_load" && elements > LAYER_MAX_ELEMENTS) {
    boundedViolations.push(`layer tensor ${name} ${elements} > ${LAYER_MAX_ELEMENTS}`);
  }
  if (elements >= FULL_HEAD_ELEMENTS) {
    boundedViolations.push(`single read ${name} ${elements} reached full head size`);
  }

  // One-layer weight lifetime: a layer change closes the previous visit (record
  // its read count) and forces GC so a leaked previous-layer block would show up
  // in the heap samples. A non-layer read (final norm / head) also closes any
  // open visit.
  if (info.stage === "layer_load") {
    if (info.layer !== loadedLayer) {
      if (loadedLayer !== -1) layerVisits.push(currentVisitReads);
      loadedLayer = info.layer;
      currentVisitReads = 0;
      globalThis.gc?.();
    }
    currentVisitReads += 1;
  } else if (loadedLayer !== -1) {
    layerVisits.push(currentVisitReads);
    loadedLayer = -1;
    currentVisitReads = 0;
  }
  if (stageKey === "embed_row") globalThis.gc?.();

  memorySamples.push({t_ms: now - started, heap_MiB: heap, stage: stageKey, name, elements});
});

const failureProbes = [];
async function probe(name, fn, pattern) {
  let threw = false;
  let message = "";
  try {
    await fn();
  } catch (error) {
    threw = true;
    message = String(error?.message ?? error);
  }
  const matched = threw && pattern.test(message);
  failureProbes.push({probe: name, threw, matched, message, expected: String(pattern)});
}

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
      heap_MiB: memory(), elapsed_s: (performance.now() - started) / 1000};
    console.log(JSON.stringify(entry));
    stepResults.push(entry);
  }

  // -------------------------------------------------------------------------
  // Failure probes. Each must fail clearly with a recognizable message.
  await probe("missing_tensor",
    () => new WeightReader(checkpoint, abap).readTensor("model.layers.999.does_not_exist", 0, 1, false),
    /Unsupported or missing tensor/);
  await probe("invalid_dimensions",
    () => new WeightReader(checkpoint, abap).readTensor("model.embed_tokens.weight", 10_000_000, 1, false),
    /Invalid row request|Invalid shape or checkpoint bounds/);
  await probe("malformed_artifact", () => {
    const dir = mkdtempSync(join(tmpdir(), "llm-envelope-"));
    const bogus = join(dir, "bogus.safetensors");
    writeFileSync(bogus, Buffer.alloc(4)); // header length reads as 0 => invalid
    return new WeightReader(bogus, abap).readTensor("anything", 0, 1, false);
  }, /Invalid safetensors header length|Truncated checkpoint/);
  await probe("invalid_input", async () => {
    // generate_greedy before a weight reader is bound must trip the ASSERT.
    const fresh = await new abap.Classes.ZCL_LLM_ENGINE().constructor_({is_config: modelConfig});
    await fresh.set_tokenizer({io_tokenizer: tokenizerAsset.tokenizer});
    await fresh.generate_greedy({
      iv_prompt: new abap.types.String().set(reference.prompt),
      iv_max_tokens: new abap.types.Integer().set(1),
    });
  }, /ASSERT|assertion|mv_weights_loaded|failed/i);

  // -------------------------------------------------------------------------
  // Envelope assertions.
  const oneLayerLifetime = llmWeightReader.maxTensorElements === LAYER_MAX_ELEMENTS;
  // Every completed per-layer visit must read exactly the 9 streamed tensors
  // (input_layernorm, post_attention_layernorm, q/k/v/o_proj, gate/up/down_proj).
  const perLayerConsistent = layerVisits.length > 0 && layerVisits.every(count => count === READS_PER_LAYER_VISIT);
  const embedBounded = stages.embed_row.max_elements <= EMBED_ROW_ELEMENTS && stages.embed_row.max_elements > 0;
  const headBounded = stages.lm_head_chunk.max_elements <= HEAD_CHUNK_MAX_ELEMENTS && stages.lm_head_chunk.max_elements > 0;
  const neverFullHead = llmWeightReader.maxTensorElements < FULL_HEAD_ELEMENTS;
  const boundedOk = boundedViolations.length === 0 && embedBounded && headBounded && neverFullHead;
  const probesOk = failureProbes.every(p => p.matched);

  const tokensMatchPrefix =
    JSON.stringify(generatedTokenIds) === JSON.stringify(reference.generated_token_ids.slice(0, generatedTokenIds.length));
  const stepsOk = stepResults.every(entry => entry.token_matches && entry.logits_match) &&
    (generatedTokenIds.length >= steps || stoppedOnEos);

  passed = oneLayerLifetime && perLayerConsistent && boundedOk && probesOk && tokensMatchPrefix && stepsOk;

  const stageReport = Object.fromEntries(Object.entries(stages).map(([key, s]) => [key, {
    reads: s.reads, bytes: s.bytes, max_elements: s.max_elements,
    wall_ms: Math.round(s.wall_ms), span_ms: s.first_ms === null ? 0 : Math.round(s.last_ms - s.first_ms),
  }]));

  const summary = {
    passed,
    measurement_environment: "Node",
    note: "All times, reads and memory below are Node measurements and are NOT SAP measurements.",
    model: reference.model, revision: reference.revision, checkpoint_sha256: reference.checkpoint_sha256,
    node: process.version, platform: process.platform, architecture: process.arch,
    prompt: reference.prompt, prompt_token_ids: inputTokenIds,
    requested_steps: steps, generated_token_ids: generatedTokenIds,
    expected_generated_token_ids_prefix: reference.generated_token_ids.slice(0, generatedTokenIds.length),
    generated_text: generatedText, stopped_on_eos: stoppedOnEos, eos_token_id: config.eos_token_id,
    max_position_embeddings: config.max_position_embeddings,
    elapsed_s: (performance.now() - started) / 1000,
    sampled_peak_heap_MiB: peakHeap / 2 ** 20,
    process_max_RSS_MiB: process.resourceUsage().maxRSS / 1024,
    weight_bytes_read: llmWeightReader.bytesRead,
    largest_tensor_elements: llmWeightReader.maxTensorElements,
    envelope: {
      one_layer_lifetime: oneLayerLifetime,
      largest_tensor_elements: llmWeightReader.maxTensorElements,
      layer_mlp_max_elements: LAYER_MAX_ELEMENTS,
      per_layer_reads_consistent: perLayerConsistent,
      layer_visits: layerVisits.length, reads_per_layer_visit: READS_PER_LAYER_VISIT,
      embed_row_bounded: embedBounded, embed_row_max_elements: stages.embed_row.max_elements,
      lm_head_chunk_bounded: headBounded, lm_head_chunk_max_elements: stages.lm_head_chunk.max_elements,
      never_read_full_head: neverFullHead, full_head_elements: FULL_HEAD_ELEMENTS,
      bounded_violations: boundedViolations,
    },
    stage_report: stageReport,
    failure_probes: failureProbes,
    max_abs_logit_error: worstError,
    tokenizer: "ABAP byte-level BPE", tokenizer_sha256: tokenizerAsset.sha256,
    reference_arithmetic: reference.reference,
    steps: stepResults,
    memory_samples: memorySamples.length,
  };
  const outName = referenceFile.replace(/\.json$/, "") + "-envelope.json";
  writeFileSync(resolve(directory, outName), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify({...summary, steps: undefined, memory_samples: undefined}, null, 2));
  if (!passed) throw new Error("Memory/failure envelope did not hold");
} finally {
  llmWeightReader.close();
  delete globalThis.llmWeightReader;
}
