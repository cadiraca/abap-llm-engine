# Off-stack development and streaming plan

For current priorities, task status and acceptance criteria, use the [project backlog](../BACKLOG.md). This document supplies the development workflow and original milestone design.

## Goal

Current progress: [real SmolLM2 verification](SMOLLM2-VERIFICATION.md) records a complete streamed pass through all 30 layers and the vocabulary head; [ABAP tokenizer parity](TOKENIZER-VERIFICATION.md) and integration also pass. The working fast suite has sixteen ABAP Unit methods and four adapter tests. The milestones below retain the original sequence; real BF16 artifact loading and the streamed engine have advanced ahead of the originally proposed INT8 stage.

Develop and test this engine's ABAP locally, then implement inference whose live weight working set is bounded by a layer and configurable embedding/output chunks. ABAP owns the numerical operations and execution order. Node supplies the development runtime; SAP integration follows through a storage adapter.

The source assessments explain the rationale: [off-stack assessment](OFF-STACK-ASSESSMENT.md), [transpiler research](TRANSPILER-RESEARCH.md), and [AirLLM assessment](AIRLLM-ABAP-ASSESSMENT.md). Their statements about no execution describe those initial reviews. This document records the subsequently implemented and exercised local path.

## 1. Local numerical baseline — implemented

Prerequisites: Node.js 22+, npm, and Git. The initial installation/setup needs internet. No SAP credentials, database, model download, GPU or Python dependency is required for the ABAP test suite.

```sh
npm ci
npm test
npm run demo
```

`npm test` checks syntax/dependencies, transpiles the selected ABAP objects, then runs sixteen ABAP Unit methods and four adapter tests. Assertion failures exit nonzero. `npm run demo` rebuilds and prints the two hidden states and cache-entry count from the same tiny block fixture. To execute an already built fixture directly:

```sh
node --enable-source-maps tools/offstack/demo.mjs
```

The build includes the tensor/weight-reader interfaces, tensor/math/attention/FFN/transformer-block classes, engine, sampler, BPE tokenizer, their selected tests, and local adapters/fixtures under `tools/offstack/abap`. `abap_transpile.json` selects these explicitly. The pinned BPE profile has separate [parity verification](TOKENIZER-VERIFICATION.md). The legacy loader, tables and SAP reports remain outside this local build.

The fixture uses hidden size 4, intermediate size 6, two query heads, one KV head, head dimension 2, and nonzero deterministic weights. It runs one transformer block at positions 0 and 1 with a retained cache. This is numerical baseline coverage, not full model loading, text generation or SmolLM2 parity. It exercises the existing adjacent-pair rotary convention; real model rotary layout remains a later parity check.

Tests cover rectangular matrix multiplication, accumulation across the tile boundary, reshape/slice and source preservation, fractional multiplication/scaling, SiLU, stable softmax with large logits, default-epsilon RMSNorm, and both tiny-block states against independently computed constants. Numeric fixture comparisons use absolute error below `1E-12` for this small double-precision computation. Larger/quantized models need their own tolerances.

To reproduce the independent reference with Python's standard library:

```sh
python3 tools/offstack/reference.py
```

The compiler and runtime are pinned to `2.14.8` in `package.json` and the npm lockfile. `tools/offstack/setup.mjs` obtains open-abap-core at `239b817e6fd05e62854fed25663f002c60dda07c`, verifies the revision/clean checkout on reuse, and stores it in ignored `.deps/`. Generated JavaScript/source maps go to ignored `output/`. After initial setup, normal builds reuse local dependencies without fetching them. GitHub Actions runs the same install, build/tests and fixture execution; remote CI execution has not been observed yet.

### Fixes exposed by the baseline

- Attention now uses `DIV` to map query heads to KV groups. Ordinary `/` rounds on assignment to integer, which selected an out-of-range head for the second query head in the 2:1 fixture.
- Explicit `CONV f` conversions keep default epsilon and field-symbol operands numeric at affected RMSNorm, softmax, SiLU, tensor multiplication and scaling operations. In the pinned generated runtime, the default float literal remained character-valued, and some arithmetic paths parsed a float field symbol through formatted text. These conversions retain the intended ABAP calculation while avoiding those runtime paths. The tiny-block and component tests cover the exercised behavior; this does not establish completeness of the transpiler's floating-point support.
- Test tolerances use `abs(actual - expected)` with `assert_true`, avoiding the selected open-abap-core revision's one-sided `assert_equals` tolerance comparison.

## 2. Streamed inference — real-model forward path implemented

`ZIF_LLM_WEIGHT_READER` and the transient-block path in `ZCL_LLM_ENGINE` now implement this boundary. A two-layer unit test checks bounded embedding/output requests and surviving caches; real checkpoint execution and ABAP tokenizer integration are recorded in [SmolLM2 verification](SMOLLM2-VERIFICATION.md). The remaining acceptance work is a short autonomous token-generation loop. The original design criteria follow.

Add the weight-reader seam when implementing its first consumer. Supply configuration, named layer tensors, token embedding rows and bounded output-head chunks from a deterministic local fixture. Replace the engine's eager zero allocations along this path with one transient block at a time. Keep hidden states and layer KV caches separate from temporary weights and release every block's references before acquiring the next one.

Use at least two layers so the tests exercise a real handoff and reuse of each layer's cache across generated tokens. Add explicit weight/config validation, handle tensor orientation, and preserve the current sampler's global semantics when chunking logits. Begin with greedy decoding and a short fixed context.

Acceptance:

- An off-stack command runs a complete tiny forward pass and several deterministic token steps.
- Streamed states/logits match an independently calculated fixture; compare to eager execution too where useful.
- Loading/release events show at most one active block, embedding/head reads stay within configured chunk size, and caches survive weight release.
- Increasing layer count does not increase retained weight residency. Record actual local heap measurements alongside logical allocation counters; neither proves a future SAP memory budget.
- Numerical, lifecycle and malformed-fixture failures fail the test command.

## 3. Read quantized artifacts incrementally

Make the local weight reader consume a versioned, indexed INT8 artifact with per-row scale data and bounded reads. Extend the existing Python converter at the serialization boundary rather than inventing a second model-conversion pipeline. Include model configuration, tensor names, dimensions, orientation and tied-weight metadata. Reject incomplete/unsupported artifacts.

First use the tiny model serialized through this path; then a small real-model subset. Fetch one embedding row and output chunks without reading/decoding the whole matrix. Do not silently retain a complete decoded model in the reader.

Acceptance: artifact-backed results agree with the same quantized reference, memory remains bounded as artifact size grows, and read/dequantization/compute times are reported separately. Direct INT8 matrix-vector arithmetic is an optimization after this path is correct and measured.

## 4. Exercise table-backed storage locally

Implement a SQLite-backed ABAP adapter behind the established reader. Use the transpiler database setup hook, fixture schemas and seeded binary data. Existing tensor-per-row Z-table storage can supply selective layer reads. Add chunked storage for large embedding/head tensors so fetching one chunk does not retrieve the complete blob.

Acceptance: the same functional/lifecycle tests pass against local tables; reader queries select only requested tensors/chunks and return the same bytes/scales as the file adapter. Define client/model-version isolation explicitly. The adapter contract then guides an SAP Z-table implementation.

## 5. Establish real-model parity and capacity

Integrate the tokenizer, full model configuration, special/EOS tokens, exact rotary layout, weight tying and output projection. Compare intermediate tensors and logits with Python using the identical checkpoint and quantization path. Scale from a single token to a short generation and record peak memory, I/O and execution time.

Layer-major prompt prefill can amortize weight reads after single-sequence decoding is correct. Prefetch, larger caches, native/HANA numerical acceleration and multi-session batching require measured benefit and their own acceptance criteria.

Acceptance: reproducible real-model outputs within documented tolerances and measured resource limits. SAP execution later validates SAP-specific memory/throughput; a successful Node run alone cannot establish either.
