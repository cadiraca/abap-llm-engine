# ABAP off-stack assessment

Assessment date: 2026-10-18. Source snapshots: engine `a547402`, transpiler `132faee9`.

## Recommendation

Use the sibling abaplint transpiler to create a local ABAP development loop: edit ABAP, check syntax and dependencies, transpile to JavaScript, execute ABAP Unit tests and programs under Node.js. Start with the mathematical core and a tiny deterministic model. Add local persistence and real model loading in later steps.

This is feasible based on the available implementation, but compatibility of this particular application has not been established by a compilation or execution run. This assessment inspected source only; it did not install packages, run tests, download models, or change application behavior.

The transpiler supplies a compiler and runtime for supported ABAP. It does not supply a complete SAP application server or prove that the resulting program behaves identically on SAP. Keep ABAP as the source of truth and treat generated JavaScript as build output. See the companion [transpiler research](TRANSPILER-RESEARCH.md) for compiler/runtime evidence and limitations.

## What this repository actually does

It implements the structure of a Llama-style inference engine in ABAP, targeting SmolLM2-135M:

| Component | Source and responsibility |
| --- | --- |
| Tensor contract and storage | [Interface](../src/zif_llm_tensor.intf.abap), [implementation](../src/zcl_llm_tensor.clas.abap): float internal tables, shapes, tiled matrix multiplication, element operations, reshape and slice |
| Mathematical operations | [Math](../src/zcl_llm_math.clas.abap): SiLU, softmax, RMSNorm and rotary embeddings |
| Transformer | [Attention](../src/zcl_llm_attention.clas.abap), [FFN](../src/zcl_llm_ffn.clas.abap), [block](../src/zcl_llm_transformer_block.clas.abap): grouped query attention, KV caches, gated feed-forward layers and residual paths |
| Generation | [Engine](../src/zcl_llm_engine.clas.abap), [sampler](../src/zcl_llm_sampler.clas.abap): embeddings, prefill, token loop, temperature/top-k/top-p sampling |
| Tokenization | [Tokenizer](../src/zcl_llm_bpe_tokenizer.clas.abap): character splitting, ranked pair merges, token lookup and decoding |
| Model ingestion | [Converter](../tools/convert_weights.py), upload reports and [loader](../src/zcl_llm_model_loader.clas.abap): an ALLM binary format, INT8 data with scales, Z-table storage and vocabulary loading |
| Validation | [ABAP report](../src/zllm_test.prog.abap), [Python reference tool](../tools/validate_reference.py), [stored reference data](../tools/reference_outputs.json) |

The numerical core is a useful candidate for off-stack execution because it mostly uses ABAP classes, internal tables and built-in mathematics. SAP dependencies concentrate in model storage, filesystem uploads, standard classes, selection screens and report output.

## Gaps already present before adding the transpiler

1. **Weights never reach the engine.** `load_weights` allocates zero tensors and marks the engine loaded (`src/zcl_llm_engine.clas.abap:168–231`). The source/path parameters appear in a message but do not select a real provider. The separate loader reads and dequantizes rows, builds a local tensor map, then stops at a TODO (`src/zcl_llm_model_loader.clas.abap:104–152`). Its file method immediately returns (`:155–159`).
2. **The demo uses a toy tokenizer.** It creates a small character vocabulary rather than loading the model vocabulary (`src/zllm_demo.prog.abap:58–97`). The BPE implementation begins from characters, uses linear vocabulary/merge searches, and has a placeholder reverse lookup builder (`src/zcl_llm_bpe_tokenizer.clas.abap:90–159`). Real tokenizer parity needs explicit byte encoding, pre-tokenization, special-token and Unicode checks against the model's tokenizer configuration.
3. **Tests are a printed report, not ABAP Unit.** The assertion helper counts and prints failures (`src/zllm_test.prog.abap:21–119`); failures do not automatically provide a failing process exit. The test named `test_forward_pass_shape` only checks three configuration values and never runs `forward_pass` (`:429–450`). There is no numerical end-to-end proof here.
4. **Weight orientation must be reconciled.** The Python converter preserves source tensor shapes and bytes (`tools/convert_weights.py:115–137`), while the engine multiplies row activations by matrices shaped `[input, output]` (`src/zcl_llm_engine.clas.abap:205–223`; `src/zcl_llm_attention.clas.abap:105–110`). Stored gate weights in `tools/reference_outputs.json` have shape `[1536,576]`, whereas the engine expects `[576,1536]`. Define and validate a transposition policy, including the output head and tied embeddings.
5. **Model configuration is not consistently propagated.** Engine defaults use `rope_theta = 10000` (`src/zcl_llm_engine.clas.abap:141–152`), while the stored reference config says `100000`. Attention calls RoPE without a theta argument (`src/zcl_llm_attention.clas.abap:113–117`). Derive configuration, rotary layout and EOS IDs from the model artifacts; the engine currently hard-codes EOS IDs 0 and 2 (`src/zcl_llm_engine.clas.abap:352–354`).
6. **The INT8 file size is not the runtime memory budget.** The loader expands weights into ABAP float tables (`src/zcl_llm_model_loader.clas.abap:130–141,257–279`). With approximately 134.5 million parameters recorded in the project journal, eight-byte numeric payloads alone are about 1.08 GB, before internal tables, runtime wrappers, copies, duplicate embedding/output matrices and KV caches. Node runtime overhead needs measurement. README memory and throughput figures should not be used as measured off-stack results.

These gaps are application work, even if all ABAP compiles successfully.

## Proposed implementation sequence

### 1. Establish compilation and a small executable

Add a Node project manifest and lockfile, an abaplint configuration, a transpiler configuration, ignored generated output, and scripts for linting, transpilation and execution. Use the CLI/runtime version pair verified against this checkout. Pin dependencies; if using local transpiler changes, pin a built checkout or revision rather than assuming a published version contains them.

Compile an explicitly selected subset first: tensor interface/class, math, tokenizer and a tiny executable. Add attention, FFN, block, sampler and engine as dependencies resolve. Include corresponding object XML. Initially exclude upload reports and DDIC-dependent loader objects. The three `*.tabl.abap` files contain `define table` source alongside TABL XML; use the metadata supported by the compiler and verify file selection rather than assuming those files are executable ABAP.

Add open-abap-core or narrow compatibility implementations only for standard objects actually needed. Audit `cl_abap_random_float`, `cl_abap_char_utilities`, dictionary types and exception/assertion classes. Resolve parser failures at the smallest layer. Use a generated downport stage only for demonstrated syntax incompatibilities; preserve the authored modern ABAP.

**Acceptance:** a clean install and build can run a small ABAP tensor/math program through Node without SAP credentials or an SAP connection.

### 2. Make ABAP tests executable by automation

Move component assertions into `FOR TESTING` classes with ABAP Unit assertions, preserving numerical tolerances. Enable generated unit-test runners and source maps. Add deterministic fixtures covering non-square matmul, normalization, softmax, tokenizer IDs, attention/cache behavior and a genuinely executed tiny forward pass. Keep fast unit tests independent of a database and downloaded model.

Use an injected seed or deterministic sampling seam for reproducibility. Prefer a small custom model configuration (for example vocabulary 16, hidden 8, intermediate 16, one layer, two query heads and one KV head), subject to existing head-dimension assumptions. Supply nonzero weights through a narrow explicit engine initialization API, so a test can detect broken wiring.

**Acceptance:** one local test command discovers tests and exits nonzero for a failed assertion; a tiny forward pass returns expected numerical logits, with cache behavior checked across tokens.

### 3. Add a local runner and artifact loading

Provide a Node entry point that initializes the generated runtime and invokes an ABAP application class. Map command-line arguments to that class instead of depending on an SAP selection-screen UI. Define input/output and error handling clearly.

Introduce a small model-data boundary that supplies configuration, named tensors and tokenizer data. The ABAP engine owns inference; local host code can read local artifacts and pass bytes/data through the boundary. An SAP adapter can retain Z-table loading. Complete tensor application and reject absent tensors, invalid shapes, unsupported dtypes and incomplete data.

Start with a checked-in tiny fixture. Add real ALLM/tokenizer artifacts after configuration, weight orientation and token IDs agree with reference data. Choose deliberately whether ALLM parsing is shared ABAP logic or a host adapter responsibility. Do not implement both paths without a concrete requirement.

**Acceptance:** a local command accepts a prompt and runs the tiny ABAP model end to end; a real artifact load demonstrably changes the engine's tensors and logits.

### 4. Add SQLite only when exercising SQL-backed behavior

For the existing Z-table loader, use the transpiler's SQLite adapter, generated schema and explicit database initialization. Seed model/client IDs consistently and preserve binary blobs. Account for the transpiler's documented lack of implicit SAP client filtering. A separate local database per client is a simple initial isolation rule.

This checkout already exposes `DatasetHost` and `MemoryDataset`, and runtime construction accepts an optional dataset host (`transpiler/packages/runtime/src/index.ts:25–45,94`; `packages/runtime/src/context.ts:22–23`). Dataset access therefore needs host initialization and coverage checks for the particular upload statements, rather than assuming file operations are absent. Use a filesystem host for real local artifacts or the memory host for fixtures. Neither HANA nor a remote SAP system is required for this local path.

**Acceptance:** seeded local model/vocabulary records round-trip correctly and are consumed by the ABAP loader; missing models and malformed artifacts fail clearly.

### 5. Establish model parity and measure capacity

Use Python reference outputs from the same model revision, tokenization and quantization path. Compare intermediate tensors, logits and deterministic greedy tokens, with explicit tolerances; a plausible completion is insufficient evidence. Check multiple positions, nonempty KV caches, Unicode and special tokens.

Measure heap use and execution time on tiny and progressively larger fixtures before allocating the complete model. Optimize the existing ABAP path only when measurement identifies a bottleneck. A native numerical backend is a later architecture choice if required; substituting one changes what an ABAP-only inference demonstration proves.

**Acceptance:** documented model parity and measured resource use. A working transpiler test loop can be delivered well before this milestone.

## Expected developer workflow

Proposed script names, not commands currently implemented here:

```text
edit src/*.abap
npm run lint:abap
npm run transpile
npm test
npm run demo -- --fixture tiny --prompt hello
```

CI should use the same pinned install/build/test flow, with the tiny fixture as its default. Keep large model artifacts out of Git and fast unit tests.

## Additional examples

The transpiler checkout contains enough source and examples to plan the integration. No additional examples are needed to begin. An application already using this exact transpiler fork would help clarify local conventions for dependency pinning, a Node-to-ABAP entry point, ABAP Unit runners, SQLite initialization and binary artifact access. It would accelerate implementation but does not block the first milestone.
