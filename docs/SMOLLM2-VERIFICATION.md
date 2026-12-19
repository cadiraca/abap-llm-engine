# Real SmolLM2 inference in ABAP

Current tokenizer status: [T01 parity verification](TOKENIZER-VERIFICATION.md) passes. The current runner encodes its prompt and decodes the selected token in ABAP. Earlier recorded runs below identify their historical host-tokenizer boundary.

The first complete off-stack ABAP pass through SmolLM2-135M succeeded on 2026-10-18. This uses the real pretrained BF16 checkpoint, all 30 transformer layers, final normalization and all 49,152 output logits. It is separate from the tiny fixture used by the fast tests.

## Reproduce

Requires Node.js 22+, Git and Python 3.11+ (tested with 3.13). Initial setup downloads the public checkpoint (~269 MB) and Python dependencies. Model files, references and run outputs stay in ignored `.models/`; no SAP connection is used.

```sh
npm ci
python3 -m venv .venv
.venv/bin/pip install -r tools/offstack/requirements.txt
.venv/bin/python tools/offstack/prepare_smollm.py --prompt Hello
npm run verify:smollm
```

`prepare_smollm.py` pins [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) to revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` and verifies checkpoint SHA256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`. The checkpoint's source values are BF16; no INT8 quantization is performed by this gate. An independent NumPy float64 implementation computes hidden states and logits from the same source values. It uses the model's tokenizer to prepare prompt IDs.

The Node verification runner executes generated ABAP, checks prompt tokenization, every layer state, all output logits and decoded next-token text against that reference, and exits nonzero on a mismatch. The tolerance is absolute error `1e-8` for this float64 comparison. It records timing, sampled heap usage, process maximum resident memory and reader statistics. Use source maps to locate ABAP failures. Large-model verification is an explicit command; ordinary CI runs the sixteen ABAP Unit methods and four adapter tests without fetching a model.

To exercise retained KV caches and nonzero rotary positions:

```sh
.venv/bin/python tools/offstack/prepare_smollm.py --prompt 'Hello,' --output-reference reference-two-tokens.json
npm run verify:smollm -- .models/smollm2-135m reference-two-tokens.json
```

Each reference file produces a corresponding `*-abap-result.json` in the model directory. The first initial run, before per-reference result naming was added, wrote `abap-result.json`.

## Implementation

- `ZCL_LLM_ENGINE->set_weight_reader` selects the streamed path and detaches eagerly allocated weights. `forward_pass` reads one embedding row, executes one transient block at a time, and scans the tied output head in chunks of 256 vocabulary rows. Hidden states and per-layer KV caches survive weight release.
- `ZIF_LLM_WEIGHT_READER` is the storage boundary. The off-stack adapter reads only requested BF16 tensor ranges from the safetensors file, decodes the representation, and reorders matrices from checkpoint `[output,input]` to existing ABAP matmul `[input,output]`. It retains no tensor cache. The host bridge is under `tools/offstack/abap`, outside the SAP source package.
- All neural-network calculations run in the ABAP tensor, math, attention, FFN and transformer-block implementations. The current verification runner calls the ABAP sampler in greedy mode for token selection.
- Actual model configuration reaches the engine. Rotary embeddings use split halves and theta 100000, matching this checkpoint; tied embeddings avoid storing a second full output matrix. The previous adjacent-pair mode remains available for its existing fixture.
- The local sampler dependency uses a small seeded ABAP implementation of the `cl_abap_random_float` subset absent from the pinned reuse library. Verification uses greedy decoding, so stochastic sampling is not part of this gate.

## First observed result

| Measurement | Result |
| --- | --- |
| Prompt / input ID | `Hello` / `[19556]` |
| Predicted next token / ID | `,` / `28` |
| Vocabulary logits compared | 49,152 |
| Maximum absolute logit error | `6.270539643082884e-13` |
| Elapsed time | 131.12 seconds |
| Sampled peak JavaScript heap | 528.29 MiB |
| Maximum resident process memory | 690.94 MiB |
| Source weight bytes read | 269,031,168 |
| Largest materialized tensor | 884,736 values |

The [recorded run](evidence/smollm2-135m-hello.json) includes the 30 layer comparisons. This initial run used the engine's matching SmolLM2 defaults and host-side argmax to check the logits; the current runner explicitly passes checkpoint configuration and invokes ABAP greedy selection. Report these as distinctions when reproducing the first result.

The [two-token prefix run](evidence/smollm2-135m-hello-comma.json) processed `Hello,` as `[19556,28]`, retained all layer caches, and selected token `339` (` I`) using the ABAP sampler. Its maximum absolute final-logit error was `3.232969447708456e-13`, across 49,152 values. Both positions' 30 layer states passed. It took 280.11 seconds, sampled 529.81 MiB peak heap, and recorded 678.11 MiB maximum resident memory. This run also used the matching engine defaults; the configuration bridge in the current runner supplies the same values explicitly.

A [final configured-path rerun](evidence/smollm2-135m-hello-configured.json) passed the checkpoint configuration explicitly and used ABAP greedy selection for `Hello`. It again selected token 28 and reproduced the same maximum logit error, taking 145.57 seconds with 527.51 MiB sampled peak heap and 682.78 MiB maximum resident memory. Timing varies with local load; these runs are correctness gates, not controlled throughput benchmarks.

The later [ABAP-tokenizer integration run](evidence/smollm2-135m-abap-tokenizer.json) also encoded the prompt and decoded the winner in ABAP. It selected the same token with the same logit error, taking 145.57 seconds. Its sampled peak heap was 568.75 MiB and maximum resident memory 756.30 MiB, including the loaded tokenizer tables.

Measurements describe this machine's Node process. Heap sampling is not a precise instantaneous peak. The runner explicitly requests garbage collection between layers and periodically between head chunks; ABAP object reference lifetimes and actual memory release must later be measured on SAP. No SAP throughput or memory claim follows from these numbers. Source tensor payload size is smaller than its JavaScript object representation.

## Remaining work

Prompt tokenization and output decoding now run in ABAP and have separate [parity evidence](TOKENIZER-VERIFICATION.md). Host code supplies JSON asset data and checkpoint byte ranges. Reference preparation uses Hugging Face tokenizers independently to produce expected IDs and text.

The reference deliberately uses NumPy float64 and original BF16 values. It is not a claim of bit-identical Hugging Face/PyTorch BF16 or float32 execution. INT8 artifacts must be validated against their own reference.

The next product milestone is short autoregressive generation using the streamed path and model-configured EOS handling. Performance profiling, SQL-backed readers and SAP measurements follow. The legacy `load_weights` zero-initialization path and unfinished Z-table loader have not been converted by this change.
