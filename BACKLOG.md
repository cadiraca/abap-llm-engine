# ABAP LLM Engine backlog

Updated: 2026-10-18. This file is the current source of truth for scope, order and delivery status. Update it as work starts, completes or changes. Technical design, commands and measurements live in the linked documents.

## Product objective

Run pretrained SmolLM2-135M inference in ABAP: accept a text prompt, tokenize it, generate tokens through the real transformer, and decode the completion. Keep live weights bounded through layer streaming and embedding/output chunks. Develop and verify off-stack first, then validate the same ABAP inference code on SAP with a table-backed weight reader.

The first delivery milestone is **a short, reproducible completion produced through ABAP tokenization, inference and greedy generation**. This milestone is now met off-stack: ABAP tokenization, next-token neural inference and greedy multi-token generation run end-to-end and are reference-verified. SAP execution remains pending.

## Current position

| ID | Status | Delivered | Evidence |
| --- | --- | --- | --- |
| D01 | Done | Pinned local build and executable ABAP tests | `npm test`: sixteen ABAP Unit methods and four adapter tests passed locally; [workflow](docs/OFF-STACK-DEVELOPMENT.md) |
| D02 | Done | Complete real BF16 SmolLM2 forward pass, model configuration, split-half RoPE and tied output weights | All 30 layers and 49,152 logits checked; [verification](docs/SMOLLM2-VERIFICATION.md) |
| D03 | Done | Layer streaming, embedding row reads, output chunks and retained KV caches | `ZIF_LLM_WEIGHT_READER`, streamed engine, two-layer unit test and real checkpoint runs; [implementation](docs/SMOLLM2-VERIFICATION.md#implementation) |
| D04 | Done | Numerically verified next-token predictions | `Hello` → `,`; `Hello,` → ` I`; [recorded runs](docs/evidence/) |
| D05 | Done | ABAP byte-level BPE tokenizer and real-model integration | 473 encoding cases and 1,016 decoding cases matched; `Hello` → `,` through ABAP encoding, inference, selection and decoding; [tokenizer evidence](docs/TOKENIZER-VERIFICATION.md) |

“Done” above describes the exercised local path. The original D04 runs used host tokenization; D05 verifies the ABAP tokenizer and removes that runtime dependency. SAP execution, INT8 parity, stochastic sampling and production throughput are not established by those results. CI is configured; a remote run has not yet been observed.

## Ordered backlog

**T01, T02, T03 and T04 are done. T05 is next.**

| ID | Status | Work | Depends on | Acceptance |
| --- | --- | --- | --- | --- |
| T01 | Done | Complete ABAP tokenizer parity | D02 | Loaded all 49,152 vocabulary entries, 48,900 merges and 17 specials from the pinned asset. Matched 473 encoding and 1,016 decoding cases, plus a real-model next-token pass with ABAP prompt/output processing. [Verification and acceptance evidence](docs/TOKENIZER-VERIFICATION.md). |
| T02 | Done | Complete short greedy text generation | T01, D03 | `npm run verify:generate` accepts a prompt and `ZCL_LLM_ENGINE->generate_greedy` owns the token loop and greedy argmax selection. `Hello` → six generated tokens `[28,339,5248,2045,288,325]` (", I'm going to be"), no EOS. Every generated token and all 49,152 logits per step matched an independent NumPy-float64-on-BF16 multi-step reference (max abs logit error 6.27e-13 ≤ 1e-8); KV caches retained across prefill and all six steps; model-configured EOS (0), context limit (8,192) and output limit honored. Checkpoint `80521b40…55da1`, tokenizer `9ca9acdd…e47c`, revision `93efa2f0…75a2`. [Generation evidence](.models/smollm2-135m/reference-generate-abap-result.json) via [verify-generate.mjs](tools/offstack/verify-generate.mjs) against [reference-generate.json](.models/smollm2-135m/reference-generate.json). |
| T03 | Done | Establish a reproducible memory and failure envelope | T02 | `npm run verify:envelope` records per-stage reads/bytes/time and per-read memory samples for a short `Hello` generation (prefill + 2 greedy steps, 90 layer visits): embed-row 3 reads/3,456 B, layer-load 810 reads/637 MB, final-norm 3 reads/3,456 B, LM-head 576 chunked reads/170 MB. One-layer weight lifetime confirmed — largest single read 884,736 elements (one layer's MLP projection), never the 28,311,552-element full head; every layer visit reads exactly 9 streamed tensors; embedding reads bounded to 1 row (576 elements), LM-head chunks bounded to ≤256 rows (147,456 elements). Four failure probes each fail clearly: missing tensor (`Unsupported or missing tensor`), invalid dimensions (`Invalid row request`), malformed artifact (`Truncated checkpoint`), invalid input (ABAP `ASSERTION_FAILED` for generation before weights bound). Steps still match the independent reference (max abs logit error 6.27e-13 ≤ 1e-8). All numbers labeled Node measurements, distinct from SAP: elapsed 431 s, sampled peak heap 1,587 MiB, process max RSS 1,630 MiB, node v22.13.0 darwin arm64. [Envelope evidence](.models/smollm2-135m/reference-generate-envelope.json) via [verify-envelope.mjs](tools/offstack/verify-envelope.mjs). |
| T04 | Done | Profile and improve the measured bottleneck | T03 | `npm run verify:profile` separates the four cost areas over a short `Hello` generation (prefill + 2 greedy steps) and preserves reference parity (winners `[28,339]`, max abs logit error 6.27e-13 ≤ 1e-8). Before profile: loading 157 ms (0.04%), representation conversion 46,604 ms (10.5%), numerical operations (matmul) 341,720 ms (77.0% — largest), output projection 8,775 ms (2.0%); elapsed 443.69 s; 0.2705 tokens/min; 221,844 ms/token. Optimized the largest cost by replacing the tiled matmul in `ZCL_LLM_TENSOR` with a flat i/j/k loop (scalar accumulator, hoisted row bases, single result write per cell; ascending-k summation order kept bit-identical). After profile: numerical operations 297,330 ms (−13.0%); elapsed 397.03 s (−10.5%); representation conversion 45,891 ms; output projection 8,628 ms; loading 161 ms. Throughput target (Node): ≥ 0.30 tokens/min / ≤ 200,000 ms/token for the streamed `Hello` 2-step run, met at 0.3022 tokens/min / 198,516 ms/token. All numbers Node measurements, distinct from SAP: node v22.13.0 darwin arm64. [Profile evidence](.models/smollm2-135m/reference-generate-profile.json) via [verify-profile.mjs](tools/offstack/verify-profile.mjs). |
| T05 | Planned | Add streamed INT8 artifact support | T02 | Extend the existing converter/reader boundary with indexed chunks and per-row scales. Validate dequantization, intermediate states and generated tokens against a reference using the identical quantized weights. Retain the original BF16 reference gate. |
| T06 | Planned | Implement a local table-backed weight reader | T05 | SQLite fixtures exercise the ABAP reader contract, selective layer reads and bounded embedding/head chunks. Cover model/version/client isolation and binary round-trips. Produce the same results as the artifact reader. |
| T07 | Planned | Integrate the SAP Z-table reader | T06 | Connect table-backed weights to the streamed engine, complete the relevant legacy loader path, and remove reliance on zero-weight initialization for real inference. Validate the existing uploaded-weight format or document the required conversion. |
| T08 | Planned | Measure native SAP execution | T07 | Repeat the reference prompts and short generation on SAP. Record native peak memory, database/compute time and output parity. Demonstrate that work-process weight residency follows the streaming design. |
| T09 | Planned | Reconcile README claims with observed capability | D04 | Clearly distinguish working local inference, pending SAP integration and proposed acceleration. Replace unsupported memory/throughput claims with evidence or explicitly identified estimates. |
| T10 | Planned | Observe remote CI | D01 | Observe the existing GitHub Actions workflow passing from a clean checkout. Keep fast tests independent of model downloads; real-model verification remains an explicit command. |

T09 and T10 can proceed independently of the model work. T04 and T05 can be reordered after profiling. HANA/native acceleration, asynchronous prefetch, multi-session batching, stochastic-sampling parity and model training are outside the first delivery milestone; add scoped work only when a requirement or measurement justifies it.

## Completion rules

- Set an item to **In progress** when implementation starts; keep the next item visible.
- Mark it **Done** only when its acceptance criteria have been exercised and link the evidence or changed files.
- Record partial results as partial; compilation alone does not establish numerical parity.
- Preserve checkpoint/tokenizer versions and distinguish original-weight references from quantized references.
- Document material changes in scope or order here, so future sessions resume from the same backlog.

## Supporting documents

- [Development workflow and original milestone design](docs/OFF-STACK-DEVELOPMENT.md)
- [Real-model verification, commands and measured results](docs/SMOLLM2-VERIFICATION.md)
- [ABAP tokenizer parity and integration evidence](docs/TOKENIZER-VERIFICATION.md)
- [AirLLM-inspired ABAP memory design](docs/AIRLLM-ABAP-ASSESSMENT.md)
- [Initial repository assessment](docs/OFF-STACK-ASSESSMENT.md) and [transpiler research](docs/TRANSPILER-RESEARCH.md)
