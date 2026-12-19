# AirLLM-style bounded-memory ABAP inference

Source inspection: 2026-10-18. No application changes or executions. Local source paths below are the evidence; resource estimates and implementation recommendations are engineering inferences, not SAP measurements.

## Conclusion

Yes: load the weights needed by one transformer block, execute it, release its weights, then continue. ABAP can implement this orchestration using the existing numerical code and Z-table weights. It would reduce the model-weight working set substantially. It does not reduce the number of model calculations, and it trades resident weights for repeated database/file reads and dequantization. The current SAP hang cannot be attributed to memory alone from this checkout.

The most useful first implementation is one streamed block plus a bounded embedding/head reader, short contexts, deterministic greedy generation, and timing/memory measurements around each stage. Projection/chunk streaming can follow if a complete block exceeds the measured budget.

## What the inspected AirLLM actually does

- The main implementation instantiates a Hugging Face model on `meta`, then attaches hooks to embeddings, decoder blocks, final normalization and output head. Before each module, it loads that module's shard into host memory and transfers its tensors to the execution device; afterward it evicts the module weights back to `meta`. Hugging Face owns attention/cache/generation behavior. See [AirLLM base](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/airllm_base.py:60), [CPU load](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/airllm_base.py:429), [execution hooks](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/airllm_base.py:879).
- Shards are prepared once and persisted as safetensors. The persister explicitly reads a layer onto the CPU. This is streaming between storage, host RAM and device memory, not a mechanism that eliminates all CPU memory use. Conversion can load original checkpoint shards, and the single-file PyTorch path loads the full original file to build its index. See [persister](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/persist/safetensor_model_persister.py:32), [initial split](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/utils.py:550), [shard loading and saving](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/utils.py:730).
- Optional next-layer prefetch overlaps storage reads with compute, increasing simultaneous host-memory use. Pinned-memory conversion can also create copies. Start the ABAP implementation without prefetch. See [pinning comments and bound](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/airllm_base.py:442), [prefetch scheduling](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/airllm_base.py:890).
- An important exception: the local AirLLM keeps tied input/output embedding weights resident on the execution device and streams only blocks/final norm. This shortcut is unsuitable for a strict ABAP memory budget because this model's embedding matrix alone expands to 216 MiB of numeric payload. See [tied embedding handling](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/airllm_base.py:748).
- The MLX implementation similarly loads a block, executes it, forces evaluation, retains its KV cache and deletes the block. It repeats layer loading during subsequent token generation. See [initial pass](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/airllm_llama_mlx.py:304), [decode loop](/Users/carlosdiego.ramirez/mydevs/github/airllm/air_llm/airllm/airllm_llama_mlx.py:390).

## Why the present ABAP code has a large working set

The engine's `load_weights` allocates zeros for both the entire embedding matrix and entire output matrix, plus every block's matrices. It does so even when its source parameter is `ZTAB`; this method does not read the uploaded weights. The engine retains all blocks in `mt_blocks`, and each block retains its attention/FFN tensors through instance references. See [allocation](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zcl_llm_engine.clas.abap:171), [block references](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zcl_llm_transformer_block.clas.abap:66).

The separate loader selects every weight row for a model, dequantizes the rows into float tables, and retains the resulting tensors in a local list until the method ends. The hook to apply these tensors to the engine is unfinished. Non-INT8 decoding is also unfinished. See [Z-table loader](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zcl_llm_model_loader.clas.abap:104), [application placeholder](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zcl_llm_model_loader.clas.abap:306).

Consequently, uploaded INT8 storage does not imply INT8 runtime memory: [the tensor type is a table of `f`](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zif_llm_tensor.intf.abap:8), and [dequantization appends floating values](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zcl_llm_model_loader.clas.abap:257). Estimates below assume eight-byte `f` numeric payload and exclude internal-table/object overhead, temporary allocations and any implementation-specific sharing.

This is the checkout's behavior, not proof of the deployed SAP version or exact phase where the reported run stalls. Identify whether it is allocating zero tensors, selecting/dequantizing real tensors, or performing matrix arithmetic before choosing a fix.

## Memory and work estimates for the default configuration

The [default configuration](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zcl_llm_engine.clas.abap:131) has hidden 576, intermediate 1536, 30 blocks, 9 query heads, 3 KV heads, 64 dimensions/head and vocabulary 49,152. MiB/GiB use binary units.

| Component | Formula / elements | Eight-byte numeric payload |
|---|---|---:|
| Embedding matrix | 49,152 × 576 = 28,311,552 | 216 MiB |
| Separate LM head | Same element count | 216 MiB |
| One decoder block incl. two norms | 2×576² + 2×576×192 + 3×576×1536 + 2×576 = 3,540,096 | 27.01 MiB |
| All 30 blocks | 106,202,880 | 810.26 MiB |
| Current allocated weight tensors incl. both embedding/head and final norm | 162,826,560 | 1.213 GiB |
| Hypothetical shared embedding/head payload incl. blocks and final norm | 134,515,008 | 1.002 GiB |
| Largest block projection | 576×1536 = 884,736 | 6.75 MiB |
| Embedding for one token | 576 | 4.5 KiB |
| Full output logits | 49,152 | 384 KiB |
| Output head chunk of 256 vocabulary rows | 256×576 | 1.125 MiB |
| KV cache per cached token across all layers | 30×2×3×64 = 11,520 | 90 KiB |
| KV cache at 512 / 8192 tokens | Previous row × context | 45 / 720 MiB |

The actual checkpoint's weight tying must be inspected; the current engine allocates independent input and output tensors regardless. One streamed block could bring expanded block weights from ~810 MiB to ~27 MiB, but total process memory also includes compressed input bytes, dequantization buffers, retained cache, activations and runtime overhead. These are not peak-memory guarantees.

The seven dense projections per block plus output head require approximately **134,479,872 scalar multiply-accumulate operations per processed token**, excluding attention over the cache, normalization and activation functions. [Matrix multiplication uses nested ABAP loops and table element access](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zcl_llm_tensor.clas.abap:166). Short output length does not remove this work: even a single token traverses the whole model.

## Proposed ABAP design

1. Replace eager model loading with a weight-provider interface and metadata validation. Operations should read a block/projection, obtain one token embedding, and scan output-head chunks. The engine stores model configuration, provider and generation state; it must not allocate zeros for absent full-model weights.
2. Start with one transient transformer block per iteration: fetch only that block's named tensor rows, decode and transpose its matrices to the engine's expected layout, set weights, execute, then release all references before reading the next block. Preserve the hidden state and that layer's cache independently. A provider must not silently accumulate every previously accessed tensor.
3. Fetch embedding rows selectively. The current [storage schema](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zllm_weights.tabl.abap:21) stores one full tensor as an `xstring` in one row; selecting that row still transfers the complete embedding blob even if only 576 values are needed. For predictable request size, add chunked weight storage keyed by model/version, tensor and row/block offset, with metadata for shape, dtype, scale layout and checksum. Alternatively use a seekable indexed application-server format if available. A bounded reader must fetch bounded blobs, not read a giant tensor then slice it.
4. Scan the output head by vocabulary rows, computing each chunk's logits and discarding its weights. Keep the full 49,152 logits initially: its 384 KiB payload is small compared with the matrix and preserves the existing sampler's global softmax/top-p behavior. Greedy mode only needs the running best token. Exact top-p needs a global distribution or an equivalent mathematically complete algorithm. Tied embeddings can serve as output-head row chunks without materializing a second matrix.
5. Keep weights quantized in storage; dequantize only a block or projection initially. Later, a quantized matrix-vector primitive can read packed INT8 weights, apply per-output-row scales while accumulating into `f`, and avoid creating expanded weight tables altogether. This reduces expanded memory but still requires all relevant weight bytes and arithmetic. It is a new kernel, not a consequence of storing INT8 rows.
6. Keep KV caches separate from temporary blocks. [Current caches hold K/V for each position](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zcl_llm_attention.clas.abap:14), and [forward inserts newly computed K/V](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zcl_llm_attention.clas.abap:119). Destroying a block must not destroy the accumulated session cache. Start with a bounded in-process context. If needed later, persist each layer's KV data and load only the active layer's cache, accepting more I/O. Do not silently truncate context and claim equivalent model behavior.
7. Explicitly release or overwrite the attention/FFN/norm tensor references, local tensor maps, raw input blobs and decoded temporary tables between blocks. Clearing only a local block variable is insufficient if `mt_blocks` or other structures still reference its tensors. In the first design, put the full block operation in a helper method so local aliases have a clear lifetime. `FREE` a reference is not a guarantee of an immediate reduction in OS-reported work-process memory; measure live allocations and peak usage on the target system.

Projection-level streaming further lowers peak weights toward the largest projection's 6.75 MiB expanded payload, plus temporaries. Attention needs Q/K/V activations retained between projection calls; FFN needs gate/up activations for their product. These activations are small for one token. Deallocate weights after the corresponding computation, retain outputs, and proceed.

## The I/O tradeoff

Each generated token depends on the previous token's sampled output. A single autoregressive sequence cannot run token 2 through block 0 until token 1 has finished every block and the head. Thus streaming normally rereads all block weights and the head for every generated token.

For these dimensions, block projection weights plus one output-head matrix total **134,479,872 INT8 bytes ≈128.25 MiB per token**, before scales, norms, embedding lookup, SQL/protocol overhead, or redundant reads. At 100 generated tokens that is ~12.52 GiB of weight bytes transferred to the application process even if the database serves them from cache. Repeated dequantization adds CPU work. A full-layer expanded representation would move ~1 GiB/token before overhead. Storage bandwidth sets a lower-bound I/O time, not a prediction of actual throughput.

The [current prefill processes prompt tokens individually](/Users/carlosdiego.ramirez/mydevs/github/abap-llm-engine/src/zcl_llm_engine.clas.abap:323). Leaving that scheduling unchanged would reread the model for every prompt token too. A later layer-major prompt prefill can load one layer and process the known prompt positions in order before advancing layers, retaining prompt activations; that amortizes reads across known prompt tokens. It does not permit batching unknown future tokens of one sequence. Independent sessions can also share one layer load, at the cost of larger activation/cache working sets and scheduling complexity.

## Evidence needed and a small implementation sequence

First capture the exact SAP report/class version, dimensions, prompt length and elapsed time at allocation, database read, dequantization, first block and output head. Record peak memory and CPU versus DB time using the target system's available diagnostics. A nonterminating run could be allocation pressure, extremely slow scalar arithmetic, repeated copying, database reads or a runtime failure; the code alone does not establish which occurred.

Then build: (1) tiny deterministic model plus one streamed block and logits parity against the existing reference, (2) bounded embedding/head storage, (3) one real-model token with a short context and measured resource envelope, (4) a short decode, then (5) optimized kernels or prompt prefill only where measurements justify them. Acceptance should include numerical parity, absence of full-model allocation, observed bounded live weight memory, and separate load/dequantization/compute timings. This report does not implement or run those checks.

The transpiler/off-stack environment is useful for functional development and parity. Its JavaScript heap and execution speeds cannot establish an SAP work process memory budget or performance. No additional generic AirLLM examples are required to design the provider and execution lifecycle; the missing high-value evidence is the actual deployed SAP path and measurements.
