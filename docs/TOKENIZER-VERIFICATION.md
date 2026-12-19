# ABAP tokenizer parity

T01 implements the tokenizer profile in the pinned SmolLM2-135M checkpoint: individual numeric characters, GPT-2 byte-level pre-tokenization, ranked byte-pair merging, special-token matching and UTF-8 decoding. All of these steps run in `ZCL_LLM_BPE_TOKENIZER`. The Node adapter parses JSON and supplies typed vocabulary/merge/configuration data; it performs no tokenization.

## Run

The ordinary regression suite needs no model download:

```sh
npm ci
npm test
```

It now includes sixteen ABAP Unit methods and four Node adapter tests. Six ABAP methods cover tokenizer whitespace, individual digits, Unicode roundtrips, special-token policy, incomplete UTF-8 and the original character-mode constructor. Adapter tests cover asset loading and rejection of unsupported profiles or malformed data.

To verify the full tokenizer, install the existing Python tool requirements and prepare its small asset/reference corpus. This downloads only `tokenizer.json` when absent:

```sh
python3 -m venv .venv
.venv/bin/pip install -r tools/offstack/requirements.txt
.venv/bin/python tools/offstack/prepare_tokenizer.py
npm run verify:tokenizer
```

The reference corpus is checked in at [tokenizer-cases.json](../tools/offstack/fixtures/tokenizer-cases.json). Once the asset is present, verification needs Node only; it never invokes Python or the Hugging Face tokenizer. Regeneration requires `tokenizers==0.21.4`, uses seed `20261018`, and pins model revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. Both preparation and verification check tokenizer SHA256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`.

## Evidence

The [parity run](evidence/tokenizer-parity.json) passed:

| Coverage | Count |
| --- | ---: |
| Encoding cases, each also decoded with specials kept and skipped | 473 |
| Additional decoding cases, with specials kept and skipped | 1,016 |
| Loaded vocabulary entries | 49,152 |
| Ranked merge pairs | 48,900 |
| Special tokens | 17 |

Cases cover leading/repeated/trailing spaces, tabs, LF/CRLF, Unicode whitespace, punctuation, contractions, ASCII and Unicode numbers, combining marks, CJK and other scripts, emoji/supplementary characters, every configured special token, deterministic mixed-text fuzz cases, individual available byte tokens, sampled vocabulary entries and malformed/incomplete UTF-8 byte sequences. Assertions compare IDs and decoded strings exactly.

The real-model verification command also uses the ABAP tokenizer to encode its prompt and decode the ABAP sampler's selected token. The reference prompt IDs and output text remain independent expected values. See [model verification](SMOLLM2-VERIFICATION.md) for its checkpoint and numerical checks.

The [integrated real-model run](evidence/smollm2-135m-abap-tokenizer.json) passed: ABAP encoded `Hello` to `[19556]`, ran all 30 layers, selected ID `28`, and decoded it as `,`. All 49,152 logits agreed with the independent reference within `6.270539643082884e-13`. It took 145.57 seconds in the local Node runtime; no host tokenizer was invoked during execution.

## Implementation decisions

- Numeric splitting occurs before the byte-level word pattern, preserving the actual configured pipeline order. Unicode whitespace is explicit in the pattern so local JavaScript and ABAP PCRE use the same character set.
- Text is encoded as UTF-8, then bytes are mapped into the reversible GPT-2 alphabet. Vocabulary and merge lookups use hashed tables; merges select the lowest rank and break ties at the leftmost position.
- Added special tokens are recognized before ordinary text splitting. Decoding skips them by default and can retain them through `iv_skip_special_tokens = abap_false`.
- Byte sequences are joined across token boundaries before UTF-8 decoding. A pure ABAP decoder reproduces replacement-character handling for partial or invalid sequences, including bytes split across tokens. Do not decode tokens separately and concatenate the resulting text when a token can end inside a UTF-8 character.
- The checkpoint omits some base byte symbols and configures neither an unknown token nor byte fallback. Those missing symbols are dropped, matching the reference. Exact parity therefore does not imply lossless roundtrips for every possible input; the corpus checks the reference's lossy cases too.
- Existing callers retain character-level behavior unless they enable `iv_byte_level`. The local real-model loader enables byte-level processing and individual digits and supplies the checkpoint's special-token IDs.

The upstream definitions used to check behavior are Hugging Face's [byte-level pre-tokenizer/decoder](https://github.com/huggingface/tokenizers/blob/v0.21.4/tokenizers/src/pre_tokenizers/byte_level.rs), [numeric splitting](https://github.com/huggingface/tokenizers/blob/v0.21.4/tokenizers/src/pre_tokenizers/digits.rs), and [BPE symbol handling](https://github.com/huggingface/tokenizers/blob/v0.21.4/tokenizers/src/models/bpe/model.rs).

## Bounds

This implements the pinned checkpoint's profile, not arbitrary Hugging Face tokenizer configurations. The loader rejects unsupported normalizers, processors, padding/truncation, prefix-space behavior and added-token flags. Native SAP execution remains T08; these tests establish off-stack behavior. The sampled corpus is broad evidence, not an exhaustive proof over every Unicode string. Stochastic BPE dropout is unsupported by this profile.

Next is T02: short autoregressive generation with model-configured EOS and context limits, reference checks at each generated step, and decoding the complete generated token sequence.
