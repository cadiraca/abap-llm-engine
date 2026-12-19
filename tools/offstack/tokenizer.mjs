import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";

// Asset loading only. Segmentation, byte mapping, BPE and decoding run in ABAP.
export async function loadTokenizer(filename, runtime) {
  const bytes = readFileSync(filename);
  const asset = JSON.parse(bytes);
  const sequence = asset.pre_tokenizer?.pretokenizers;
  if (asset.normalizer !== null || asset.post_processor !== null || asset.truncation !== null || asset.padding !== null
      || asset.model?.type !== "BPE" || asset.decoder?.type !== "ByteLevel"
      || asset.pre_tokenizer?.type !== "Sequence" || sequence?.length !== 2
      || sequence[0].type !== "Digits" || sequence[0].individual_digits !== true
      || sequence[1].type !== "ByteLevel" || sequence[1].add_prefix_space !== false || sequence[1].use_regex !== true
      || asset.model.dropout !== null || asset.model.unk_token !== null
      || asset.model.continuing_subword_prefix !== null || asset.model.end_of_word_suffix !== null
      || asset.model.fuse_unk !== false || asset.model.byte_fallback !== false || asset.model.ignore_merges !== false) {
    throw new Error("Unsupported tokenizer configuration: expected the SmolLM2 byte-level BPE profile");
  }
  const cls = runtime.Classes.ZCL_LLM_BPE_TOKENIZER;
  const vocab = cls.ty_vocab.clone();
  const entries = Object.entries(asset.model.vocab).sort((a, b) => a[1] - b[1]);
  entries.forEach(([token, id], index) => {
    if (id !== index) throw new Error("Vocabulary IDs must be contiguous from zero");
    vocab.append(new runtime.types.String().set(token));
  });
  const merges = cls.ty_merge_pairs.clone();
  asset.model.merges.forEach((pair, rank) => {
    if (typeof pair !== "string") throw new Error("Expected serialized BPE merge pairs");
    const parts = pair.split(" ");
    if (parts.length !== 2 || parts.some(part => !Object.hasOwn(asset.model.vocab, part))
        || !Object.hasOwn(asset.model.vocab, parts.join(""))) throw new Error(`Invalid merge ${rank}`);
    const row = merges.getRowType().clone();
    row.get().token_a.set(parts[0]);
    row.get().token_b.set(parts[1]);
    row.get().priority.set(rank);
    merges.append(row);
  });
  const specials = cls.ty_special_tokens.clone();
  const seen = new Set();
  for (const special of asset.added_tokens) {
    if (special.single_word || special.lstrip || special.rstrip || special.normalized || !special.special
        || asset.model.vocab[special.content] !== special.id || seen.has(special.id)) {
      throw new Error("Unsupported added-token configuration");
    }
    seen.add(special.id);
    const row = specials.getRowType().clone();
    row.get().token.set(special.content);
    row.get().token_id.set(special.id);
    specials.append(row);
  }
  const tokenizer = await new cls().constructor_({it_vocab: vocab, it_merges: merges,
    iv_byte_level: runtime.builtin.abap_true, iv_individual_digits: runtime.builtin.abap_true,
    it_special_tokens: specials});
  return {tokenizer, sha256: createHash("sha256").update(bytes).digest("hex"),
    vocab_size: entries.length, merges: asset.model.merges.length, specials: seen.size};
}
