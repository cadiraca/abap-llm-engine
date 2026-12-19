"""Record deterministic golden results from the pinned Hugging Face tokenizer.

Only tokenizer.json is downloaded. The ABAP verification command consumes this
checked-in corpus without Python or the Hugging Face tokenizer at runtime.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import tokenizers
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from prepare_smollm import MODEL, REVISION

TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, default=Path(".models/smollm2-135m/tokenizer.json"))
    parser.add_argument("--output", type=Path, default=Path("tools/offstack/fixtures/tokenizer-cases.json"))
    args = parser.parse_args()
    if tokenizers.__version__ != "0.21.4":
        raise ValueError("Golden corpus requires tokenizers==0.21.4")
    if not args.tokenizer.exists():
        hf_hub_download(MODEL, "tokenizer.json", revision=REVISION, local_dir=args.tokenizer.parent)
    payload = args.tokenizer.read_bytes()
    if hashlib.sha256(payload).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Tokenizer differs from pinned checkpoint")
    asset = json.loads(payload)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    texts = [
        "", "Hello", "Hello,", " I", " Hello", "  Hello", "Hello ", "Hello  ",
        "Hello, world!", "I'm WE'RE can't won't he'd they've I'll I'd it's IT'S",
        "''' 're 'RE n't N'T", "helloHELLO HelloWorld", "aaaaaaa banana mississippi",
        "1234567890", " 123", "a12b34", "12.34 -56 +78 1e-10", "٣٤ １２ ²Ⅳ 𐒠𐒡",
        "a\n\nb", "a\r\nb", "\t\tHello\t", "a\v\fb", "\x00a\x00b\x7f",
        "你好 😀 café", "café cafe\u0301", "Español: ¿cómo estás?", "Ελληνικά Русский",
        "العربية עברית हिन्दी বাংলা", "日本語 한국어 ไทย", "👩🏽‍💻 👨‍👩‍👧‍👦 🇨🇴",
        "𐐀𐐨 𝟘𝟙𝟚 𐒠𐒡", "\ufeffHello\ufeff", "a\u200bb\u200dc",
        "a\x04b\x06c\x13d\x14e\x16f\x1dg", "\U00040000\U00080000",
        "[1,2] {\"x\":true} foo_bar=>baz();", "https://example.com/a?q=1&x=2",
        "WRITE: / 'Hello'.\nDATA(lv_i) = 123.", "a" * 96, " " * 64, "\n" * 24,
        "".join(chr(code) for code in range(256)),
    ]
    whitespace = [" ", "\t", "\n", "\r", "\r\n", "\v", "\f", "\u0085", "\u00a0",
                  "\u1680", "\u2000", "\u2007", "\u2028", "\u2029", "\u202f", "\u205f", "\u3000"]
    for space in whitespace:
        texts += [space + "Hello", "a" + space * 3 + "b", space * 2 + "123", "a" + space * 2]
    for special in asset["added_tokens"]:
        text = special["content"]
        texts += [text, " x" + text + "y ", text + text, "\n" + text + " 123"]
    texts += ["<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
              "<|not_special|>", "<|IM_START|>", "<|endoftext|>😀<repo_name>café"]
    rng = random.Random(20261018)
    alphabet = list("abcABC0123.,!?'-_ /\t\n") + list("éΩ中你😀𝟙\u0301\u0085\ufeff\u00a0\u200b")
    for _ in range(300):
        texts.append("".join(rng.choice(alphabet) for _ in range(rng.randint(0, 64))))
    # Independent expected results are produced by Rust tokenizers, never by ABAP.
    cases = []
    for text in dict.fromkeys(texts):
        ids = tokenizer.encode(text).ids
        cases.append(dict(text=text, ids=ids, decoded=tokenizer.decode(ids),
                          decoded_with_specials=tokenizer.decode(ids, skip_special_tokens=False)))
    byte_symbols = [code for code in range(256) if 33 <= code <= 126 or 161 <= code <= 172 or code >= 174]
    mapping = {byte: chr(byte) for byte in byte_symbols}
    for byte in range(256):
        if byte not in mapping:
            mapping[byte] = chr(256 + len(mapping) - len(byte_symbols))
    byte_ids = {byte: asset["model"]["vocab"][symbol] for byte, symbol in mapping.items()
                if symbol in asset["model"]["vocab"]}
    sequences = [[token_id] for token_id in byte_ids.values()]
    malformed = [[0xE0, 0x80, 0xAF], [0xED, 0xA0, 0x80], [0xF4, 0x90, 0x80, 0x80],
                 [0xE2, 0x82], [0xF0, 0x9F], [0xE2, 0x28, 0xA1], [0xEF, 0xBB, 0xBF],
                 [0xEF, 0xBF, 0xBD], [0xF0, 0x9F, 0x98, 0x80], [0xC3, 0xA9]]
    for raw in malformed:
        sequences.append([byte_ids[byte] for byte in raw])
    for _ in range(256):
        sequences.append([rng.choice(list(byte_ids.values())) for _ in range(rng.randint(1, 8))])
    sequences += [[value] for value in rng.sample(range(49152), 512)]
    sequences += [[byte_ids[0xC3], 0, byte_ids[0xA9]], [0, 1, 2, 3, 4], [49152, 50000]]
    decode_cases = [dict(ids=ids, decoded=tokenizer.decode(ids),
                         decoded_with_specials=tokenizer.decode(ids, skip_special_tokens=False)) for ids in sequences]
    output = dict(model=MODEL, revision=REVISION, tokenizer_sha256=TOKENIZER_SHA256,
                  reference=f"Hugging Face tokenizers {tokenizers.__version__}", seed=20261018,
                  cases=cases, decode_cases=decode_cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(f"Recorded {len(cases)} encoding cases and {len(decode_cases)} decoding cases in {args.output}")


if __name__ == "__main__":
    main()
