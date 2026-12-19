"""Fetch pinned BF16 SmolLM2 and compute an independent NumPy float64 reference.

No training or quantization. Reads tensors through a memory-mapped checkpoint.
Reference tokenization uses Hugging Face; the runtime gate compares ABAP's IDs.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
CHECKPOINT_SHA256 = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"


class Checkpoint:
    def __init__(self, path):
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            self.header = json.loads(stream.read(length))
        self.offset = length + 8
        self.raw = np.memmap(path, mode="r", dtype=np.uint8)

    def tensor(self, name):
        meta = self.header[name]
        assert meta["dtype"] == "BF16", meta
        start, end = meta["data_offsets"]
        values = self.raw[self.offset + start:self.offset + end].view("<u2")
        return (values.astype(np.uint32) << 16).view("<f4").astype(np.float64).reshape(meta["shape"])


def reference(checkpoint, config, token_ids):
    hidden_size = config["hidden_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    dimension = hidden_size // heads
    cache = [[] for _ in range(config["num_hidden_layers"])]
    states = []

    def norm(x, weights):
        return x / np.sqrt(np.mean(x * x) + config["rms_norm_eps"]) * weights

    def rotate(x, count, position):
        x = x.reshape(count, dimension)
        half = dimension // 2
        angle = position / config["rope_theta"] ** (np.arange(half) * 2 / dimension)
        a, b = x[:, :half], x[:, half:]
        return np.concatenate((a * np.cos(angle) - b * np.sin(angle),
                               b * np.cos(angle) + a * np.sin(angle)), axis=1)

    for position, token_id in enumerate(token_ids):
        # Only one row needs to remain live after this indexing operation.
        x = checkpoint.tensor("model.embed_tokens.weight")[token_id].copy()
        layer_states = []
        for layer in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{layer}."
            normalized = norm(x, checkpoint.tensor(prefix + "input_layernorm.weight"))
            q = rotate(checkpoint.tensor(prefix + "self_attn.q_proj.weight") @ normalized, heads, position)
            k = rotate(checkpoint.tensor(prefix + "self_attn.k_proj.weight") @ normalized, kv_heads, position)
            v = (checkpoint.tensor(prefix + "self_attn.v_proj.weight") @ normalized).reshape(kv_heads, dimension)
            cache[layer].append((k, v))
            keys = np.stack([entry[0] for entry in cache[layer]])
            values = np.stack([entry[1] for entry in cache[layer]])
            output = []
            for head in range(heads):
                group = head // (heads // kv_heads)
                scores = keys[:, group] @ q[head] / np.sqrt(dimension)
                weights = np.exp(scores - np.max(scores))
                weights /= np.sum(weights)
                output.extend(weights @ values[:, group])
            x = x + checkpoint.tensor(prefix + "self_attn.o_proj.weight") @ np.array(output)
            normalized = norm(x, checkpoint.tensor(prefix + "post_attention_layernorm.weight"))
            gate = checkpoint.tensor(prefix + "mlp.gate_proj.weight") @ normalized
            up = checkpoint.tensor(prefix + "mlp.up_proj.weight") @ normalized
            x = x + checkpoint.tensor(prefix + "mlp.down_proj.weight") @ (gate / (1 + np.exp(-gate)) * up)
            layer_states.append(x.tolist())
        states.append(layer_states)
    normalized = norm(x, checkpoint.tensor("model.norm.weight"))
    logits = checkpoint.tensor("model.embed_tokens.weight") @ normalized
    return logits, states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--directory", type=Path, default=Path(".models/smollm2-135m"))
    parser.add_argument("--output-reference", default="reference.json")
    parser.add_argument("--generate-steps", type=int, default=0,
                        help="When > 0, greedily generate this many tokens and record a per-step reference")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    for filename in ["config.json", "tokenizer.json", "model.safetensors"]:
        if not (directory / filename).exists():
            hf_hub_download(MODEL, filename, revision=REVISION, local_dir=directory)
    config = json.loads((directory / "config.json").read_text())
    with (directory / "model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA256 differs from the pinned Hugging Face artifact")
    assert config["tie_word_embeddings"] and not config["rope_interleaved"]
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    ids = tokenizer.encode(args.prompt).ids
    if not ids:
        raise ValueError("Prompt must encode to at least one token")
    checkpoint = Checkpoint(directory / "model.safetensors")

    if args.generate_steps > 0:
        eos_token_id = config["eos_token_id"]
        max_position = config["max_position_embeddings"]
        print(f"Generating reference: {args.prompt!r}, token IDs {ids}, "
              f"greedy for up to {args.generate_steps} steps", flush=True)
        sequence = list(ids)
        steps = []
        for step in range(args.generate_steps):
            if len(sequence) >= max_position:
                break
            logits, _ = reference(checkpoint, config, sequence)
            winner = int(np.argmax(logits))
            steps.append(dict(step=step, position=len(sequence) - 1,
                              input_token_ids=list(sequence), logits=logits.tolist(),
                              next_token_id=winner, next_token=tokenizer.decode([winner])))
            sequence.append(winner)
            print(f"  step {step}: position {len(sequence) - 2} -> token {winner} "
                  f"{tokenizer.decode([winner])!r}", flush=True)
            if winner == eos_token_id:
                break
        output = dict(model=MODEL, revision=REVISION, checkpoint_sha256=digest, config=config,
                      prompt=args.prompt, prompt_token_ids=ids, eos_token_id=eos_token_id,
                      max_position_embeddings=max_position, requested_steps=args.generate_steps,
                      steps=steps, generated_token_ids=[s["next_token_id"] for s in steps],
                      generated_text=tokenizer.decode([s["next_token_id"] for s in steps]),
                      final_token_ids=sequence,
                      reference="NumPy float64 on original BF16 checkpoint")
        (directory / args.output_reference).write_text(json.dumps(output))
        print(json.dumps({"revision": REVISION, "prompt": args.prompt,
                          "prompt_token_ids": ids, "generated_token_ids": output["generated_token_ids"],
                          "generated_text": output["generated_text"],
                          "steps_recorded": len(steps)}, indent=2))
        return

    print(f"Computing reference: {args.prompt!r}, token IDs {ids}", flush=True)
    logits, states = reference(checkpoint, config, ids)
    winner = int(np.argmax(logits))
    output = dict(model=MODEL, revision=REVISION, checkpoint_sha256=digest, config=config,
                  prompt=args.prompt, token_ids=ids, logits=logits.tolist(), layer_states=states,
                  next_token_id=winner, next_token=tokenizer.decode([winner]),
                  reference="NumPy float64 on original BF16 checkpoint")
    (directory / args.output_reference).write_text(json.dumps(output))
    print(json.dumps({key: output[key] for key in ["revision", "prompt", "token_ids", "next_token_id", "next_token"]}, indent=2))


if __name__ == "__main__":
    main()
