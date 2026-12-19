"""Independent tiny-block reference. Python standard library only.

Print expected states for tools/offstack/abap/zcl_llm_offstack.clas.abap.
This fixture tests the existing adjacent-pair RoPE convention, not SmolLM2 parity.
"""

import json
import math


def matrix(rows, cols, seed):
    return [[((row * cols + col + seed) % 11 - 5) * 0.025
             for col in range(cols)] for row in range(rows)]


def project(vector, weights):
    return [sum(x * row[col] for x, row in zip(vector, weights))
            for col in range(len(weights[0]))]


def norm(vector):
    inverse = 1 / math.sqrt(sum(x * x for x in vector) / len(vector) + 1e-5)
    return [x * inverse * (1 + col * 0.05) for col, x in enumerate(vector)]


def rotate(vector, position):
    result = []
    for start in range(0, len(vector), 2):
        x, y = vector[start:start + 2]
        result += [x * math.cos(position) - y * math.sin(position),
                   x * math.sin(position) + y * math.cos(position)]
    return result


def forward(vector, position, cache):
    normalized = norm(vector)
    q = rotate(project(normalized, matrix(4, 4, 1)), position)
    k = rotate(project(normalized, matrix(4, 2, 2)), position)
    v = project(normalized, matrix(4, 2, 3))
    cache.append((k, v))
    attention = []
    for head in range(2):
        scores = [sum(a * b for a, b in zip(q[head * 2:head * 2 + 2], key)) / math.sqrt(2)
                  for key, _ in cache]
        probabilities = [math.exp(score - max(scores)) for score in scores]
        total = sum(probabilities)
        attention += [sum(prob / total * value[col]
                          for prob, (_, value) in zip(probabilities, cache)) for col in range(2)]
    residual = [a + b for a, b in zip(vector, project(attention, matrix(4, 4, 4)))]
    normalized = norm(residual)
    gate = project(normalized, matrix(4, 6, 5))
    up = project(normalized, matrix(4, 6, 6))
    hidden = [g / (1 + math.exp(-g)) * u for g, u in zip(gate, up)]
    return [a + b for a, b in zip(residual, project(hidden, matrix(6, 4, 7)))]


if __name__ == "__main__":
    cache = []
    first = forward([0.2, -0.1, 0.3, 0.4], 0, cache)
    second = forward([0.1, 0.4, -0.2, 0.25], 1, cache)
    print(json.dumps({"first": first, "second": second, "cache_entries": len(cache)}, indent=2))
