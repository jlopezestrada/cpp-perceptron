"""Replay the export independently using only Python's standard library."""

import json
import subprocess
import sys


def score(weights, bias, row):
    value = bias
    for weight, bit in zip(weights, row):
        value += weight * bit
    return value


def check_run(records, name, mode, expected_epochs):
    start = next(records)
    assert (start["type"], start["id"], start["mode"]) == ("train", name, mode)
    rows, labels = start["inputs"], start["targets"]
    assert sorted(rows) == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert labels == [a & b if name == "and" else a ^ b for a, b in rows]
    weights, bias = start["weights"], start["bias"]
    assert weights == [0, 0] and bias == 0

    def errors():
        return sum((score(weights, bias, x) > 0) != y for x, y in zip(rows, labels))

    best = (errors(), 0, 0, weights, bias)
    updates = 0
    for epoch in range(1, start["limit"] + 1):
        previous_updates = updates
        for sample, (row, label) in enumerate(zip(rows, labels), 1):
            step = next(records)
            assert (step["type"], step["epoch"], step["sample"]) == ("step", epoch, sample)
            assert (step["input"], step["target"]) == (row, label)
            value = score(weights, bias, row)
            prediction = int(value > 0)
            error = label - prediction
            assert (step["score"], step["prediction"], step["error"]) == (value, prediction, error)
            change = start["rate"] * error
            weights = [w + change * bit for w, bit in zip(weights, row)]
            bias += change
            updates += abs(error)
            assert (step["weights"], step["bias"]) == (weights, bias)
            if errors() < best[0]:
                best = (errors(), epoch, sample, weights, bias)
        if previous_updates == updates:
            break

    finish = next(records)
    assert finish["type"] == "finish" and finish["updates"] == updates
    assert finish["epochs"] == epoch == expected_epochs
    if mode == "standard":
        best = (errors(), epoch, sample, weights, bias)
    assert finish["restored"] is ((weights, bias) != best[3:])
    assert (finish["errors"], finish["selected_epoch"], finish["selected_sample"],
            finish["weights"], finish["bias"]) == best


def main():
    if not __debug__:
        raise RuntimeError("Run replay checks without Python optimization")
    lines = subprocess.check_output([sys.argv[1], "--export"], timeout=15).splitlines()
    records = iter(json.loads(line) for line in lines)
    assert next(records) == {"type": "header", "format": "cpp-perceptron-replay", "version": 1}
    check_run(records, "and", "standard", 6)
    check_run(records, "xor", "pocket", 25)
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        hidden = []
        for name, expected in (("OR", a | b), ("NAND", 1 - (a & b)), ("AND", a ^ b)):
            gate = next(records)
            assert (gate["type"], gate["circuit"], gate["gate"]) == ("gate", "xor", name)
            assert gate["input"] == [a, b]
            assert gate["inputs"] == (hidden if name == "AND" else [a, b])
            value = score(gate["weights"], gate["bias"], gate["inputs"])
            assert value == gate["score"] and int(value > 0) == gate["output"] == expected
            hidden.append(gate["output"])
    assert next(records, None) is None


if __name__ == "__main__":
    main()
