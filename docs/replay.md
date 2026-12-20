# Replaying training and predictions

A simulator can start with the [reference recording](../examples/replay-v1.jsonl). To produce it again from a Release build, run the following command at the repository root.

```sh
./build/cpp-perceptron --export > examples/replay-v1.jsonl
```

In Windows PowerShell, run `cmd /c "build\Release\cpp-perceptron.exe --export > examples\replay-v1.jsonl"` so the shell preserves the encoding.

The recording is UTF-8 JSON Lines. Each line contains a complete object. Read records in file order. Numeric input and parameter arrays follow the same feature order. Scores use double precision. Compute the bias first, add weighted inputs from left to right and predict 1 only when the score is strictly positive.

## Version 1

| Record | Meaning |
| --- | --- |
| `header` | Require `format` equal to `cpp-perceptron-replay` and `version` equal to 1. Reject unknown versions. |
| `train` | Start a new run with `id`, `mode`, learning `rate`, epoch `limit`, initial `weights` and `bias`, ordered `inputs` and `targets`. |
| `step` | Visit the one-based `epoch` and `sample`. The `input`, `target`, `score`, `prediction` and signed `error` describe the decision before the update. Apply `weights` and `bias` as the complete state after it. Correct examples are included. |
| `finish` | Apply the returned `weights` and `bias` even if the last sample showed other values. Read `errors` on the whole training set, `epochs`, `updates`, `selected_epoch` and `selected_sample`. The flag `restored` says whether selection changed the last online parameters. |
| `gate` | One inference operation. `circuit` and `input` identify the original prediction. `gate`, `inputs`, `weights`, `bias`, `score` and `output` describe this neuron. |

For a Pocket run, selection coordinates identify the earliest winning state. Two zeros mean the initial parameters won. For a standard run, they point to the last sample. A finish is a separate record and never counts as another sample or weight update.

## Three checks for a new reader

1. **AND** visits 24 samples in six passes and makes ten updates. Its returned weights are `[0.002, 0.001]` and the bias is `-0.002`. All four predictions are correct.
2. **XOR with Pocket** visits 100 samples. Preserve the last online decision for comparison, then apply the finish. The chosen state comes from epoch 2, sample 3. It has weights `[-0.001, 0.001]`, bias 0 and one error. The last online state has two errors.
3. **Connected XOR** contains four groups of three gates in input order `00, 01, 10, 11`. For each group, OR and NAND receive the original input. AND receives their outputs. The four final answers are `0, 1, 1, 0`.

[The independent Python test](../tests/check_replay.py) checks every score, update, selection and connection against these rules. The [C++ writer](../src/Replay.cpp) uses the real event callbacks. For saving a trained model without a recording, see [model files](model-format.md).
