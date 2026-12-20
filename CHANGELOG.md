# Release notes

## v1.0.0 · 20 December 2026

This first stable release follows a perceptron from its first AND update to connected logic gates, binary addition and an offline English SMS classifier.

### Experiments to try

- Run `--explain xor 11` to watch two neurons score exactly zero. Inspect XNOR, a half adder or a full adder with the same command.
- Run `--features` to compare three input representations across 16 Boolean functions and 24 row orders. A direct connection recovers information lost in the hidden layer.
- Run `--orders` to explore how sample order changes AND convergence and XOR accuracy. Use `--pocket` to see the winning step and returned parameters.
- Run `--export` to reproduce the [versioned replay](examples/replay-v1.jsonl) for AND, Pocket and connected XOR. The [reader guide](docs/replay.md) explains how to replay all 141 records.
- Run `--spam` for offline predictions and `--spam-train` to train, evaluate and save a classifier. See the [data credit and evaluation](docs/spam.md).

### C++ integration

- Link `perceptron` or `logic_gates` from a parent CMake project. Both require C++17 and can build without the demo, plots, training data or SMS model.
- `TrainingResult::finish` identifies the selected state. Gate observers expose each weighted decision without parsing console output.
- Circuit functions reject nonbinary inputs. The XOR renderer validates its feature mapping and model loading rejects nonzero numbers that underflow to zero.
- Projects using the plotting API should link `perceptron_plots`. Existing version 1 perceptron and SMS model files remain supported.

### Verification

The full release check covers GCC, Clang, Apple Clang and MSVC, plus LLVM formatting and static analysis. Routine hosted CI is manual. [Build and test locally](README.md#build-and-try-it) or [run a hosted check](CONTRIBUTING.md#run-hosted-checks-manually).
