![GitHub last commit](https://img.shields.io/github/last-commit/jlopezestrada/cpp-perceptron)
![GitHub issues](https://img.shields.io/github/issues/jlopezestrada/cpp-perceptron)
[Manual CI](https://github.com/jlopezestrada/cpp-perceptron/actions/workflows/ci.yml) · [Release notes](CHANGELOG.md) · [Replay data](docs/replay.md)

# C++ Perceptron

Can three perceptrons solve a problem that one cannot? Train them on logic gates, follow each weight update and see what changes when one neuron's output becomes another neuron's input.

![A single perceptron gets two XOR rows wrong. After OR and NAND, the two positive inputs share a point and AND separates all four observations.](docs/xor.svg)

Start with input **10**. The first neuron answers “Is either bit on?” with 1. The second answers “Is at least one bit off?” with 1. AND receives **11** and returns 1. Now try **01**. It reaches the same hidden point. The labels beside the markers in both plots identify the *original* inputs.

## Build and try it

You need a C++17 compiler and CMake. The examples use only the C++ standard library. If Python 3.8+ is available, CTest also checks the replay with an independent reader. The commands below assume CMake 3.20 or newer for `ctest --test-dir`.

### Linux and macOS

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/cpp-perceptron
ctest --test-dir build --output-on-failure
```

### Windows with Visual Studio and PowerShell

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
.\build\Release\cpp-perceptron.exe
ctest --test-dir build -C Release --output-on-failure
```

## Experiments

Choose an experiment with a command-line option. For example, `./build/cpp-perceptron --trace` prints the AND training sequence.

| Run | What to look for |
| --- | --- |
| No arguments | AND, OR, NAND and NOR learn their truth tables. Compare three ways to predict XOR on the same four inputs. |
| `--trace` | Watch AND make ten updates. Its first mistake-free pass is epoch six. |
| `--pocket` | Reorder the XOR samples and keep the best weights seen during training. A 3/4 solution disappears before the epoch ends. |
| `--graphs` | Inspect each gate, then compare the A/B plane with the OR/NAND plane. `!` marks an error. `*` marks a cell with multiple observations. |
| `--svg` | Write just the comparison SVG to standard output. |
| `--survey` | Train a fresh model on each of the 16 two-input truth tables. Compare XOR and XNOR with their connected solutions. |
| `--features` | Compare all 16 functions with three choices of input features across all 24 row orders. |
| `--orders` | See which training orders help Pocket and how fast AND converges. |
| `--explain xor 11` | Inspect the weighted sum and decision at each gate. Also try `xnor 01`, `half-adder 11` or `full-adder 101`. |
| `--export` | Write the [version 1 replay](docs/replay.md) as JSON Lines on standard output. |
| `--half-adder` | Add two bits and check the sum and carry for every pair. |
| `--full-adder` | Pass a carry-in to a second half adder and trace a worked example. |
| `--spam` | Compare three English SMS messages and see each feature's contribution to the score. |
| `--spam "your message"` | Classify a message offline. Use `--spam -` to read one line from standard input. |
| `--spam-train DATA MODEL` | Train on a labeled file, evaluate on unseen messages and save a model for `--spam --model MODEL`. |
| `--help` | List the available options. |

### Follow one update

All weights and the bias start at zero. The first AND pass reaches input `11` with a score of zero. The threshold is strictly positive, so the prediction is 0. The target is 1 and the error is `1 - 0 = 1`. At learning rate 0.001, both weights and the bias increase to 0.001.

The next sample is `00`. Its score is now 0.001 because of the bias. Only the bias changes on this mistake. Can you predict the new score for `01` before reading the next trace row?

### Compare the three XOR runs

| A B | Target | Single | OR | NAND | Connected AND | Fitted output |
| --- | --- | --- | --- | --- | --- | --- |
| 00 | 0 | 1 | 0 | 1 | 0 | 0 |
| 01 | 1 | 1 | 1 | 1 | 1 | 1 |
| 10 | 1 | 0 | 1 | 1 | 1 | 1 |
| 11 | 0 | 0 | 1 | 0 | 0 | 0 |

1. **Single** trains directly on A and B. After 25 passes in this order it gets 2/4. The [geometric proof](docs/perceptron-technical-details.md#linear-separability) explains why more passes cannot produce 4/4.
2. **Connected** trains OR, NAND and AND individually on their own truth tables. The wiring sends OR and NAND outputs into AND.
3. **Fitted** freezes OR and NAND and trains a fresh output neuron on the four hidden pairs and XOR targets. Both connected versions get 4/4.

We supply the hidden gate labels and choose the connections. The experiment demonstrates how features change separability. It does not use backpropagation to discover hidden features from XOR labels alone.

### Follow a prediction

Try `--explain xor 11`. Which neurons land exactly on their threshold?

| Gate | Input | Bias + weighted inputs | Output |
| --- | --- | --- | --- |
| OR | 11 | 0 + 0.001 + 0.001 = 0.002 | 1 |
| NAND | 11 | 0.003 − 0.002 − 0.001 = 0 | 0 |
| AND | 10 | −0.002 + 0.002 + 0 = 0 | 0 |

Both NAND and AND score exactly zero, so both output 0. Try changing the input to `10` and follow the same three calculations.

### What gets lost in a hidden layer?

Run `--features`. Each experiment freezes the hidden gates and trains a new output neuron for each truth table. A solution must get all four rows right. All 24 training orders give the same three counts.

| Features available to the output | Functions solved | Can copy A? | Can solve XOR? |
| --- | ---: | --- | --- |
| A, B | 14/16 | Yes | No |
| OR, NAND | 8/16 | No | Yes |
| A, OR, NAND | 16/16 | Yes | Yes |

Try copying A. Inputs `01` and `10` need different answers. After OR and NAND, both look like `11`. No output weights can recover the difference. A direct connection from A makes the two rows `011` and `111`. [See the four transformed points](docs/perceptron-technical-details.md#why-a-direct-connection-helps) and why they support every labeling.

### What changes with training order?

`--orders` tries all permutations of the same four rows. AND needs 5 to 7 passes. On XOR, standard training ends at 2/4 every time. Pocket reaches 3/4 in six orders. In 18 orders it restores different parameters, sometimes with the same accuracy.

For the `--pocket` example, the last online step scores 2/4. The state saved at epoch 2, sample 3 scores 3/4. Apply the [finish record](docs/replay.md) to see the model that training returns.

### Add bits with the same gates

With two binary inputs, the truth table has four rows. Each row has two possible targets, so there are 16 functions to try. Run `--survey` to see which 14 a single perceptron learns. The same hidden OR and NAND features solve both exceptions. The final gate is AND for XOR and NAND for XNOR.

Run `--half-adder` and find `A=1, B=1`. The connected XOR predicts the sum bit **0**. An AND neuron sees the original inputs and predicts the carry **1**. Read the output as carry followed by sum, giving binary **10**.

Run `--full-adder` with the worked example `A=1, B=0, carry-in=1`. The first half adder gives sum 1 and carry 0. The second adds the carry-in to that sum, giving sum 0 and carry 1. OR combines the two carries, giving binary **10** again. The same trained models handle all eight triples.

## Classify a text message

The gates use two input bits. What happens when we give one perceptron 30 bits describing a message?

```sh
./build/cpp-perceptron --spam
./build/cpp-perceptron --spam "Are you free now?"
./build/cpp-perceptron --spam "Are you free for lunch tomorrow?"
```

The first question gets flagged as spam. The bias is −3, `free` contributes +3 and `now` adds +1. The second question drops `now` and adds the `plans` feature, worth −3. The prediction changes to **ham** (an ordinary message). This false positive shows how easily a short question can lose context.

The [bundled model](models/sms-v1.model) runs offline. It learned from the [UCI SMS Spam Collection](https://doi.org/10.24432/C5CC84) by Almeida and Hidalgo. The [SMS walkthrough](docs/spam.md) shows how to train a model with ten original examples, reproduce the full evaluation and interpret the mistakes.

## Save and reload a model

Use the same feature order when predicting with a saved model. This example learns AND and restores it directly from disk.

```cpp
#include "Perceptron.h"
#include <iostream>

int main() {
    Perceptron gate(2, 0.001);
    gate.train({{0, 0}, {0, 1}, {1, 0}, {1, 1}}, {0, 0, 0, 1}, 25);
    gate.save("and.model");

    auto loaded = Perceptron::load("and.model");
    std::cout << loaded.predict({1, 1}) << '\n'; // 1
}
```

Both methods also accept streams. See the [versioned text format](docs/model-format.md) for a complete file and details about validation.

## Reproduce the figure

From the repository root, regenerate the example after a deliberate change to the diagram or training settings.

```sh
./build/cpp-perceptron --svg > docs/xor.svg
```

On Windows, use `cmd /c "build\Release\cpp-perceptron.exe --svg > docs\xor.svg"` to preserve the output encoding. The CLI test checks the committed example against a fresh run.

## Reuse the C++ core

A parent CMake project can add a checkout as a subdirectory. Link `perceptron` for scoring, training and model files, or `logic_gates` for the circuits and experiments. Both propagate the C++17 requirement. The default subproject build needs no CLI, plotting code, SMS assets or test programs.

```cmake
add_subdirectory(cpp-perceptron)
add_executable(my_demo main.cpp)
target_link_libraries(my_demo PRIVATE logic_gates)
```

For a standalone library build, configure with `-DPERCEPTRON_BUILD_DEMO=OFF -DBUILD_TESTING=OFF`. The plotting API lives in `perceptron_plots` when the demo or tests are enabled. See the [consumer example](tests/consumer/main.cpp).

## Read the code

- [Perceptron](src/Perceptron.cpp) implements scoring, updates, early stopping, tracing and Pocket.
- [Model I/O](src/ModelIO.cpp) reads and writes the learned parameters.
- [SMS classifier](src/SpamClassifier.cpp) turns text into features and evaluates a trained perceptron.
- [Logic gates](src/LogicGates.cpp) shows how the models connect. [Circuit tests](tests/CircuitTests.cpp) check the results.
- [Technical details](docs/perceptron-technical-details.md) explains the math and [historical background](docs/perceptron-history.md) gives context.

## Contributing

Run the tests and the [formatting and static analysis checks](CONTRIBUTING.md) before submitting code.

[MIT license](LICENSE)
