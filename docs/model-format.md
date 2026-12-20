# Perceptron model files

The [save and load example](../README.md#save-and-reload-a-model) produces this human-readable model for AND.

```text
cpp-perceptron 1
features 2
learning_rate 0.001
bias -0.002
weights
0.002
0.001
```

Version 1 uses whitespace-separated tokens in a fixed order. Spaces, tabs, LF and CRLF are accepted. A file contains one model.

| Field | Meaning |
| --- | --- |
| `cpp-perceptron 1` | File identifier and exact format version |
| `features` | Positive decimal integer giving the input width |
| `learning_rate` | Positive finite learning rate for continuing training |
| `bias` | Finite scalar added to the weighted inputs |
| `weights` | Exactly one finite number per feature, in input order |

The writer uses a decimal point and `std::numeric_limits<double>::max_digits10` precision. The last digit can matter when a score is close to zero. A score of exactly zero still predicts class 0. Version 1 stores the inference parameters and learning rate. It does not store input samples, feature extraction code, epoch history or the state of a running Pocket search. Use the same input encoding and order when reloading.

## Files and streams

`model.save(path)` creates or replaces a file. `Perceptron::load(path)` returns a new model with no training step. Both operations also work with streams.

```cpp
std::stringstream buffer;
model.save(buffer);
auto copy = Perceptron::load(buffer);
```

Include `<sstream>` for this in-memory example. The caller owns the stream. Loading consumes the entire model, including trailing whitespace. To continue learning, call `copy.train(...)` with new examples and your preferred training mode.

Malformed headers, unsupported versions, missing or surplus weights, non-finite numbers, invalid rates and file I/O failures produce exceptions derived from `std::runtime_error`. A nonzero decimal that underflows to zero is rejected because a lost weight can change a decision at the threshold. Representable subnormal weights and exact zero are valid. The loader checks the declared feature count against the weights it actually reads before constructing a model. See [ModelIO.cpp](../src/ModelIO.cpp) and [the round-trip tests](../tests/SerializationTests.cpp).

## SMS model files

An [SMS classifier](spam.md) associates each weight with a specific text feature. `spam::save(model, stream)` adds a `cpp-sms 1` header and the 30 ordered feature names before a standard `cpp-perceptron 1` model. `spam::load(stream)` checks the version, every feature name, its position and the number of weights. Use this loader for [sms-v1.model](../models/sms-v1.model). A generic numeric model alone cannot identify the meaning of its inputs.
