# Can a single perceptron recognize spam?

Start with the three built-in messages. The executable contains the [trained model](../models/sms-v1.model), so it can run offline from any directory. The [build instructions](../README.md#build-and-try-it) cover Linux, macOS and Windows.

```sh
./build/cpp-perceptron --spam
```

On Windows with Visual Studio, use `.\build\Release\cpp-perceptron.exe` in place of `./build/cpp-perceptron`. All options are the same.

## Follow one decision

A message becomes 30 yes/no inputs. The perceptron starts with its bias and adds the weight of each active feature once. A positive total predicts spam. Zero or less predicts ham, the label for ordinary messages.

| Message | Bias | `question` | `free` | `now` | `plans` | Total | Prediction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Are you free for lunch tomorrow? | −3 | 0 | +3 | — | −3 | −3 | ham |
| Are you free now? | −3 | 0 | +3 | +1 | — | +1 | spam |
| Are you free? | −3 | 0 | +3 | — | — | 0 | ham |

A dash means a feature is absent. The question mark is present in all three messages, but the model learned a weight of zero for it. Both `lunch` and `tomorrow` set the same `plans` bit. The model counts that bit once.

The middle prediction is a **false positive**. The word “free” describes availability here, but the model has only one bit for it. Try adding “tonight” and predict which way the score will move. The score is a signed sum in model units. It has no percentage interpretation.

```sh
./build/cpp-perceptron --spam "Are you free tonight?"
./build/cpp-perceptron --spam "Congratulations! You won a free prize. Claim now!"
./build/cpp-perceptron --spam -
```

The last command reads one line from standard input. This avoids putting the message in the command arguments or shell history. The program prints the active features and their weights. It does not send the text anywhere or write the message to a file.

## Train a small model and reload it

The repository includes [ten invented messages](../examples/sms.tsv). Run these commands from the repository root after building.

```sh
./build/cpp-perceptron --spam-train examples/sms.tsv build/toy.model
./build/cpp-perceptron --spam --model build/toy.model "Claim a free gift now!"
./build/cpp-perceptron --spam "Claim a free gift now!"
```

Both models predict spam. The tiny model scores the message **+2** and the bundled model gives it **+6**. Open `build/toy.model` and compare the weight of `free` with the one in `models/sms-v1.model`. The toy model only sees eight training messages. Its two test messages are useful for tracing the code, too few for estimating accuracy.

To use your own data, supply a UTF-8 text file without a header. Write one example per line with the label `ham` or `spam`, one tab and a non-empty message. Each class needs at least two distinct messages. Conflicting labels for the same normalized text cause an error. Choose a separate output path. Training replaces an existing model at that path.

The [SMS file format](model-format.md#sms-model-files) stores ordered feature names and a regular perceptron model. It contains no example messages. The C++ API in [SpamClassifier.h](../include/SpamClassifier.h) supports the same workflow through streams.

## Reproduce the bundled model

The full training data is optional. Download and unpack the [UCI archive](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip) outside the repository. Use its original `SMSSpamCollection` file in the supplied row order. For example, on Linux or macOS you can run the following from the repository root.

```sh
mkdir -p ../sms-data
curl -fL 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip' -o ../sms-data/sms+spam+collection.zip
unzip -o ../sms-data/sms+spam+collection.zip SMSSpamCollection -d ../sms-data
./build/cpp-perceptron --spam-train ../sms-data/SMSSpamCollection build/retrained.model
cmp models/sms-v1.model build/retrained.model
```

On Windows, extract the archive to a sibling folder named `sms-data` and run the following in PowerShell.

```powershell
.\build\Release\cpp-perceptron.exe --spam-train ..\sms-data\SMSSpamCollection build\retrained.model
Compare-Object (Get-Content models\sms-v1.model) (Get-Content build\retrained.model) -SyncWindow 0
```

The comparison should print nothing. The [classifier code](../src/SpamClassifier.cpp) makes the following choices for reproducibility.

1. Lowercase ASCII letters and trim and collapse ASCII whitespace. Remove duplicates after normalization, keeping the first occurrence. This removes 415 of 5,574 rows.
2. Count unique messages separately within each class. Hold out the first, sixth, eleventh and every fifth message thereafter. This gives 4,126 training messages and 1,033 evaluation messages.
3. Turn the text into 30 fixed binary features. The word groups match whole sequences of ASCII letters. Other features look for patterns such as links, currency symbols, runs of digits, punctuation and length. The word lists are hand-written. Training learns the weights and bias.
4. Shuffle the training rows once with `std::mt19937` seeded with 42. Start at zero, use a learning rate of 1 and run Pocket for up to 10 epochs. Pocket checks the training errors after each update and keeps the earliest model with the fewest mistakes. It never uses the held-out rows to select weights.
5. Evaluate the selected model on the held-out messages. The bundled run used 10 epochs and made 958 updates.

## Read the results

| Actual class | Predicted ham | Predicted spam | Total |
| --- | ---: | ---: | ---: |
| Ham | 898 | 6 | 904 |
| Spam | 7 | 122 | 129 |
| Total | 905 | 128 | 1,033 |

An always-ham classifier would get **87.5%** accuracy and catch zero spam messages. The perceptron correctly classified **1,020 of 1,033** messages (98.7%). Of the 128 messages it flagged, 122 were spam (95.3% precision). It caught 122 of 129 spam messages (94.6% recall). The harmonic mean of precision and recall, F1, was 94.9%.

These numbers describe one split of an older English SMS collection. Similar messages can still appear in both sets after exact duplicate removal. New scams, other languages and different class frequencies can change the results. Treat the demo as a way to study a classifier. A false positive could hide a message you wanted to receive.

## Data credit

Almeida, T. & Hidalgo, J. (2011). [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). UCI Machine Learning Repository. [DOI 10.24432/C5CC84](https://doi.org/10.24432/C5CC84). The source data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bundled weights were trained after normalization, deduplication, splitting and binary feature extraction as described above. The raw collection is not distributed with this project.
