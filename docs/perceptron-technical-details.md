# Technical Details of the Perceptron

This repository implements a binary perceptron. The model receives a fixed-size vector of numeric inputs and predicts one of two labels: `0` or `1`.

## Model

For an input vector `x`, weights `w`, and bias `b`, the perceptron computes a weighted sum:

```text
z = b + w0*x0 + w1*x1 + ... + wn*xn
```

The activation function converts that weighted sum into a binary prediction:

```text
prediction = 1 when z > 0
prediction = 0 when z <= 0
```

The bias shifts the decision boundary. Without a bias term, every boundary must pass through the origin, which is too restrictive for many simple classification tasks.

## Training Rule

Training visits the labeled examples in order until a pass makes no mistakes or the epoch budget runs out. For each example, the model predicts a label and compares it with the target label:

```text
error = target - prediction
```

When the prediction is wrong, the weights and bias are updated:

```text
wi = wi + learning_rate * error * xi
b  = b  + learning_rate * error
```

With zero initialization, a fixed example order and a constant positive learning rate, scaling the rate scales all the weights and the bias together in exact arithmetic. The sign of the score and the number of updates stay the same. In floating-point arithmetic, rounding near a score of zero can affect the decision.

### Observe a pass

Run `cpp-perceptron --trace` to see every AND example. On the first visit to `11`, the score is zero. The strict threshold predicts 0, so the error is +1. With rate 0.001 the two weights and the bias each increase from 0 to 0.001. The next input is `00`, which scores 0.001. The prediction is 1 and the target is 0, so only the bias changes, back to zero.

`train()` returns a `TrainingResult` with `mistakesPerEpoch`, `updates()`, `epochsRun()` and `converged()`. The optional observer receives a snapshot for each example, including correct predictions. The model stores no trace. Mistakes count decisions made while the parameters change. To measure final accuracy, evaluate the entire data set again without updating it.

### Remember the best state with Pocket

The default training mode keeps the last parameters. `TrainingMode::Pocket` counts errors on the whole training set at the start and after each update. It replaces the saved parameters only on a strict improvement, keeping the earliest state on ties. The online updates and stopping criterion are unchanged. The saved model is restored when training finishes. `TrainingResult::finish` contains the returned weights, bias, error count and position. The one-based epoch and sample identify the winning Pocket step. Both are zero when the initial state wins. In standard training they identify the last visited example. `restored` records whether selection changed the final online parameters. The observer still receives one event per example.

Run `cpp-perceptron --pocket`. With sample order `00, 11, 01, 10`, the XOR model briefly scores 3/4 after `01` in the second epoch. The next update loses that solution. Ordinary training finishes with 2/4 after 25 passes, while Pocket keeps 3/4. Checking only at epoch boundaries would miss it. Pocket costs an extra evaluation of every example after each update and still uses a single linear decision boundary.

### Invalid data and arithmetic overflow

The constructor, training and prediction reject invalid arguments with `std::invalid_argument`. Training checks the entire data set before the first update, including dimensions, finite inputs and binary labels.

A finite input can still cause overflow when multiplied by a weight or learning rate. Scoring and training throw `std::overflow_error` if an intermediate result is non-finite. Each update is prepared in temporary storage. The weights and bias change together only after the whole candidate passes the arithmetic checks, including any Pocket evaluation. Earlier successful updates remain in the model. The failed example produces no trace event.

## Decision Boundary

For two input features, the perceptron's decision boundary is a line:

```text
w0*x + w1*y + b = 0
```

Points on one side of the line predict class `1`; points on the other side predict class `0`. The ASCII decision-boundary visualizer in this repository samples a two-dimensional grid and marks the learned regions, boundary, and training examples.

For more than two input features, the same equation describes a hyperplane instead of a line.

## Linear Separability

A single perceptron can learn a binary classification problem only when the classes are linearly separable. That means one line, plane, or hyperplane can separate all examples of class `0` from all examples of class `1`.

The logic gates `AND`, `OR`, `NAND`, and `NOR` are linearly separable. A single perceptron can learn them from the four binary input combinations.

The `XOR` gate is not linearly separable:

| x0 | x1 | XOR |
|----|----|-----|
| 0  | 0  | 0   |
| 0  | 1  | 1   |
| 1  | 0  | 1   |
| 1  | 1  | 0   |

The positive examples `(0, 1)` and `(1, 0)` lie on one diagonal of the unit square. The negative examples `(0, 0)` and `(1, 1)` lie on the other diagonal. Any line that tries to separate one diagonal from the other fails because the two class regions cross in the middle.

The same conclusion can be written as a contradiction. A single perceptron that learns XOR would need these four conditions:

```text
b <= 0              for input (0, 0) -> 0
b + w0 > 0          for input (1, 0) -> 1
b + w1 > 0          for input (0, 1) -> 1
b + w0 + w1 <= 0    for input (1, 1) -> 0
```

Adding the two positive conditions gives:

```text
2b + w0 + w1 > 0
```

Adding the two negative conditions gives:

```text
2b + w0 + w1 <= 0
```

Both cannot be true at the same time, so one perceptron cannot represent XOR.

## From two inputs to two hidden features

The circuit in [LogicGates.cpp](../src/LogicGates.cpp) trains three gates on their own labels. It evaluates `AND(OR(A, B), NAND(A, B))` using the three learned models. Look at `01` and `10`. In the first plane they occupy opposite corners. Both become `11` in the second plane. The negatives become `01` and `10`.

![The red rings mark two single-unit mistakes. The hidden OR and NAND activations let AND classify all four inputs correctly.](xor.svg)

The annotation `01 + 10` identifies the two original samples at a shared point. It denotes two observations, not arithmetic. The AND neuron in this run has weights `(0.002, 0.001)` and bias `-0.002`. At hidden point `10` its score is exactly zero and the result is 0. At `11` the score is 0.001 and the result is 1.

A separate run fits a new output neuron on the hidden pairs. Keep all four rows, including the duplicate positive point. We supervise the hidden gates separately and then freeze them. This is a different training problem from jointly optimizing every layer using only the final labels.

### Why a direct connection helps

`--features` compares three representations. For each of 16 functions and 24 row orders, a fresh output neuron runs with the same rate and epoch budget. The hidden OR and NAND models stay fixed. The 1,152 fits test the returned parameters on the original four observations.

| Input | OR, NAND | A, OR, NAND |
| --- | --- | --- |
| 00 | 01 | 001 |
| 01 | 11 | 011 |
| 10 | 11 | 111 |
| 11 | 10 | 110 |

Only eight truth tables assign the same label to the middle rows. Those eight can use the three distinct hidden points, which form a triangle. Every way of labeling those three vertices admits a linear threshold.

With the direct connection from A, each move down the last column changes a different coordinate. To see why all 16 functions work, choose target scores `s0, s1, s2, s3` of −1 or +1 for the four rows. From `001` to `011` the OR bit turns on, so set its weight to `s1 − s0`. Next A turns on, so give A the weight `s2 − s1`. Finally NAND turns off, so its weight is `s2 − s3`. Choose the bias so the first row scores `s0`. Each row then has the requested score. The trained weights can differ from this constructive solution.

### Inspect a circuit

Pass an optional `logic::GateObserver` to the circuit functions to receive each gate name, input, weights, bias, raw score and output in evaluation order. The CLI uses these same records for `--explain`. XOR visits OR, NAND and AND. A full adder visits four gates in each half adder and one final OR. Circuit inputs must be binary. General `Perceptron` models still accept finite real inputs.

## Plotting a trained model

For two inputs, `DecisionBoundaryVisualizer::render` draws the terminal grid. It marks the sample's actual prediction error before rounding coordinates to a cell. An error takes precedence when markers overlap. With zero weights the bias gives a constant prediction and there is no separating line.

```cpp
DecisionBoundaryVisualizer visualizer;
visualizer.renderSvg({model, samples, labels}, output);
```

`output` can be any `std::ostream`. The SVG renderer clips the positive region to the viewport using the scores at its corners. This handles vertical lines without dividing by the second weight. `renderXorSvg` takes both planes and preserves the original sample identities. It requires the complete XOR table, each input once, and the corresponding OR and NAND outputs in the same order.
