#ifndef LOGIC_GATES_H
#define LOGIC_GATES_H

#include "Perceptron.h"

#include <vector>

namespace logic {
using Row = std::vector<double>;
using Samples = std::vector<Row>;

inline constexpr double learningRate = 0.001;
inline constexpr int maxEpochs = 25;
inline const Samples inputs{{0, 0}, {0, 1}, {1, 0}, {1, 1}};

struct Gate {
    const char* name;
    const char* description;
    Row targets;
    Perceptron model{2, learningRate};

    Gate(const char* name, const char* description, Row targets);
};

// Train once on each gate's own labels. Inference only reads the models.
struct Gates {
    Gate andGate{"AND", "Both inputs are 1.", {0, 0, 0, 1}};
    Gate orGate{"OR", "At least one input is 1.", {0, 1, 1, 1}};
    Gate nandGate{"NAND", "At least one input is 0.", {1, 1, 1, 0}};
    Gate norGate{"NOR", "Both inputs are 0.", {1, 0, 0, 0}};

    Row hiddenPair(const Row& input) const;
    double predictXor(const Row& input) const;
};

struct XorExperiment {
    Gate single{"XOR", "Exactly one input is 1.", {0, 1, 1, 0}};
    Samples hiddenInputs;
    Perceptron fittedOutput{2, learningRate};

    explicit XorExperiment(const Gates& gates);
};
} // namespace logic

#endif
