#ifndef LOGIC_GATES_H
#define LOGIC_GATES_H

#include "Perceptron.h"

#include <cstddef>
#include <vector>

namespace logic {
using Row = std::vector<double>;
using Samples = std::vector<Row>;

inline constexpr double learningRate = 0.001;
inline constexpr int maxEpochs = 25;
inline const Samples inputs{{0, 0}, {0, 1}, {1, 0}, {1, 1}};

inline const Row andTargets{0, 0, 0, 1};
inline const Row xorTargets{0, 1, 1, 0};

struct Gate {
    const char* name;
    const char* description;
    Row targets;
    Perceptron model{2, learningRate};

    TrainingResult training;

    Gate(const char* name, const char* description, Row targets, const StepObserver& observer = {});
};

struct AdderResult {
    double sum;
    double carry;
};

struct FullAdderResult {
    double sum;
    double carryOut;
    double partialSum;
    double firstCarry;
    double secondCarry;
};

// Train once on each gate's own labels. Inference only reads the models.
struct Gates {
    Gate andGate{"AND", "Both inputs are 1.", andTargets};
    Gate orGate{"OR", "At least one input is 1.", {0, 1, 1, 1}};
    Gate nandGate{"NAND", "At least one input is 0.", {1, 1, 1, 0}};
    Gate norGate{"NOR", "Both inputs are 0.", {1, 0, 0, 0}};

    Row hiddenPair(const Row& input) const;
    double predictXor(const Row& input) const;
    double predictXnor(const Row& input) const;
    AdderResult halfAdder(double a, double b) const;
    FullAdderResult fullAdder(double a, double b, double carryIn) const;
};

struct XorExperiment {
    Gate single{"XOR", "Exactly one input is 1.", xorTargets};
    Samples hiddenInputs;
    Perceptron fittedOutput{2, learningRate};

    explicit XorExperiment(const Gates& gates);
};

struct PocketExperiment {
    Perceptron standard{2, learningRate};
    Perceptron pocket{2, learningRate};

    PocketExperiment();
};

struct BooleanTrial {
    const char* name;
    Row targets;
    Row predictions;
    Row connected;
};

inline constexpr std::size_t booleanFunctionCount = 16;
BooleanTrial runBooleanTrial(std::size_t mask, const Gates& gates);
} // namespace logic

#endif
