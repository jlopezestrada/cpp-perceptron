#ifndef LOGIC_GATES_H
#define LOGIC_GATES_H

#include "Perceptron.h"

#include <array>
#include <cstddef>
#include <functional>
#include <string_view>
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
    Row targets;
    Perceptron model{2, learningRate};
    TrainingResult training;

    explicit Gate(Row targets, const StepObserver& observer = {});
};

struct GateDecision {
    std::string_view gate;
    Row inputs;
    Row weights;
    double bias;
    double score;
    double output;
};

using GateObserver = std::function<void(const GateDecision&)>;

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
    Gate andGate{andTargets};
    Gate orGate{{0, 1, 1, 1}};
    Gate nandGate{{1, 1, 1, 0}};
    Gate norGate{{1, 0, 0, 0}};

    Row hiddenPair(const Row& input, const GateObserver& observer = {}) const;
    double predictXor(const Row& input, const GateObserver& observer = {}) const;
    double predictXnor(const Row& input, const GateObserver& observer = {}) const;
    AdderResult halfAdder(double a, double b, const GateObserver& observer = {}) const;
    FullAdderResult fullAdder(double a, double b, double carryIn, const GateObserver& observer = {}) const;
};

struct XorExperiment {
    Gate single{xorTargets};
    Samples hiddenInputs;
    Perceptron fittedOutput{2, learningRate};

    explicit XorExperiment(const Gates& gates);
};

inline const Samples pocketInputs{{0, 0}, {1, 1}, {0, 1}, {1, 0}};
inline const Row pocketTargets{0, 0, 1, 1};

struct PocketExperiment {
    Perceptron standard{2, learningRate};
    Perceptron pocket{2, learningRate};

    TrainingResult training;

    explicit PocketExperiment(const StepObserver& observer = {});
};

struct BooleanTrial {
    const char* name;
    Row targets;
    Row predictions;
    Row connected;
};

inline constexpr std::size_t booleanFunctionCount = 16;
BooleanTrial runBooleanTrial(std::size_t mask, const Gates& gates);

// Each count is the number of row orders for which a fresh output fits all four rows.
struct FeatureTrial {
    const char* name;
    Row targets;
    std::size_t raw = 0;
    std::size_t hidden = 0;
    std::size_t withA = 0;
};

struct OrderTrial {
    std::array<std::size_t, 4> order;
    std::size_t andEpochs;
    std::size_t standardCorrect;
    std::size_t pocketCorrect;
    bool restored;
};

std::array<FeatureTrial, booleanFunctionCount> compareFeatures(const Gates& gates);
std::vector<OrderTrial> compareOrders();
} // namespace logic

#endif
