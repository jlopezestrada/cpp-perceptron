#include "LogicGates.h"

#include <array>
#include <utility>

namespace logic {
Gate::Gate(const char* name, const char* description, Row targets, const StepObserver& observer)
    : name(name), description(description), targets(std::move(targets)) {
    training = model.train(inputs, this->targets, maxEpochs, TrainingMode::Standard, observer);
}

Row Gates::hiddenPair(const Row& input) const {
    return {orGate.model.predict(input), nandGate.model.predict(input)};
}

double Gates::predictXor(const Row& input) const {
    return andGate.model.predict(hiddenPair(input));
}

double Gates::predictXnor(const Row& input) const {
    return nandGate.model.predict(hiddenPair(input));
}

AdderResult Gates::halfAdder(double a, double b) const {
    // The XOR circuit feeds hidden features to AND. Carry uses the original bits.
    const Row input{a, b};
    return {predictXor(input), andGate.model.predict(input)};
}

FullAdderResult Gates::fullAdder(double a, double b, double carryIn) const {
    const auto first = halfAdder(a, b);
    const auto second = halfAdder(first.sum, carryIn);
    const double carryOut = orGate.model.predict({first.carry, second.carry});
    return {second.sum, carryOut, first.sum, first.carry, second.carry};
}

XorExperiment::XorExperiment(const Gates& gates) {
    // There are four observations, even though 01 and 10 share a hidden point.
    for (const auto& input : inputs) {
        hiddenInputs.push_back(gates.hiddenPair(input));
    }
    fittedOutput.train(hiddenInputs, single.targets, maxEpochs);
}

PocketExperiment::PocketExperiment() {
    // In this order the best state occurs inside an epoch, after seeing 01.
    const Samples ordered{{0, 0}, {1, 1}, {0, 1}, {1, 0}};
    const Row targets{0, 0, 1, 1};
    standard.train(ordered, targets, maxEpochs);
    pocket.train(ordered, targets, maxEpochs, TrainingMode::Pocket);
}

BooleanTrial runBooleanTrial(std::size_t mask, const Gates& gates) {
    constexpr std::array<const char*, booleanFunctionCount> names{
        "False", "AND", "A AND NOT B", "A", "NOT A AND B", "B", "XOR", "OR",
        "NOR", "XNOR", "NOT B", "B implies A", "NOT A", "A implies B", "NAND", "True"
    };
    BooleanTrial trial{names.at(mask), {}, {}, {}};
    // The most significant bit labels 00, then 01, 10 and 11.
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto shift = inputs.size() - i - 1;
        trial.targets.push_back(static_cast<double>((mask >> shift) & 1U));
    }
    Perceptron single(2, learningRate);
    single.train(inputs, trial.targets, maxEpochs);
    for (const auto& input : inputs) {
        trial.predictions.push_back(single.predict(input));
        if (mask == 0b0110) {
            trial.connected.push_back(gates.predictXor(input));
        } else if (mask == 0b1001) {
            trial.connected.push_back(gates.predictXnor(input));
        }
    }
    return trial;
}
} // namespace logic
