#include "LogicGates.h"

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
} // namespace logic
