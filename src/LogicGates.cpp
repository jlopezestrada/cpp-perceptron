#include "LogicGates.h"

#include <utility>

namespace logic {
Gate::Gate(const char* name, const char* description, Row targets)
    : name(name), description(description), targets(std::move(targets)) {
    model.train(inputs, this->targets, maxEpochs);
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
} // namespace logic
