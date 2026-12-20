#include "LogicGates.h"

#include <cstddef>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void checkXor() {
    const logic::Gates gates;
    const auto orBefore = gates.orGate.model;
    const auto nandBefore = gates.nandGate.model;
    const logic::XorExperiment demo(gates);
    const logic::Samples expectedHidden{{0, 1}, {1, 1}, {1, 1}, {1, 0}};
    const logic::Row expectedXor{0, 1, 1, 0};
    const logic::Row expectedSingle{1, 1, 0, 0};
    check(demo.hiddenInputs == expectedHidden, "Unexpected hidden feature mapping");
    check(demo.single.targets == expectedXor, "Wrong targets for XOR");
    check(Perceptron(2, 1.0).predict({1, 0}) == 0, "A zero score must predict zero");
    for (auto i : {3U, 1U, 0U, 2U, 3U}) {
        const auto& input = logic::inputs[i];
        check(demo.single.model.predict(input) == expectedSingle[i], "Single XOR trial changed");
        check(gates.predictXor(input) == expectedXor[i], "XOR circuit failed");
        check(demo.fittedOutput.predict(expectedHidden[i]) == expectedXor[i], "Fitted output failed");
    }
    check(gates.orGate.model.getWeights() == orBefore.getWeights() &&
              gates.orGate.model.getBias() == orBefore.getBias(), "OR changed while learning the output");
    check(gates.nandGate.model.getWeights() == nandBefore.getWeights() &&
              gates.nandGate.model.getBias() == nandBefore.getBias(), "NAND changed while learning the output");
}
} // namespace

int main() {
    try {
        checkXor();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
