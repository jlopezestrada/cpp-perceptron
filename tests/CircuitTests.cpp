#include "LogicGates.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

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
              gates.orGate.model.getBias() == orBefore.getBias(),
          "OR changed while learning the output");
    check(gates.nandGate.model.getWeights() == nandBefore.getWeights() &&
              gates.nandGate.model.getBias() == nandBefore.getBias(),
          "NAND changed while learning the output");
}

void checkBooleanSurvey() {
    const logic::Gates gates;
    const std::array<std::string, 16> tables{"0000", "0001", "0010", "0011", "0100", "0101", "0110", "0111",
                                             "1000", "1001", "1010", "1011", "1100", "1101", "1110", "1111"};
    check(logic::booleanFunctionCount == tables.size(), "Wrong number of Boolean functions");
    std::size_t learned = 0;
    for (std::size_t i = 0; i < tables.size(); ++i) {
        const auto trial = logic::runBooleanTrial(i, gates);
        check(trial.targets.size() == 4 && trial.predictions.size() == 4, "Expected four observations");
        for (std::size_t j = 0; j < trial.targets.size(); ++j) {
            check(trial.targets[j] == tables[i][j] - '0', "Truth table generation or ordering changed");
        }
        if (tables[i] == "0110" || tables[i] == "1001") {
            check(trial.targets != trial.predictions, "Unexpected perfect linear separation");
            check(trial.targets == trial.connected, "Connected XOR or XNOR failed");
        } else {
            check(trial.predictions == trial.targets && trial.connected.empty(), "Single gate failed");
            ++learned;
        }
    }
    check(learned == 14, "Expected 14 functions to be linearly separable");
    for (std::size_t i = tables.size(); i > 0; --i) {
        const auto trial = logic::runBooleanTrial(i - 1, gates);
        const auto& output = trial.connected.empty() ? trial.predictions : trial.connected;
        check(output == trial.targets, "A fresh survey is order-dependent");
    }
}

void checkFeatureComparison() {
    const logic::Gates gates;
    const auto orBefore = gates.orGate.model;
    const auto nandBefore = gates.nandGate.model;
    const auto trials = logic::compareFeatures(gates);
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const auto& trial = trials[i];
        check(trial.targets == logic::runBooleanTrial(i, gates).targets, "Feature target order");
        const bool sameMiddle = trial.targets[1] == trial.targets[2];
        check(trial.raw == (i == 6 || i == 9 ? 0U : 24U), "Raw linear fits");
        check(trial.hidden == (sameMiddle ? 24U : 0U), "OR/NAND cannot distinguish 01 and 10");
        check(trial.withA == 24, "Direct A connection must solve every function");
    }
    check(gates.orGate.model.getWeights() == orBefore.getWeights() &&
              gates.orGate.model.getBias() == orBefore.getBias() &&
              gates.nandGate.model.getWeights() == nandBefore.getWeights() &&
              gates.nandGate.model.getBias() == nandBefore.getBias(),
          "Hidden models were retrained");
}

void checkOrderComparison() {
    const auto trials = logic::compareOrders();
    std::set<std::array<std::size_t, 4>> seen;
    std::size_t improved = 0;
    std::size_t restored = 0;
    std::array<std::size_t, 3> passes{};
    for (const auto& trial : trials) {
        auto order = trial.order;
        std::sort(order.begin(), order.end());
        check(order == std::array<std::size_t, 4>{0, 1, 2, 3} && seen.insert(trial.order).second,
              "Row permutation");
        check(trial.standardCorrect == 2 && (trial.pocketCorrect == 2 || trial.pocketCorrect == 3),
              "XOR order accuracy");
        improved += trial.pocketCorrect == 3;
        restored += trial.restored;
        ++passes.at(trial.andEpochs - 5);
    }
    check(seen.size() == 24 && improved == 6 && restored == 18, "Order survey results");
    check(passes == std::array<std::size_t, 3>{4, 16, 4}, "AND epoch histogram");
}

void checkInference() {
    const logic::Gates gates;
    std::vector<logic::GateDecision> events;
    const auto record = [&](const logic::GateDecision& gate) { events.push_back(gate); };
    for (const auto& row : logic::inputs) {
        events.clear();
        const auto result = gates.predictXor(row, record);
        check(events.size() == 3 && events[0].gate == "OR" && events[1].gate == "NAND" &&
                  events[2].gate == "AND",
              "Wrong gate order");
        check(events[0].inputs == row && events[1].inputs == row &&
                  events[2].inputs == logic::Row{events[0].output, events[1].output},
              "Wrong signal path");
        for (const auto& event : events) {
            const auto score = event.bias + event.weights.at(0) * event.inputs.at(0) +
                               event.weights.at(1) * event.inputs.at(1);
            check(event.score == score && event.output == (score > 0 ? 1.0 : 0.0), "Gate calculation");
        }
        check(events.back().output == result && result == gates.predictXor(row), "Trace changed output");
        if (row == logic::Row{1, 1}) {
            check(events[1].score == 0 && events[2].score == 0, "Two exact zeros for 11");
        }
    }
    events.clear();
    const auto sum = gates.fullAdder(1, 0, 1, record);
    check(events.size() == 9 && events.back().output == sum.carryOut, "Missing full adder stage");
}

template <class Action> void reject(Action action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected a nonbinary circuit input to fail");
}

void checkBits() {
    const logic::Gates gates;
    for (double bit : {-1.0, 0.5, 2.0, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        reject([&] { gates.halfAdder(bit, 0); });
        reject([&] { gates.fullAdder(1, bit, 0); });
        reject([&] { gates.fullAdder(1, 1, bit); });
        reject([&] { gates.predictXor({bit, 0}); });
        reject([&] { gates.predictXnor({0, bit}); });
    }
    check(gates.orGate.model.predict({0.5, 0}) == 1, "General models accept real features");
}

void checkAdders() {
    const logic::Gates gates;
    const auto binary = [](double x) { return x == 0 || x == 1; };
    for (int a : {0, 1}) {
        for (int b : {0, 1}) {
            const auto half = gates.halfAdder(a, b);
            const int expectedCarry = (a + b) / 2;
            check(half.sum == (a + b) % 2 && half.carry == expectedCarry, "Half adder bits");
            check(a + b == half.sum + 2 * half.carry, "Half adder value");
            const auto swapped = gates.halfAdder(b, a);
            check(half.sum == swapped.sum && half.carry == swapped.carry, "Half adder symmetry");
            for (int carryIn : {0, 1}) {
                const auto full = gates.fullAdder(a, b, carryIn);
                check(binary(full.sum) && binary(full.carryOut), "Non-binary full adder result");
                check(a + b + carryIn == full.sum + 2 * full.carryOut, "Full adder value");
                check(full.partialSum == half.sum && full.firstCarry == half.carry, "First adder stage");
                const int expectedSecondCarry = ((a + b) % 2 + carryIn) / 2;
                check(full.secondCarry == expectedSecondCarry, "Second adder stage");
                if (carryIn == 0) {
                    check(full.sum == half.sum && full.carryOut == half.carry, "No carry-in");
                }
            }
        }
    }
    check(gates.halfAdder(1, 1).carry == 1 && gates.halfAdder(0, 0).carry == 0 &&
              gates.halfAdder(1, 1).carry == 1,
          "Carry should not persist between calls");
}
} // namespace

int main() {
    try {
        checkXor();
        checkBooleanSurvey();
        checkAdders();
        checkBits();
        checkFeatureComparison();
        checkOrderComparison();
        checkInference();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
