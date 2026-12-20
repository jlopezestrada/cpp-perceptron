#include "LogicGates.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace logic {
namespace {
void requireBit(double value) {
    if (value != 0 && value != 1) {
        throw std::invalid_argument("Circuit inputs must be 0 or 1");
    }
}

double fire(const Gate& gate, std::string_view name, const Row& input, const GateObserver& observer) {
    const auto& model = gate.model;
    const auto decision = model.evaluate(input);
    if (observer) {
        observer({name, input, model.getWeights(), model.getBias(), decision.score, decision.prediction});
    }
    return decision.prediction;
}

using Order = std::array<std::size_t, 4>;
constexpr Order naturalOrder{0, 1, 2, 3};

template <typename Rows> Rows permute(const Rows& rows, const Order& order) {
    return {rows[order[0]], rows[order[1]], rows[order[2]], rows[order[3]]};
}
} // namespace

Gate::Gate(Row labels, const StepObserver& observer) : targets(std::move(labels)) {
    training = model.train(inputs, targets, maxEpochs, TrainingMode::Standard, observer);
}

Row Gates::hiddenPair(const Row& input, const GateObserver& observer) const {
    for (double bit : input) {
        requireBit(bit);
    }
    return {fire(orGate, "OR", input, observer), fire(nandGate, "NAND", input, observer)};
}

double Gates::predictXor(const Row& input, const GateObserver& observer) const {
    return fire(andGate, "AND", hiddenPair(input, observer), observer);
}

double Gates::predictXnor(const Row& input, const GateObserver& observer) const {
    return fire(nandGate, "NAND", hiddenPair(input, observer), observer);
}

AdderResult Gates::halfAdder(double a, double b, const GateObserver& observer) const {
    const Row input{a, b};
    return {predictXor(input, observer), fire(andGate, "AND", input, observer)};
}

FullAdderResult Gates::fullAdder(double a, double b, double carryIn, const GateObserver& observer) const {
    requireBit(carryIn);
    const auto first = halfAdder(a, b, observer);
    const auto second = halfAdder(first.sum, carryIn, observer);
    const double carryOut = fire(orGate, "OR", {first.carry, second.carry}, observer);
    return {second.sum, carryOut, first.sum, first.carry, second.carry};
}

XorExperiment::XorExperiment(const Gates& gates) {
    // There are four observations, even though 01 and 10 share a hidden point.
    for (const auto& input : inputs) {
        hiddenInputs.push_back(gates.hiddenPair(input));
    }
    fittedOutput.train(hiddenInputs, single.targets, maxEpochs);
}

PocketExperiment::PocketExperiment(const StepObserver& observer) {
    standard.train(pocketInputs, pocketTargets, maxEpochs);
    training = pocket.train(pocketInputs, pocketTargets, maxEpochs, TrainingMode::Pocket, observer);
}

namespace {
constexpr std::array<const char*, booleanFunctionCount> names{
    "False", "AND",  "A AND NOT B", "A",           "NOT A AND B", "B",           "XOR",  "OR",
    "NOR",   "XNOR", "NOT B",       "B implies A", "NOT A",       "A implies B", "NAND", "True"};
Row truthTable(std::size_t mask) {
    Row targets;
    // The most significant bit labels 00, then 01, 10 and 11.
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto shift = inputs.size() - i - 1;
        targets.push_back(static_cast<double>((mask >> shift) & 1U));
    }
    return targets;
}
} // namespace

BooleanTrial runBooleanTrial(std::size_t mask, const Gates& gates) {
    BooleanTrial trial{names.at(mask), truthTable(mask), {}, {}};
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

std::array<FeatureTrial, booleanFunctionCount> compareFeatures(const Gates& gates) {
    Samples hidden;
    Samples withA;
    for (const auto& input : inputs) {
        const auto pair = gates.hiddenPair(input);
        hidden.push_back(pair);
        withA.push_back({input[0], pair[0], pair[1]});
    }

    std::array<FeatureTrial, booleanFunctionCount> trials{};
    for (std::size_t mask = 0; mask < trials.size(); ++mask) {
        trials[mask] = {names[mask], truthTable(mask)};
    }
    // Only the output is retrained. Keep each label paired with the same observation.
    auto order = naturalOrder;
    do {
        const auto rawRows = permute(inputs, order);
        const auto hiddenRows = permute(hidden, order);
        const auto directRows = permute(withA, order);
        for (auto& trial : trials) {
            const auto labels = permute(trial.targets, order);
            const auto fits = [&](const Samples& rows) {
                Perceptron output(rows.front().size(), learningRate);
                return output.train(rows, labels, maxEpochs).finish.errors == 0;
            };
            trial.raw += fits(rawRows);
            trial.hidden += fits(hiddenRows);
            trial.withA += fits(directRows);
        }
    } while (std::next_permutation(order.begin(), order.end()));
    return trials;
}

std::vector<OrderTrial> compareOrders() {
    std::vector<OrderTrial> trials;
    auto order = naturalOrder;
    do {
        const auto rows = permute(inputs, order);
        const auto labels = permute(xorTargets, order);
        Perceptron gate(2, learningRate);
        Perceptron standard(2, learningRate);
        Perceptron pocket(2, learningRate);
        const auto pass = gate.train(rows, permute(andTargets, order), maxEpochs);
        const auto last = standard.train(rows, labels, maxEpochs);
        const auto best = pocket.train(rows, labels, maxEpochs, TrainingMode::Pocket);
        trials.push_back({order, pass.epochsRun(), rows.size() - last.finish.errors,
                          rows.size() - best.finish.errors, best.finish.restored});
    } while (std::next_permutation(order.begin(), order.end()));
    return trials;
}
} // namespace logic
