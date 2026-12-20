#include "Demo.h"

#include "LogicGates.h"

#include <iomanip>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace {
// Only fixed identifiers and finite model values enter this JSON Lines stream.
void row(std::ostream& out, const logic::Row& values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << values[i];
    }
    out << ']';
}

void training(std::ostream& out, const char* name, const logic::Samples& inputs, const logic::Row& labels,
              TrainingMode mode) {
    Perceptron model(inputs.front().size(), logic::learningRate);
    out << R"({"type":"train","id":")" << name << R"(","mode":")"
        << (mode == TrainingMode::Pocket ? "pocket" : "standard") << R"(","rate":)" << model.getLearningRate()
        << R"(,"limit":)" << logic::maxEpochs << R"(,"weights":)";
    row(out, model.getWeights());
    out << R"(,"bias":)" << model.getBias() << R"(,"inputs":[)";
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        row(out, inputs[i]);
    }
    out << R"(],"targets":)";
    row(out, labels);
    out << "}\n";

    const auto observe = [&](const TrainingStep& step) {
        out << R"({"type":"step","epoch":)" << step.epoch << R"(,"sample":)" << step.sample << R"(,"input":)";
        row(out, step.input);
        out << R"(,"target":)" << step.target << R"(,"score":)" << step.score << R"(,"prediction":)"
            << step.prediction << R"(,"error":)" << step.error << R"(,"weights":)";
        row(out, step.weightsAfter);
        out << R"(,"bias":)" << step.biasAfter << "}\n";
    };
    const auto result = model.train(inputs, labels, logic::maxEpochs, mode, observe);
    const auto& finish = result.finish;
    out << R"({"type":"finish","epochs":)" << result.epochsRun() << R"(,"updates":)" << result.updates()
        << R"(,"selected_epoch":)" << finish.epoch << R"(,"selected_sample":)" << finish.sample
        << R"(,"errors":)" << finish.errors << R"(,"restored":)" << finish.restored << R"(,"weights":)";
    row(out, finish.weights);
    out << R"(,"bias":)" << finish.bias << "}\n";
}
} // namespace

namespace demo {
void exportReplay(std::ostream& output) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::boolalpha << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << R"({"type":"header","format":"cpp-perceptron-replay","version":1})" << '\n';
    training(out, "and", logic::inputs, logic::andTargets, TrainingMode::Standard);
    training(out, "xor", logic::pocketInputs, logic::pocketTargets, TrainingMode::Pocket);

    const logic::Gates gates;
    for (const auto& input : logic::inputs) {
        gates.predictXor(input, [&](const logic::GateDecision& gate) {
            out << R"({"type":"gate","circuit":"xor","input":)";
            row(out, input);
            out << R"(,"gate":")" << gate.gate << R"(","inputs":)";
            row(out, gate.inputs);
            out << R"(,"weights":)";
            row(out, gate.weights);
            out << R"(,"bias":)" << gate.bias << R"(,"score":)" << gate.score << R"(,"output":)"
                << gate.output << "}\n";
        });
    }
    output << out.str();
    if (!output) {
        throw std::runtime_error("Could not write replay");
    }
}
} // namespace demo
