#include "Demo.h"

#include "DecisionBoundaryVisualizer.h"
#include "LogicGates.h"

#include <cstddef>
#include <iomanip>
#include <map>
#include <ostream>
#include <string>

namespace demo {
namespace {
void printTraining(std::ostream& out, const TrainingResult& training) {
    out << "Training: " << training.epochsRun() << " epochs, " << training.updates() << " updates ("
              << (training.converged() ? "zero mistakes in last pass" : "epoch limit reached") << ")\n";
}

std::string bits(const logic::Row& values) {
    std::string result;
    for (double value : values) {
        result += value == 1 ? '1' : '0';
    }
    return result;
}

void printGate(std::ostream& out, const logic::Gate& gate, const char* name, const char* description, bool plot) {
    out << '\n' << name << " gate\n"
              << "Outputs 1 when " << description << "\nLinearly separable: yes\n"
              << "Input | Target | Prediction\n";
    bool learned = true;
    for (std::size_t i = 0; i < logic::inputs.size(); ++i) {
        const auto& input = logic::inputs[i];
        const double prediction = gate.model.predict(input);
        learned = learned && prediction == gate.targets[i];
        out << "  " << input[0] << input[1] << "  |   " << gate.targets[i] << "    |     " << prediction << '\n';
    }
    out << "Result: " << (learned ? "learned" : "not learned") << '\n';
    printTraining(out, gate.training);
    if (plot) {
        out << "\nDecision boundary for " << name << ":\n";
        DecisionBoundaryVisualizer{}.render(gate.model, logic::inputs, gate.targets, out);
    }
}

void printXor(std::ostream& out, const logic::Gates& gates, const logic::XorExperiment& demo) {
    out << "\nXOR gate\n"
              << "Outputs 1 when exactly one input is 1.\n"
              << "Single takes A and B. Connected = AND(OR(A,B), NAND(A,B)).\n"
              << "Fitted learns the XOR targets from the same frozen OR and NAND outputs.\n\n"
              << "AB | Target | Single | OR | NAND | Connected | Fitted | Single error\n";

    std::size_t singleCorrect = 0;
    std::size_t connectedCorrect = 0;
    std::size_t fittedCorrect = 0;
    for (std::size_t i = 0; i < logic::inputs.size(); ++i) {
        const auto& input = logic::inputs[i];
        const auto& features = demo.hiddenInputs[i];
        const double target = demo.single.targets[i];
        const double single = demo.single.model.predict(input);
        const double connected = gates.predictXor(input);
        const double fitted = demo.fittedOutput.predict(features);
        singleCorrect += single == target;
        connectedCorrect += connected == target;
        fittedCorrect += fitted == target;
        out << input[0] << input[1] << " |   " << target << "    |   " << single << "    |  " << features[0]
                  << " |   " << features[1] << "  |     " << connected << "     |   " << fitted << "    | "
                  << (single == target ? "-" : "miss") << '\n';
    }
    out << "\nSingle: " << singleCorrect << "/4 correct (epoch limit reached: " << demo.single.training.epochsRun() << ")\n"
              << "Connected: " << connectedCorrect << "/4 correct\n"
              << "Fitted: " << fittedCorrect << "/4 correct\n\n"
              << "Each class occupies a diagonal of the input square.\n"
              << "The diagonals intersect. A longer trial cannot separate them with one line.\n"
              << "The hidden layer maps 01 and 10 to the same point, 11. One line can\n"
              << "isolate it from 01 and 10. We chose the wiring and trained each gate separately.\n"
              << "See docs/perceptron-technical-details.md for the proof.\n";
}

void printXorGraphs(std::ostream& out, const logic::Gates& gates, const logic::XorExperiment& demo) {
    const DecisionBoundaryVisualizer visualizer;
    out << "\nXOR in input space (x = A, y = B)\n";
    visualizer.render(demo.single.model, logic::inputs, demo.single.targets, out);
    out << "\nXOR in hidden space (x = OR, y = NAND)\n";
    visualizer.render(gates.andGate.model, demo.hiddenInputs, demo.single.targets, out);

    // Group exact coordinates independently of the resolution of the plot.
    std::map<logic::Row, logic::Samples> sources;
    for (std::size_t i = 0; i < logic::inputs.size(); ++i) {
        sources[demo.hiddenInputs[i]].push_back(logic::inputs[i]);
    }
    for (const auto& entry : sources) {
        out << "Hidden " << entry.first[0] << entry.first[1] << " <-";
        for (const auto& input : entry.second) {
            out << ' ' << input[0] << input[1];
        }
        out << " (" << entry.second.size() << ")\n";
    }
}
} // namespace

void printTrace(std::ostream& out) {
    out << "AND training (one row per sample, before and after the update)\n"
              << "Epoch.Sample | AB | Target | Score | Prediction | Error | (w0, w1, bias) before -> after\n";
    const auto trace = [&out](const TrainingStep& step) {
        out << step.epoch << '.' << step.sample << " | " << step.input[0] << step.input[1] << " | "
                  << step.target << " | " << step.score << " | " << step.prediction << " | " << step.error
                  << " | (" << step.weightsBefore[0] << ", " << step.weightsBefore[1] << ", " << step.biasBefore
                  << ") -> (" << step.weightsAfter[0] << ", " << step.weightsAfter[1] << ", " << step.biasAfter << ")\n";
    };
    const logic::Gate gate(logic::andTargets, trace);
    out << "Mistakes during each pass:";
    for (auto count : gate.training.mistakesPerEpoch) {
        out << ' ' << count;
    }
    out << '\n';
    printTraining(out, gate.training);
    std::size_t errors = 0;
    for (std::size_t i = 0; i < logic::inputs.size(); ++i) {
        errors += gate.model.predict(logic::inputs[i]) != gate.targets[i];
    }
    out << "Errors after training: " << errors << "/4\n";
}

void printPocket(std::ostream& out) {
    const logic::PocketExperiment demo;
    out << "XOR | training order 00, 11, 01, 10 | " << logic::maxEpochs << " epochs\n"
              << "Pocket keeps the earliest model with the fewest errors across all four inputs.\n"
              << "AB | Target | Final | Pocket\n";
    std::size_t standard = 0;
    std::size_t pocket = 0;
    for (std::size_t i = 0; i < logic::inputs.size(); ++i) {
        const auto& input = logic::inputs[i];
        const double target = logic::xorTargets[i];
        const double finalValue = demo.standard.predict(input);
        const double bestValue = demo.pocket.predict(input);
        standard += finalValue == target;
        pocket += bestValue == target;
        out << input[0] << input[1] << " |   " << target << "    |   " << finalValue
                  << "   |   " << bestValue << '\n';
    }
    out << "Final: " << standard << "/4 correct\nPocket: " << pocket << "/4 correct\n"
              << "A good state can disappear before an epoch ends. Pocket still uses one line.\n";
}

void printSurvey(std::ostream& out) {
    const logic::Gates gates;
    out << "Input order: 00, 01, 10, 11\n"
              << "Function    | Target | Single | Correct | Connected\n";
    std::size_t learned = 0;
    for (std::size_t mask = 0; mask < logic::booleanFunctionCount; ++mask) {
        const auto trial = logic::runBooleanTrial(mask, gates);
        std::size_t correct = 0;
        for (std::size_t i = 0; i < trial.targets.size(); ++i) {
            correct += trial.predictions[i] == trial.targets[i];
        }
        learned += correct == trial.targets.size();
        out << std::left << std::setw(11) << trial.name << " |  " << bits(trial.targets) << "  |  "
                  << bits(trial.predictions) << "  |   " << correct << "/4   | "
                  << (trial.connected.empty() ? "-" : bits(trial.connected)) << '\n';
    }
    out << "\nOne perceptron learned " << learned << '/' << logic::booleanFunctionCount
              << " tables in this run.\n"
              << "XOR and XNOR put each class on a different diagonal. No line can separate them.\n"
              << "Feed OR and NAND to AND for XOR, or to NAND for XNOR.\n";
}

void printHalfAdder(std::ostream& out) {
    const logic::Gates gates;
    out << "Half adder | XOR gives the sum bit and AND gives the carry bit.\n"
              << "A B | Sum | Carry | Binary (carry, sum)\n";
    for (const auto& pair : logic::inputs) {
        const auto result = gates.halfAdder(pair[0], pair[1]);
        out << pair[0] << ' ' << pair[1] << " |  " << result.sum << "  |   " << result.carry
                  << "   | " << result.carry << result.sum << '\n';
    }
}

void printFullAdder(std::ostream& out) {
    const logic::Gates gates;
    out << "Full adder | Two half adders followed by OR.\n"
              << "A B | Carry-in | Sum | Carry-out | Binary (carry, sum)\n";
    for (const auto& pair : logic::inputs) {
        for (double carryIn : {0.0, 1.0}) {
            const auto result = gates.fullAdder(pair[0], pair[1], carryIn);
            out << pair[0] << ' ' << pair[1] << " |    " << carryIn << "     |  " << result.sum
                      << "  |     " << result.carryOut << "     | " << result.carryOut << result.sum << '\n';
        }
    }

    const auto example = gates.fullAdder(1, 0, 1);
    out << "\nWorked example with A=1, B=0 and carry-in=1\n"
              << "Half adder 1 (1, 0) -> partial sum " << example.partialSum << ", carry " << example.firstCarry
              << "\nHalf adder 2 (" << example.partialSum << ", 1) -> sum " << example.sum << ", carry "
              << example.secondCarry << "\nOR(" << example.firstCarry << ", " << example.secondCarry
              << ") -> carry-out " << example.carryOut << "\nBinary result: " << example.carryOut << example.sum << '\n';
}

void printSvg(std::ostream& out) {
    const logic::Gates gates;
    const logic::XorExperiment demo(gates);
    DecisionBoundaryVisualizer{}.renderXorSvg({demo.single.model, logic::inputs, demo.single.targets},
                                               {gates.andGate.model, demo.hiddenInputs, demo.single.targets}, out);
}

void runDemo(std::ostream& out, bool graphs) {
    const logic::Gates gates;
    out << "C++ Perceptron - Logic Gate Demo\n";
    printGate(out, gates.andGate, "AND", "Both inputs are 1.", true);
    printGate(out, gates.orGate, "OR", "At least one input is 1.", graphs);
    printGate(out, gates.nandGate, "NAND", "At least one input is 0.", graphs);
    printGate(out, gates.norGate, "NOR", "Both inputs are 0.", graphs);
    const logic::XorExperiment demo(gates);
    printXor(out, gates, demo);
    if (graphs) {
        printXorGraphs(out, gates, demo);
    }
}
} // namespace demo
