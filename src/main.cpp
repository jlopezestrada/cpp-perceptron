#include "DecisionBoundaryVisualizer.h"
#include "LogicGates.h"

#include <cstddef>
#include <exception>
#include <iostream>
#include <map>
#include <string>

namespace {
void usage(const std::string& executable, std::ostream& out) {
    out << "Usage: " << executable << " [--graphs|--svg|--trace|--pocket|--help]\n\n"
        << "  --graphs  Plot the gates and compare both XOR feature spaces.\n"
        << "  --svg     Write the two XOR plots as one SVG to standard output.\n"
        << "  --trace   Inspect every update while learning AND.\n"
        << "  --pocket  Compare final and best weights on XOR.\n"
        << "  --help    Show this help message.\n";
}

void printTraining(const TrainingResult& training) {
    std::cout << "Training: " << training.epochsRun() << " epochs, " << training.updates() << " updates ("
              << (training.converged() ? "zero mistakes in last pass" : "epoch limit reached") << ")\n";
}

void printTrace() {
    std::cout << "AND training (one row per sample, before and after the update)\n"
              << "Epoch.Sample | AB | Target | Score | Prediction | Error | (w0, w1, bias) before -> after\n";
    const auto trace = [](const TrainingStep& step) {
        std::cout << step.epoch << '.' << step.sample << " | " << step.input[0] << step.input[1] << " | "
                  << step.target << " | " << step.score << " | " << step.prediction << " | " << step.error
                  << " | (" << step.weightsBefore[0] << ", " << step.weightsBefore[1] << ", " << step.biasBefore
                  << ") -> (" << step.weightsAfter[0] << ", " << step.weightsAfter[1] << ", " << step.biasAfter << ")\n";
    };
    const logic::Gate gate("AND", "Both inputs are 1.", logic::andTargets, trace);
    std::cout << "Mistakes during each pass:";
    for (auto count : gate.training.mistakesPerEpoch) {
        std::cout << ' ' << count;
    }
    std::cout << '\n';
    printTraining(gate.training);
    std::size_t errors = 0;
    for (std::size_t i = 0; i < logic::inputs.size(); ++i) {
        errors += gate.model.predict(logic::inputs[i]) != gate.targets[i];
    }
    std::cout << "Errors after training: " << errors << "/4\n";
}

void printPocket() {
    const logic::PocketExperiment demo;
    std::cout << "XOR | training order 00, 11, 01, 10 | " << logic::maxEpochs << " epochs\n"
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
        std::cout << input[0] << input[1] << " |   " << target << "    |   " << finalValue
                  << "   |   " << bestValue << '\n';
    }
    std::cout << "Final: " << standard << "/4 correct\nPocket: " << pocket << "/4 correct\n"
              << "A good state can disappear before an epoch ends. Pocket still uses one line.\n";
}

void printGate(const logic::Gate& gate, bool plot) {
    std::cout << '\n' << gate.name << " gate\n"
              << "Outputs 1 when " << gate.description << "\nLinearly separable: yes\n"
              << "Input | Target | Prediction\n";
    bool learned = true;
    for (std::size_t i = 0; i < logic::inputs.size(); ++i) {
        const auto& input = logic::inputs[i];
        const double prediction = gate.model.predict(input);
        learned = learned && prediction == gate.targets[i];
        std::cout << "  " << input[0] << input[1] << "  |   " << gate.targets[i] << "    |     " << prediction << '\n';
    }
    std::cout << "Result: " << (learned ? "learned" : "not learned") << '\n';
    printTraining(gate.training);
    if (plot) {
        std::cout << "\nDecision boundary for " << gate.name << ":\n";
        DecisionBoundaryVisualizer{}.render(gate.model, logic::inputs, gate.targets, std::cout);
    }
}

void printXor(const logic::Gates& gates, const logic::XorExperiment& demo) {
    std::cout << "\nXOR gate\n"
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
        std::cout << input[0] << input[1] << " |   " << target << "    |   " << single << "    |  " << features[0]
                  << " |   " << features[1] << "  |     " << connected << "     |   " << fitted << "    | "
                  << (single == target ? "-" : "miss") << '\n';
    }
    std::cout << "\nSingle: " << singleCorrect << "/4 correct (epoch limit reached: " << demo.single.training.epochsRun() << ")\n"
              << "Connected: " << connectedCorrect << "/4 correct\n"
              << "Fitted: " << fittedCorrect << "/4 correct\n\n"
              << "Each class occupies a diagonal of the input square.\n"
              << "The diagonals intersect. A longer trial cannot separate them with one line.\n"
              << "The hidden layer maps 01 and 10 to the same point, 11. One line can\n"
              << "isolate it from 01 and 10. We chose the wiring and trained each gate separately.\n"
              << "See docs/perceptron-technical-details.md for the proof.\n";
}

void printXorGraphs(const logic::Gates& gates, const logic::XorExperiment& demo) {
    const DecisionBoundaryVisualizer visualizer;
    std::cout << "\nXOR in input space (x = A, y = B)\n";
    visualizer.render(demo.single.model, logic::inputs, demo.single.targets, std::cout);
    std::cout << "\nXOR in hidden space (x = OR, y = NAND)\n";
    visualizer.render(gates.andGate.model, demo.hiddenInputs, demo.single.targets, std::cout);

    // Group exact coordinates independently of the resolution of the plot.
    std::map<logic::Row, logic::Samples> sources;
    for (std::size_t i = 0; i < logic::inputs.size(); ++i) {
        sources[demo.hiddenInputs[i]].push_back(logic::inputs[i]);
    }
    for (const auto& entry : sources) {
        std::cout << "Hidden " << entry.first[0] << entry.first[1] << " <-";
        for (const auto& input : entry.second) {
            std::cout << ' ' << input[0] << input[1];
        }
        std::cout << " (" << entry.second.size() << ")\n";
    }
}

void printSvg() {
    const logic::Gates gates;
    const logic::XorExperiment demo(gates);
    DecisionBoundaryVisualizer{}.renderXorSvg({demo.single.model, logic::inputs, demo.single.targets},
                                               {gates.andGate.model, demo.hiddenInputs, demo.single.targets}, std::cout);
}

void runDemo(bool graphs) {
    const logic::Gates gates;
    std::cout << "C++ Perceptron - Logic Gate Demo\n";
    printGate(gates.andGate, true);
    printGate(gates.orGate, graphs);
    printGate(gates.nandGate, graphs);
    printGate(gates.norGate, graphs);
    const logic::XorExperiment demo(gates);
    printXor(gates, demo);
    if (graphs) {
        printXorGraphs(gates, demo);
    }
}
} // namespace

int main(int argc, char* argv[]) {
    const std::string executable = argc > 0 ? argv[0] : "cpp-perceptron";
    const std::string option = argc > 1 ? argv[1] : "";
    try {
        if (argc > 2) {
            std::cerr << "Invalid argument count.\n";
        } else if (option == "--help") {
            usage(executable, std::cout);
            return 0;
        } else if (option == "--svg") {
            printSvg();
            return 0;
        } else if (option == "--trace") {
            printTrace();
            return 0;
        } else if (option == "--pocket") {
            printPocket();
            return 0;
        } else if (argc == 1 || option == "--graphs") {
            runDemo(option == "--graphs");
            return 0;
        } else {
            std::cerr << "Unknown option: " << option << '\n';
        }
        usage(executable, std::cerr);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
    }
    return 1;
}
