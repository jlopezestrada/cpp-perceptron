#include "DecisionBoundaryVisualizer.h"
#include "LogicGates.h"

#include <cstddef>
#include <exception>
#include <iostream>
#include <string>

namespace {
void usage(const std::string& executable, std::ostream& out) {
    out << "Usage: " << executable << " [--graphs|--help]\n\n"
        << "  --graphs  Show decision boundaries for AND, OR, NAND and NOR.\n"
        << "  --help    Show this help message.\n";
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
    std::cout << "\nSingle: " << singleCorrect << "/4 correct (epoch limit reached: " << logic::maxEpochs << ")\n"
              << "Connected: " << connectedCorrect << "/4 correct\n"
              << "Fitted: " << fittedCorrect << "/4 correct\n\n"
              << "Each class occupies a diagonal of the input square.\n"
              << "The diagonals intersect. A longer trial cannot separate them with one line.\n"
              << "The hidden layer maps 01 and 10 to the same point, 11. One line can\n"
              << "isolate it from 01 and 10. We chose the wiring and trained each gate separately.\n"
              << "See docs/perceptron-technical-details.md for the proof.\n";
}

void runDemo(bool graphs) {
    const logic::Gates gates;
    std::cout << "C++ Perceptron - Logic Gate Demo\n";
    printGate(gates.andGate, true);
    printGate(gates.orGate, graphs);
    printGate(gates.nandGate, graphs);
    printGate(gates.norGate, graphs);
    printXor(gates, logic::XorExperiment(gates));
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
