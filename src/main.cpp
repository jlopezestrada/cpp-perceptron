#include "Demo.h"

#include <exception>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace {
struct Command {
    std::string_view flag;
    std::string_view help;
    void (*run)(std::ostream&);
};

constexpr Command commands[] = {
    {"--graphs", "Plot the gates and compare both XOR feature spaces.",
     [](std::ostream& out) { demo::runDemo(out, true); }},
    {"--svg", "Write the two XOR plots as one SVG to standard output.", demo::printSvg},
    {"--trace", "Inspect every update while learning AND.", demo::printTrace},
    {"--pocket", "Compare final and best weights on XOR.", demo::printPocket},
    {"--survey", "Test all 16 two-input Boolean functions.", demo::printSurvey},
    {"--half-adder", "Add A and B with XOR and AND.", demo::printHalfAdder},
    {"--full-adder", "Include a carry-in using two half adders.", demo::printFullAdder}};

void usage(std::string_view executable, std::ostream& out) {
    out << "Usage: " << executable << " [option]\n\n";
    for (const auto& command : commands) {
        out << "  " << std::left << std::setw(14) << command.flag << command.help << '\n';
    }
    out << "  --help        Show this help message.\n";
}
} // namespace

int main(int argc, char* argv[]) {
    const std::string_view executable = argc > 0 ? argv[0] : "cpp-perceptron";
    try {
        if (argc <= 1) {
            demo::runDemo(std::cout);
            return 0;
        }
        if (argc != 2) {
            std::cerr << "Invalid argument count.\n";
            usage(executable, std::cerr);
            return 1;
        }
        const std::string_view option = argv[1];
        if (option == "--help") {
            usage(executable, std::cout);
            return 0;
        }
        for (const auto& command : commands) {
            if (option == command.flag) {
                command.run(std::cout);
                return 0;
            }
        }
        std::cerr << "Unknown option: " << option << '\n';
        usage(executable, std::cerr);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
    }
    return 1;
}
