#include "Demo.h"
#include "SpamDemo.h"

#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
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
    {"--features", "Compare three ways to wire the 16 functions.", demo::printFeatures},
    {"--orders", "Try every training order for AND and XOR.", demo::printOrders},
    {"--export", "Write versioned AND, Pocket and XOR replay data as JSON Lines.", demo::exportReplay},
    {"--half-adder", "Add A and B with XOR and AND.", demo::printHalfAdder},
    {"--full-adder", "Include a carry-in using two half adders.", demo::printFullAdder}};

void usage(std::string_view executable, std::ostream& out) {
    out << "Usage: " << executable << " [option]\n\n";
    for (const auto& command : commands) {
        out << "  " << std::left << std::setw(14) << command.flag << command.help << '\n';
    }
    out << "  --explain CIRCUIT BITS          Trace xor, xnor, half-adder or full-adder.\n"
        << "  --spam [--model FILE] [TEXT|-]  Explain an SMS prediction or show examples.\n"
        << "  --spam-train DATA MODEL         Train on labeled TSV data and save the classifier.\n"
        << "  --help        Show this help message.\n";
}
} // namespace

int main(int argc, char* argv[]) {
    const std::string_view executable = argc > 0 ? argv[0] : "cpp-perceptron";
    try {
        if (argc <= 1) {
            demo::runDemo(std::cout);
            return 0;
        }
        const std::string_view option = argv[1];
        if (option == "--explain") {
            if (argc != 4) {
                throw std::invalid_argument("Use --explain CIRCUIT BITS (for example --explain xor 11)");
            }
            demo::explain(std::cout, argv[2], argv[3]);
            return 0;
        }
        if (option == "--spam") {
            int next = 2;
            const char* path = nullptr;
            if (next < argc && std::string_view(argv[next]) == "--model") {
                ++next;
                if (next == argc) {
                    throw std::invalid_argument("--model requires a file path");
                }
                path = argv[next++];
            }
            const char* message = next < argc ? argv[next++] : nullptr;
            if (next < argc || (message && std::string_view(message).substr(0, 2) == "--")) {
                throw std::invalid_argument("Use --spam [--model FILE] [\"message\"|-]");
            }
            demo::printSpam(std::cout, path, message, std::cin);
            return 0;
        }
        if (option == "--spam-train") {
            if (argc != 4) {
                throw std::invalid_argument("Use --spam-train DATA MODEL");
            }
            demo::trainSpam(std::cout, argv[2], argv[3]);
            return 0;
        }
        if (argc != 2) {
            std::cerr << "Invalid argument count.\n";
            usage(executable, std::cerr);
            return 1;
        }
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
