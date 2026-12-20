#include "Perceptron.h"

#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Action> void expectError(Action action) {
    try {
        action();
    } catch (const std::runtime_error& error) {
        check(*error.what() != '\0', "Missing error description");
        return;
    }
    throw std::runtime_error("Expected model I/O to fail");
}

void sameModel(const Perceptron& a, const Perceptron& b) {
    check(a.getWeights() == b.getWeights(), "Weights or feature count changed");
    check(a.getBias() == b.getBias(), "Bias changed");
    check(a.getLearningRate() == b.getLearningRate(), "Learning rate changed");
}

void roundTripFile(const std::string& path) {
    const std::vector<std::vector<double>> inputs{{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    const std::vector<double> labels{0, 0, 0, 1};
    Perceptron original(2, 0.001);
    original.train(inputs, labels, 25);
    original.save(path);
    auto restored = Perceptron::load(path);
    sameModel(original, restored);
    for (const auto& input : inputs) {
        check(restored.decisionFunction(input) == original.decisionFunction(input), "Score changed");
        check(restored.predict(input) == original.predict(input), "Prediction changed");
    }
    check(restored.decisionFunction({1, 0}) == 0 && restored.predict({1, 0}) == 0, "Threshold changed");

    original.train({{0, 0}}, {1}, 1);
    restored.train({{0, 0}}, {1}, 1);
    sameModel(original, restored);
    check(std::remove(path.c_str()) == 0, "Could not clean up the test file");
    expectError([&] { Perceptron::load(path); });
    expectError([&] { original.save(path + "/missing/model.txt"); });
}

struct DecimalComma : std::numpunct<char> {
    char do_decimal_point() const override {
        return ',';
    }
};

void roundTripStream() {
    Perceptron original(3, std::nextafter(0.1, 1.0));
    original.train({{0.25, -0.5, 1.2345678901234567}}, {1}, 1);
    std::stringstream stream;
    stream.imbue(std::locale(std::locale::classic(), new DecimalComma));
    stream << std::fixed << std::setprecision(1);
    original.save(stream);
    check(stream.str().find(',') == std::string::npos, "Locale changed the format");
    const auto restored = Perceptron::load(stream);
    sameModel(original, restored);
    check(!stream.fail(), "A successful read must not leave the fail bit set");
    std::ostringstream again;
    restored.save(again);
    check(stream.str() == again.str(), "Output must be deterministic");
    std::ostringstream failed;
    failed.setstate(std::ios::badbit);
    expectError([&] { original.save(failed); });
}

void rejectInvalidFiles() {
    const std::string prefix = "cpp-perceptron 1 features 2 learning_rate 0.1 bias 0 weights ";
    std::istringstream tiny(prefix + "4.9406564584124654e-324 0e-200");
    const auto smallest = Perceptron::load(tiny);
    check(smallest.getWeights()[0] == std::numeric_limits<double>::denorm_min() &&
              smallest.getWeights()[1] == 0 && smallest.predict({1, 0}) == 1,
          "tiny positive weight lost");
    std::istringstream negative(prefix + "-4.9406564584124654e-324 0");
    const auto signedTiny = Perceptron::load(negative);
    check(signedTiny.getWeights()[0] == -std::numeric_limits<double>::denorm_min(),
          "tiny negative weight lost");
    std::stringstream roundTrip;
    signedTiny.save(roundTrip);
    sameModel(signedTiny, Perceptron::load(roundTrip));

    const std::vector<std::string> invalid{
        "",
        "unknown 1",
        "cpp-perceptron 2",
        "cpp-perceptron 1 bias 4",
        "cpp-perceptron 1 features -1 learning_rate 1 bias 0 weights 0",
        "cpp-perceptron 1 features 0 learning_rate 1 bias 0 weights",
        "cpp-perceptron 1 features 2.5 learning_rate 1 bias 0 weights 0 0",
        "cpp-perceptron 1 features 999999999999999999 learning_rate 1 bias 0 weights 0",
        "cpp-perceptron 1 features 1 learning_rate 0 bias 0 weights 1",
        "cpp-perceptron 1 features 1 learning_rate -1 bias 0 weights 1",
        "cpp-perceptron 1 features 1 learning_rate nan bias 0 weights 1",
        "cpp-perceptron 1 features 1 learning_rate 1 bias inf weights 0",
        prefix,
        prefix + "0",
        prefix + "0 1 2",
        prefix + "0 1 extra",
        prefix + "0 1junk",
        prefix + "nan 0",
        prefix + "1e9999 0",
        prefix + "4.9406564584124654e-324junk 0",
        prefix + "1e-9999 0",
        prefix + "0 -1e-9999",
        "cpp-perceptron 1 features 1 learning_rate 1 bias 1e-9999 weights 1",
        prefix + "1 -inf"};
    for (const auto& contents : invalid) {
        std::istringstream input(contents);
        expectError([&] { Perceptron::load(input); });
    }
}
} // namespace

int main(int argc, char* argv[]) {
    try {
        check(argc == 2, "Supply a path in the test build directory");
        roundTripFile(argv[1]);
        roundTripStream();
        rejectInvalidFiles();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
