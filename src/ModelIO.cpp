#include "Perceptron.h"

#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {
std::string token(std::istream& input, const char* field) {
    std::string value;
    if (!(input >> value)) {
        throw std::runtime_error(std::string("Missing model field: ") + field);
    }
    return value;
}

void expect(std::istream& input, const char* field) {
    if (token(input, field) != field) {
        throw std::runtime_error(std::string("Expected model field: ") + field);
    }
}

std::size_t readCount(std::istream& input) {
    const auto value = token(input, "feature count");
    std::size_t count = 0;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, count);
    if (result.ec != std::errc{} || result.ptr != end || count == 0) {
        throw std::runtime_error("Invalid model feature count");
    }
    return count;
}

double readNumber(std::istream& input, const char* field) {
    const auto text = token(input, field);
    std::istringstream number(text);
    number.imbue(std::locale::classic());
    double value = 0;
    number >> value;
    // libc++ can signal a range error for a correctly parsed, nonzero subnormal.
    // Accept that case only after the entire token was consumed.
    const bool subnormal = std::fpclassify(value) == FP_SUBNORMAL;
    if (!number.eof() || number.bad() || (number.fail() && !subnormal) || !std::isfinite(value)) {
        throw std::runtime_error(std::string("Expected a finite model value for ") + field);
    }
    // Some standard libraries silently parse a tiny nonzero decimal as zero.
    // Look only at the significand so values such as 0e-100 stay valid.
    const auto significant = text.find_first_of("123456789");
    if (value == 0 && significant < text.find_first_of("eE")) {
        throw std::runtime_error(std::string("Model value underflows to zero for ") + field);
    }
    return value;
}
} // namespace

void Perceptron::save(std::ostream& output) const {
    // Use a private stream so the caller's locale and display precision cannot alter the model.
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(std::numeric_limits<double>::max_digits10) << "cpp-perceptron 1\nfeatures "
         << weights.size() << "\nlearning_rate " << learningRate << "\nbias " << bias << "\nweights\n";
    for (double weight : weights) {
        text << weight << '\n';
    }
    output << text.str();
    if (!output) {
        throw std::runtime_error("Could not write perceptron model");
    }
}

void Perceptron::save(const std::string& path) const {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Could not open model for writing: " + path);
    }
    save(output);
    output.close();
    if (!output) {
        throw std::runtime_error("Could not finish writing model: " + path);
    }
}

Perceptron Perceptron::load(std::istream& input) {
    expect(input, "cpp-perceptron");
    if (token(input, "version") != "1") {
        throw std::runtime_error("Unsupported perceptron model version");
    }
    expect(input, "features");
    const auto count = readCount(input);
    expect(input, "learning_rate");
    const double rate = readNumber(input, "learning_rate");
    if (rate <= 0.0) {
        throw std::runtime_error("Model learning rate must be positive");
    }
    expect(input, "bias");
    const double offset = readNumber(input, "bias");
    expect(input, "weights");

    // A corrupt header must not cause an allocation based on an unverified count.
    std::vector<double> values;
    for (std::size_t i = 0; i < count; ++i) {
        values.push_back(readNumber(input, "weight"));
    }
    if (!input.eof()) {
        input >> std::ws;
    }
    if (!input.eof() || input.bad()) {
        throw std::runtime_error("Unexpected data or read failure after model weights");
    }
    Perceptron model(count, rate);
    model.weights = std::move(values);
    model.bias = offset;
    return model;
}

Perceptron Perceptron::load(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Could not open model for reading: " + path);
    }
    return load(input);
}
