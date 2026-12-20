#include "SpamDemo.h"

#include "BundledSpam.h"
#include "SpamClassifier.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
Perceptron readClassifier(const char* path) {
    if (path == nullptr) {
        std::istringstream input(bundledSpamModel);
        return spam::load(input);
    }
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error(std::string("Cannot open SMS model: ") + path);
    }
    return spam::load(input);
}

bool explain(std::ostream& out, const Perceptron& model, std::string_view message) {
    const auto result = spam::classify(model, message);
    out << "Prediction: " << (result.isSpam ? "spam" : "ham") << "   Score: " << result.score << '\n'
        << "  " << std::setw(5) << result.bias << "  bias\n";
    for (const auto& feature : result.active) {
        out << "  " << std::showpos << std::setw(5) << feature.weight << std::noshowpos << "  "
            << feature.feature << '\n';
    }
    if (result.active.empty()) {
        out << "  No features matched. Only the bias contributes.\n";
    }
    out << "  -----\n  " << std::setw(5) << result.score << "  total\n";
    return result.isSpam;
}
} // namespace

namespace demo {
void printSpam(std::ostream& out, const char* modelPath, const char* message, std::istream& in) {
    const auto model = readClassifier(modelPath);
    out << "SMS perceptron | English | ham = ordinary message\n"
        << "Positive scores predict spam. Zero or negative scores predict ham.\n";
    if (message == nullptr) {
        const auto example = [&](std::string_view text) {
            out << '\n' << text << '\n';
            return explain(out, model, text);
        };
        example("Are you free for lunch tomorrow?");
        example("Congratulations! You won a free prize. Claim now!");
        if (example("Are you free now?")) {
            out << "  False positive: this was a friendly question.\n";
        }
        out << "\nCompare the first and last questions. Which features changed?\n";
        return;
    }
    if (std::string_view(message) == "-") {
        std::string line;
        if (!std::getline(in, line)) {
            throw std::invalid_argument("Expected one message on standard input");
        }
        explain(out, model, line);
        return;
    }
    explain(out, model, message);
}

void trainSpam(std::ostream& out, const char* inputPath, const char* outputPath) {
    std::ifstream input(inputPath);
    if (!input) {
        throw std::runtime_error(std::string("Cannot open labeled data: ") + inputPath);
    }
    if (std::filesystem::exists(outputPath) && std::filesystem::equivalent(inputPath, outputPath)) {
        throw std::invalid_argument("Choose a model file different from the training data");
    }
    const auto report = spam::train(input);
    std::ofstream output(outputPath);
    if (!output) {
        throw std::runtime_error(std::string("Cannot create SMS model: ") + outputPath);
    }
    spam::save(report.model, output);
    output.close();
    if (!output) {
        throw std::runtime_error(std::string("Cannot finish writing SMS model: ") + outputPath);
    }

    const auto& test = report.heldOut;
    out << "Training messages: " << report.trainingRows << "   Held out: " << test.total()
        << "   Duplicates removed: " << report.duplicates << '\n'
        << "Pocket epochs: " << report.training.epochsRun() << "   Updates: " << report.training.updates()
        << "\n\nHeld-out results (positive class = spam)\n"
        << "                 Predicted ham   Predicted spam\n"
        << "Actual ham   " << std::setw(15) << test.trueNegatives << std::setw(17) << test.falsePositives
        << '\n'
        << "Actual spam  " << std::setw(15) << test.falseNegatives << std::setw(17) << test.truePositives
        << "\n\n"
        << std::fixed << std::setprecision(1) << "Accuracy: " << 100 * test.accuracy()
        << "%   Precision: " << 100 * test.precision() << "%   Recall: " << 100 * test.recall()
        << "%   F1: " << 100 * test.f1() << "%\n"
        << "Saved model: " << outputPath << '\n';
}
} // namespace demo
