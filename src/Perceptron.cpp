#include "Perceptron.h"

#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace {
double activate(double score) {
    return score > 0.0 ? 1.0 : 0.0;
}

double checked(double value, const char* message) {
    if (!std::isfinite(value)) {
        throw std::overflow_error(message);
    }
    return value;
}

// All public entry points validate the input dimensions and values first.
double scoreValidated(const std::vector<double>& weights, double bias, const std::vector<double>& input) {
    double score = bias;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const double contribution = checked(weights[i] * input[i], "non-finite weighted input");
        score = checked(score + contribution, "non-finite decision score");
    }
    return score;
}
} // namespace

std::size_t TrainingResult::epochsRun() const {
    return mistakesPerEpoch.size();
}

std::size_t TrainingResult::updates() const {
    return std::accumulate(mistakesPerEpoch.begin(), mistakesPerEpoch.end(), std::size_t{0});
}

bool TrainingResult::converged() const {
    return !mistakesPerEpoch.empty() && mistakesPerEpoch.back() == 0;
}

Perceptron::Perceptron(std::size_t n_features, double learningRate)
    : learningRate(learningRate), weights(n_features, 0.0) {
    if (n_features == 0) {
        throw std::invalid_argument("n_features must be greater than zero");
    }
    if (!std::isfinite(learningRate) || learningRate <= 0.0) {
        throw std::invalid_argument("learningRate must be a positive finite value");
    }
}

TrainingResult Perceptron::train(const std::vector<std::vector<double>>& inputs,
                                 const std::vector<double>& labels, int epochs, TrainingMode mode,
                                 const StepObserver& observer) {
    if (inputs.empty()) {
        throw std::invalid_argument("inputs cannot be empty");
    }
    if (inputs.size() != labels.size()) {
        throw std::invalid_argument("inputs and labels must contain the same number of samples");
    }
    if (epochs <= 0) {
        throw std::invalid_argument("epochs must be greater than zero");
    }
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        validateInput(inputs[i]);
        if (labels[i] != 0.0 && labels[i] != 1.0) {
            throw std::invalid_argument("labels must be either 0.0 or 1.0");
        }
    }

    // Pocket evaluates a fixed model against the entire data set after each change.
    const auto countErrors = [&](const std::vector<double>& values, double offset) {
        std::size_t errors = 0;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            errors += activate(scoreValidated(values, offset, inputs[i])) != labels[i];
        }
        return errors;
    };
    const bool pocket = mode == TrainingMode::Pocket;
    std::size_t bestErrors = pocket ? countErrors(weights, bias) : 0;
    auto bestWeights = pocket ? weights : std::vector<double>{};
    double bestBias = bias;

    std::vector<double> candidate(weights.size());
    TrainingResult result;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::size_t mistakes = 0;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = inputs[i];
            const double score = scoreValidated(weights, bias, input);
            const double prediction = activate(score);
            const double error = labels[i] - prediction;
            auto before = observer ? weights : std::vector<double>{};
            const double oldBias = bias;
            if (error != 0.0) {
                ++mistakes;
                // Prepare the whole update before touching the model. A later feature,
                // the bias, or Pocket's evaluation may still overflow.
                const double change = learningRate * error;
                for (std::size_t j = 0; j < weights.size(); ++j) {
                    const double delta = checked(change * input[j], "non-finite weight change");
                    candidate[j] = checked(weights[j] + delta, "non-finite weight");
                }
                const double newBias = checked(bias + change, "non-finite bias");
                if (pocket) {
                    const auto errors = countErrors(candidate, newBias);
                    if (errors < bestErrors) {
                        bestWeights = candidate;
                        bestBias = newBias;
                        bestErrors = errors;
                        result.finish.epoch = static_cast<std::size_t>(epoch) + 1;
                        result.finish.sample = i + 1;
                    }
                }
                weights.swap(candidate);
                bias = newBias;
            }
            if (observer) {
                observer({static_cast<std::size_t>(epoch) + 1, i + 1, input, labels[i], score, prediction,
                          error, std::move(before), oldBias, weights, bias});
            }
        }
        result.mistakesPerEpoch.push_back(mistakes);
        if (mistakes == 0) {
            break;
        }
    }
    // A Pocket run may finish on a different state from the last online step.
    auto& finish = result.finish;
    if (pocket) {
        finish.restored = weights != bestWeights || bias != bestBias;
        weights = std::move(bestWeights);
        bias = bestBias;
        finish.errors = bestErrors;
    } else {
        finish.epoch = result.epochsRun();
        finish.sample = inputs.size();
        finish.errors = result.converged() ? 0 : countErrors(weights, bias);
    }
    finish.weights = weights;
    finish.bias = bias;
    return result;
}

double Perceptron::decisionFunction(const std::vector<double>& input) const {
    validateInput(input);
    return scoreValidated(weights, bias, input);
}

Decision Perceptron::evaluate(const std::vector<double>& input) const {
    const double score = decisionFunction(input);
    return {score, activate(score)};
}

double Perceptron::predict(const std::vector<double>& input) const {
    return evaluate(input).prediction;
}

void Perceptron::validateInput(const std::vector<double>& input) const {
    if (input.size() != weights.size()) {
        throw std::invalid_argument("input size must match n_features");
    }
    for (double value : input) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("input values must be finite");
        }
    }
}

const std::vector<double>& Perceptron::getWeights() const {
    return weights;
}

double Perceptron::getBias() const {
    return bias;
}

double Perceptron::getLearningRate() const {
    return learningRate;
}
