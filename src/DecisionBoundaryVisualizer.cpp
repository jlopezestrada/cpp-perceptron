#include "DecisionBoundaryVisualizer.h"

#include <algorithm>
#include <cmath>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void validateOptions(const DecisionBoundaryOptions& options) {
    if (!std::isfinite(options.xMin) || !std::isfinite(options.xMax) ||
        !std::isfinite(options.yMin) || !std::isfinite(options.yMax)) {
        throw std::invalid_argument("decision boundary bounds must be finite");
    }

    if (options.xMin >= options.xMax || options.yMin >= options.yMax) {
        throw std::invalid_argument("decision boundary min bounds must be less than max bounds");
    }

    if (options.width < 2 || options.height < 2) {
        throw std::invalid_argument("decision boundary width and height must be at least 2");
    }
}

void validateSamples(const std::vector<std::vector<double>>& samples, const std::vector<double>& labels) {
    if (samples.size() != labels.size()) {
        throw std::invalid_argument("decision boundary samples and labels must contain the same number of entries");
    }

    for (std::size_t i = 0; i < samples.size(); i++) {
        if (samples[i].size() != 2) {
            throw std::invalid_argument("decision boundary samples must contain exactly two values");
        }

        if (!std::isfinite(samples[i][0]) || !std::isfinite(samples[i][1])) {
            throw std::invalid_argument("decision boundary sample values must be finite");
        }

        if (labels[i] != 0.0 && labels[i] != 1.0) {
            throw std::invalid_argument("decision boundary labels must be either 0.0 or 1.0");
        }
    }
}

std::size_t nearestCell(double value, double minimum, double step, std::size_t count) {
    const auto index = static_cast<std::size_t>(std::round((value - minimum) / step));
    return std::min(index, count - 1);
}
} // namespace

DecisionBoundaryVisualizer::DecisionBoundaryVisualizer(DecisionBoundaryOptions options)
    : options(options) {
}

void DecisionBoundaryVisualizer::validate(const DecisionPlot& plot) const {
    validateOptions(options);
    validateSamples(plot.samples, plot.labels);
    const auto& weights = plot.model.getWeights();
    if (weights.size() != 2) {
        throw std::invalid_argument("decision boundary visualization requires a two-feature perceptron");
    }
    const double xStep = (options.xMax - options.xMin) / static_cast<double>(options.width - 1);
    const double yStep = (options.yMax - options.yMin) / static_cast<double>(options.height - 1);
    if (!std::isfinite(xStep) || !std::isfinite(yStep) || xStep <= 0.0 || yStep <= 0.0) {
        throw std::invalid_argument("decision boundary steps must be positive and finite");
    }
}

void DecisionBoundaryVisualizer::render(const Perceptron& model,
                                        const std::vector<std::vector<double>>& samples,
                                        const std::vector<double>& labels,
                                        std::ostream& output) const {
    validate({model, samples, labels});
    const auto& weights = model.getWeights();
    const bool constant = weights[0] == 0.0 && weights[1] == 0.0;
    const double xStep = (options.xMax - options.xMin) / static_cast<double>(options.width - 1);
    const double yStep = (options.yMax - options.yMin) / static_cast<double>(options.height - 1);
    const double threshold = 0.5 * (std::abs(weights[0]) * xStep + std::abs(weights[1]) * yStep);

    std::vector<std::string> grid(options.height, std::string(options.width, '.'));
    for (std::size_t row = 0; row < options.height; ++row) {
        const double y = options.yMax - static_cast<double>(row) * yStep;
        for (std::size_t column = 0; column < options.width; ++column) {
            const double x = options.xMin + static_cast<double>(column) * xStep;
            const double score = model.decisionFunction({x, y});
            char marker = score > 0.0 ? '+' : '.';
            if (!constant && std::abs(score) <= threshold) {
                marker = '#';
            }
            grid[row][column] = marker;
        }
    }

    std::vector<std::size_t> misses;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const double x = samples[i][0];
        const double y = samples[i][1];
        if (x < options.xMin || x > options.xMax || y < options.yMin || y > options.yMax) {
            continue;
        }

        const std::size_t column = nearestCell(x, options.xMin, xStep, options.width);
        const std::size_t row = options.height - 1 - nearestCell(y, options.yMin, yStep, options.height);
        auto& cell = grid[row][column];
        // Evaluate the actual sample, even when its nearest cell is on the other side.
        if (model.predict(samples[i]) != labels[i]) {
            misses.push_back(i);
            cell = '!';
        } else if (cell == '0' || cell == '1') {
            cell = '*';
        } else if (cell != '!' && cell != '*') {
            cell = labels[i] == 1.0 ? '1' : '0';
        }
    }
    for (const auto& row : grid) {
        output << row << '\n';
    }
    output << "Legend: . class 0, + class 1, # boundary, 0/1 correct targets, ! error, * shared cell\n"
           << "x increases right [" << options.xMin << ", " << options.xMax << "], y increases up ["
           << options.yMin << ", " << options.yMax << "]\n";
    if (constant) {
        output << "Constant class " << model.predict({0, 0}) << " (no separating line)\n";
    }
    for (auto i : misses) {
        output << "! (" << samples[i][0] << ", " << samples[i][1] << ") target " << labels[i]
               << ", predicted " << model.predict(samples[i]) << '\n';
    }
}
