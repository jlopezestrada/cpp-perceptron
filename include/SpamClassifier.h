#ifndef SPAM_CLASSIFIER_H
#define SPAM_CLASSIFIER_H

#include "Perceptron.h"

#include <cstddef>
#include <iosfwd>
#include <string_view>
#include <vector>

namespace spam {
struct Contribution {
    std::string_view feature;
    double weight;
};

struct Prediction {
    bool isSpam;
    double score;
    double bias;
    std::vector<Contribution> active;
};

struct Evaluation {
    std::size_t truePositives = 0;
    std::size_t falsePositives = 0;
    std::size_t trueNegatives = 0;
    std::size_t falseNegatives = 0;

    std::size_t total() const;
    double accuracy() const;
    double precision() const;
    double recall() const;
    double f1() const;
};

struct TrainingReport {
    Perceptron model;
    TrainingResult training;
    std::size_t trainingRows;
    std::size_t duplicates;
    Evaluation heldOut;
};

// Each input line contains "ham" or "spam", a tab, and the message.
TrainingReport train(std::istream& messages);
Prediction classify(const Perceptron& model, std::string_view message);

// Persist the ordered feature schema along with the numeric model.
void save(const Perceptron& model, std::ostream& output);
Perceptron load(std::istream& input);
} // namespace spam

#endif
