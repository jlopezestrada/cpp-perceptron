#ifndef PERCEPTRON_H
#define PERCEPTRON_H

#include <cstddef>
#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

enum class TrainingMode { Standard, Pocket };

struct Decision {
    double score;
    double prediction;
};

// Apply this snapshot after the last sample event when replaying a run.
// Positions are one-based. (0, 0) means Pocket selected the initial state.
struct TrainingFinish {
    std::vector<double> weights;
    double bias = 0;
    std::size_t errors = 0;
    std::size_t epoch = 0;
    std::size_t sample = 0;
    bool restored = false;
};

struct TrainingResult {
    std::vector<std::size_t> mistakesPerEpoch;
    TrainingFinish finish;

    std::size_t epochsRun() const;
    std::size_t updates() const;
    bool converged() const;
};

// Each event owns its values so an observer can keep a snapshot after the callback.
struct TrainingStep {
    std::size_t epoch;
    std::size_t sample;
    std::vector<double> input;
    double target;
    double score;
    double prediction;
    double error;
    std::vector<double> weightsBefore;
    double biasBefore;
    std::vector<double> weightsAfter;
    double biasAfter;
};

using StepObserver = std::function<void(const TrainingStep&)>;

class Perceptron {
public:
    explicit Perceptron(std::size_t n_features, double learningRate);
    // A non-finite score or proposed update throws std::overflow_error.
    // Earlier completed updates survive, but the failing example changes no parameters.
    TrainingResult train(const std::vector<std::vector<double>>& inputs, const std::vector<double>& labels,
                         int epochs, TrainingMode mode = TrainingMode::Standard,
                         const StepObserver& observer = {});
    double decisionFunction(const std::vector<double>& input) const;
    Decision evaluate(const std::vector<double>& input) const;
    double predict(const std::vector<double>& input) const;
    const std::vector<double>& getWeights() const;
    double getBias() const;
    double getLearningRate() const;

    void save(std::ostream& output) const;
    void save(const std::string& path) const;
    static Perceptron load(std::istream& input);
    static Perceptron load(const std::string& path);

private:
    double bias = 0.0;
    double learningRate;
    std::vector<double> weights;

    void validateInput(const std::vector<double>& input) const;
};

#endif
