#include "DecisionBoundaryVisualizer.h"
#include "Perceptron.h"

#include <exception>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<std::string> plotRowsBeforeLegend(const std::string& plot) {
    std::vector<std::string> rows;
    std::istringstream stream(plot);
    std::string line;

    while (std::getline(stream, line)) {
        if (line.find("Legend:") == 0) {
            break;
        }

        rows.push_back(line);
    }

    return rows;
}

bool rowsContain(const std::vector<std::string>& rows, char marker) {
    for (const std::string& row : rows) {
        if (row.find(marker) != std::string::npos) {
            return true;
        }
    }

    return false;
}

template <typename Function> void expectInvalidArgument(Function function, const std::string& message) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    } catch (const std::exception& exception) {
        throw std::runtime_error(message + ": unexpected exception: " + exception.what());
    }

    throw std::runtime_error(message + ": expected std::invalid_argument");
}

const std::vector<std::vector<double>>& binaryLogicInputs() {
    static const std::vector<std::vector<double>> inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    return inputs;
}

void expectLearnsLogicGate(const std::string& name, const std::vector<double>& labels) {
    Perceptron perceptron(2, 0.001);
    const std::vector<std::vector<double>>& inputs = binaryLogicInputs();

    perceptron.train(inputs, labels, 25);

    for (std::size_t i = 0; i < inputs.size(); i++) {
        expect(perceptron.predict(inputs[i]) == labels[i], name + ": prediction should match target label");
    }
}

struct Point {
    double x = 0.0;
    double y = 0.0;
};

double crossProduct(const Point& origin, const Point& first, const Point& second) {
    return (first.x - origin.x) * (second.y - origin.y) - (first.y - origin.y) * (second.x - origin.x);
}

bool hasOppositeOrientationOrTouches(double first, double second) {
    return (first <= 0.0 && second >= 0.0) || (first >= 0.0 && second <= 0.0);
}

bool lineSegmentsIntersect(const Point& firstStart, const Point& firstEnd, const Point& secondStart,
                           const Point& secondEnd) {
    const double firstSide = crossProduct(firstStart, firstEnd, secondStart);
    const double secondSide = crossProduct(firstStart, firstEnd, secondEnd);
    const double thirdSide = crossProduct(secondStart, secondEnd, firstStart);
    const double fourthSide = crossProduct(secondStart, secondEnd, firstEnd);

    return hasOppositeOrientationOrTouches(firstSide, secondSide) &&
           hasOppositeOrientationOrTouches(thirdSide, fourthSide);
}

void learnsLinearlySeparableLogicGates() {
    expectLearnsLogicGate("AND", {0, 0, 0, 1});
    expectLearnsLogicGate("OR", {0, 1, 1, 1});
    expectLearnsLogicGate("NAND", {1, 1, 1, 0});
    expectLearnsLogicGate("NOR", {1, 0, 0, 0});
}

void xorClassesAreNotLinearlySeparable() {
    const Point positiveA{0.0, 1.0};
    const Point positiveB{1.0, 0.0};
    const Point negativeA{0.0, 0.0};
    const Point negativeB{1.0, 1.0};

    expect(lineSegmentsIntersect(positiveA, positiveB, negativeA, negativeB),
           "XOR positive and negative convex hulls intersect, so one line cannot separate them");
}

void rejectsInvalidConstructorArguments() {
    expectInvalidArgument([] { Perceptron perceptron(0, 0.001); }, "reject zero feature count");
    expectInvalidArgument([] { Perceptron perceptron(2, 0.0); }, "reject zero learning rate");
    expectInvalidArgument([] { Perceptron perceptron(2, -0.1); }, "reject negative learning rate");
}

void rejectsInvalidTrainingData() {
    Perceptron perceptron(2, 0.001);
    const std::vector<std::vector<double>> inputs = {{0, 0}, {1, 1}};
    const std::vector<double> labels = {0, 1};

    expectInvalidArgument([&] { perceptron.train({}, {}, 1); }, "reject empty training data");
    expectInvalidArgument([&] { perceptron.train(inputs, {1}, 1); }, "reject mismatched labels");
    expectInvalidArgument([&] { perceptron.train({{1}}, {1}, 1); }, "reject wrong input dimension");
    expectInvalidArgument([&] { perceptron.train(inputs, {0, 2}, 1); }, "reject non-binary label");
    expectInvalidArgument([&] { perceptron.train(inputs, labels, 0); }, "reject zero epochs");
}

void rejectsInvalidPredictionInput() {
    Perceptron perceptron(2, 0.001);

    expectInvalidArgument([&] { perceptron.predict({1}); }, "reject short prediction input");
    expectInvalidArgument([&] { perceptron.predict({1, 0, 1}); }, "reject long prediction input");
}

template <typename Function> void expectOverflow(Function function, const std::string& message) {
    try {
        function();
    } catch (const std::overflow_error&) {
        return;
    }
    throw std::runtime_error(message + ": expected std::overflow_error");
}

void rejectsNonFiniteOperandsBeforeTraining() {
    for (const double value :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity()}) {
        expectInvalidArgument([&] { Perceptron model(1, value); }, "non-finite learning rate");
        Perceptron model(1, 1);
        expectInvalidArgument([&] { model.train({{1}, {value}}, {1, 1}, 1); }, "non-finite input");
        expectInvalidArgument([&] { model.train({{1}, {1}}, {1, value}, 1); }, "non-finite target");
        expectInvalidArgument([&] { model.predict({value}); }, "non-finite prediction input");
        expect(model.getWeights()[0] == 0 && model.getBias() == 0,
               "data validation must precede every update");
    }
}

void rejectsNonFiniteResultsAtomically() {
    const double largest = std::numeric_limits<double>::max();
    Perceptron model(1, 2);
    expectOverflow([&] { model.train({{largest}}, {1}, 1); }, "weight overflow");
    expect(model.getWeights()[0] == 0 && model.getBias() == 0, "failed update changed model");
    model.train({{1}}, {1}, 1);
    expect(model.predict({1}) == 1, "model remains trainable");
    expectOverflow([&] { model.predict({largest}); }, "overflow cannot become a prediction");
    expectOverflow([&] { model.decisionFunction({largest}); }, "score product overflow");

    Perceptron multi(2, 2);
    expectOverflow([&] { multi.train({{1, largest}}, {1}, 1); }, "second feature overflow");
    expect(multi.getWeights() == std::vector<double>{0, 0} && multi.getBias() == 0, "partial weight update");

    const double rate = largest * 0.75;
    Perceptron bias(1, rate);
    expectOverflow([&] { bias.train({{1}, {-1}}, {1, 1}, 1); }, "second update overflows bias");
    expect(bias.getWeights()[0] == rate && bias.getBias() == rate, "preserve exactly the first update");
    expectOverflow([&] { bias.decisionFunction({1}); }, "finite product overflows running score");

    Perceptron training(1, 1);
    expectOverflow([&] { training.train({{2}, {largest}}, {1, 1}, 1); }, "score overflow in training");
    expect(training.getWeights()[0] == 2 && training.getBias() == 1,
           "preserve preceding example on score error");
    Perceptron pocket(1, 1);
    expectOverflow([&] { pocket.train({{2}, {largest}}, {1, 1}, 1, TrainingMode::Pocket); },
                   "overflow evaluating a Pocket candidate");
    expect(pocket.getWeights()[0] == 0 && pocket.getBias() == 0, "discard unscorable Pocket candidate");
}

void exposesDecisionScores() {
    Perceptron model(1, 0.5);
    model.train({{1}}, {1}, 1);
    for (double x : {-2.0, -1.0, 0.0}) {
        const double score = model.decisionFunction({x});
        expect(score == 0.5 + 0.5 * x, "wrong decision score");
        expect(model.predict({x}) == (score > 0.0 ? 1 : 0), "score and prediction disagree");
    }
    expectInvalidArgument([&] { model.decisionFunction({}); }, "score checks dimensions");
    expectInvalidArgument([&] { model.decisionFunction({std::numeric_limits<double>::infinity()}); },
                          "score rejects non-finite features");
}

void reportsConvergenceAndTracesUpdates() {
    const auto& inputs = binaryLogicInputs();
    const std::vector<double> labels{0, 0, 0, 1};
    Perceptron plain(2, 0.001);
    Perceptron traced(2, 0.001);
    const auto baseline = plain.train(inputs, labels, 25);
    std::vector<TrainingStep> steps;
    const auto observe = [&](const TrainingStep& step) { steps.push_back(step); };
    const auto result = traced.train(inputs, labels, 25, TrainingMode::Standard, observe);
    expect(result.converged() && result.epochsRun() == 6 && result.updates() == 10, "AND convergence");
    expect(result.mistakesPerEpoch == std::vector<std::size_t>{1, 3, 3, 2, 1, 0}, "AND mistakes per pass");
    expect(result.mistakesPerEpoch == baseline.mistakesPerEpoch &&
               traced.getWeights() == plain.getWeights() && traced.getBias() == plain.getBias(),
           "tracing must preserve training");
    const auto& finish = result.finish;
    expect(finish.epoch == 6 && finish.sample == 4 && finish.errors == 0 && !finish.restored &&
               finish.weights == traced.getWeights() && finish.bias == traced.getBias(),
           "standard finish");
    expect(steps.size() == result.epochsRun() * inputs.size(), "trace must stop on convergence");
    const auto& positive = steps.at(3);
    expect(positive.epoch == 1 && positive.sample == 4 && positive.input == inputs[3] &&
               positive.error == 1 && positive.score == 0 && positive.prediction == 0 &&
               positive.target == 1 && positive.weightsAfter == std::vector<double>{0.001, 0.001} &&
               positive.biasAfter == 0.001,
           "trace of the first positive update");
    const auto& negative = steps.at(4);
    expect(negative.error == -1 && negative.biasBefore == 0.001 && negative.biasAfter == 0 &&
               negative.weightsBefore == negative.weightsAfter,
           "trace of a bias-only negative update");
    const auto& last = steps.back();
    expect(last.error == 0 && last.biasBefore == last.biasAfter && last.weightsBefore == last.weightsAfter,
           "correct predictions change nothing");
    steps.clear();
    expectInvalidArgument([&] { traced.train(inputs, {0, 0, 0, 2}, 10, TrainingMode::Standard, observe); },
                          "reject malformed data before tracing");
    expect(steps.empty(), "invalid data must produce no trace");

    Perceptron single(2, 0.001);
    const auto trial = single.train(inputs, {0, 1, 1, 0}, 25);
    expect(!trial.converged() && trial.epochsRun() == 25 && trial.updates() == 97, "XOR epoch limit");
}

void pocketKeepsEarliestBestState() {
    const auto& inputs = binaryLogicInputs();
    Perceptron tied(2, 0.001);
    const auto initial = tied.train(inputs, {0, 1, 1, 0}, 25, TrainingMode::Pocket).finish;
    expect(initial.epoch == 0 && initial.sample == 0 && initial.errors == 2 && initial.restored,
           "Pocket should identify the initial state on a tie");
    expect(tied.getWeights() == std::vector<double>{0, 0} && tied.getBias() == 0,
           "keep initial state on a tie");

    const std::vector<std::vector<double>> ordered{{0, 0}, {1, 1}, {0, 1}, {1, 0}};
    const std::vector<double> targets{0, 0, 1, 1};
    Perceptron standard(2, 0.001);
    Perceptron pocket(2, 0.001);
    standard.train(ordered, targets, 25);
    std::vector<TrainingStep> steps;
    const auto result = pocket.train(ordered, targets, 25, TrainingMode::Pocket,
                                     [&](const TrainingStep& step) { steps.push_back(step); });
    const auto& finish = result.finish;
    expect(steps.size() == 100 && steps.back().weightsAfter == standard.getWeights() &&
               steps.back().biasAfter == standard.getBias(),
           "observer must end on the last online step");
    expect(finish.epoch == 2 && finish.sample == 3 && finish.restored && finish.errors == 1,
           "incorrect Pocket selection");
    expect(finish.weights == steps.at(6).weightsAfter && finish.bias == steps.at(6).biasAfter &&
               finish.weights == pocket.getWeights() && finish.bias == pocket.getBias(),
           "Pocket replay finish");
    for (const auto& row : ordered) {
        double score = finish.bias;
        for (std::size_t i = 0; i < row.size(); ++i) {
            score += finish.weights[i] * row[i];
        }
        expect(score == pocket.decisionFunction(row) && (score > 0 ? 1.0 : 0.0) == pocket.predict(row),
               "replay and returned Pocket model disagree");
    }
    std::size_t finalErrors = 0;
    std::size_t bestErrors = 0;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        finalErrors += standard.predict(ordered[i]) != targets[i];
        bestErrors += pocket.predict(ordered[i]) != targets[i];
    }
    expect(!result.converged() && result.epochsRun() == 25, "Pocket must respect the epoch budget");
    expect(finalErrors == 2 && bestErrors == 1, "Pocket should catch the best state inside an epoch");

    Perceptron orGate(2, 0.001);
    const std::vector<double> labels{0, 1, 1, 1};
    const auto learned = orGate.train(inputs, labels, 25, TrainingMode::Pocket);
    expect(!learned.finish.restored && learned.finish.errors == 0, "Pocket already at the best state");
    expect(learned.converged() && learned.epochsRun() == 4, "Pocket should converge on OR");
    for (std::size_t i = 0; i < labels.size(); ++i) {
        expect(orGate.predict(inputs[i]) == labels[i], "Pocket lost the OR solution");
    }
}

void rendersDecisionBoundaryPlot() {
    Perceptron perceptron(2, 0.001);
    const std::vector<std::vector<double>> inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    const std::vector<double> labels = {0, 0, 0, 1};

    perceptron.train(inputs, labels, 10);

    DecisionBoundaryOptions options;
    options.xMin = -0.25;
    options.xMax = 1.25;
    options.yMin = -0.25;
    options.yMax = 1.25;
    options.width = 11;
    options.height = 7;

    DecisionBoundaryVisualizer visualizer(options);
    std::ostringstream output;
    visualizer.render(perceptron, inputs, labels, output);

    const std::string plot = output.str();
    const std::vector<std::string> plotRows = plotRowsBeforeLegend(plot);
    expect(rowsContain(plotRows, '.'), "plot rows should include class 0 region markers");
    expect(rowsContain(plotRows, '+'), "plot rows should include class 1 region markers");
    expect(rowsContain(plotRows, '#'), "plot rows should include boundary markers");
    expect(rowsContain(plotRows, '0'), "plot rows should include class 0 sample markers");
    expect(rowsContain(plotRows, '1'), "plot rows should include class 1 sample markers");
    expect(
        plot.find("Legend: . class 0, + class 1, # boundary, 0/1 correct targets, ! error, * shared cell") !=
            std::string::npos,
        "plot should include legend");
}

void placesSamplesOnNearestGridCell() {
    Perceptron perceptron(2, 0.001);
    perceptron.train({{0, 0}, {1, 1}}, {0, 1}, 10);

    DecisionBoundaryOptions options;
    options.xMin = 0.0;
    options.xMax = 1.0;
    options.yMin = 0.0;
    options.yMax = 1.0;
    options.width = 3;
    options.height = 3;

    DecisionBoundaryVisualizer visualizer(options);
    std::ostringstream output;
    visualizer.render(perceptron, {{0.49, 0.49}}, {1}, output);

    const std::vector<std::string> plotRows = plotRowsBeforeLegend(output.str());
    expect(plotRows.size() == 3, "nearest-cell plot should have three rows");
    expect(plotRows[1].size() == 3, "nearest-cell plot row should have three columns");
    expect(plotRows[1][1] == '1', "in-bounds sample should be placed on nearest grid cell");
}

void skipsSamplesOutsideVisualizationBounds() {
    Perceptron perceptron(2, 0.001);
    perceptron.train({{0, 0}, {1, 1}}, {0, 1}, 10);

    DecisionBoundaryOptions options;
    options.xMin = 0.0;
    options.xMax = 1.0;
    options.yMin = 0.0;
    options.yMax = 1.0;
    options.width = 3;
    options.height = 3;

    DecisionBoundaryVisualizer visualizer(options);
    std::ostringstream output;
    visualizer.render(perceptron, {{1.5, 0.5}}, {0}, output);

    const std::vector<std::string> plotRows = plotRowsBeforeLegend(output.str());
    expect(!rowsContain(plotRows, '0'), "out-of-bounds samples should be skipped");
}

void rejectsNonTwoFeaturePerceptronForVisualization() {
    Perceptron perceptron(3, 0.001);
    DecisionBoundaryVisualizer visualizer;
    std::ostringstream output;

    expectInvalidArgument([&] { visualizer.render(perceptron, {{0, 0}}, {0}, output); },
                          "reject non-2D perceptron visualization");
}

void rejectsInvalidVisualizationOptions() {
    Perceptron perceptron(2, 0.001);
    std::ostringstream output;

    DecisionBoundaryOptions reversedBounds;
    reversedBounds.xMin = 1.0;
    reversedBounds.xMax = 0.0;
    expectInvalidArgument(
        [&] {
            DecisionBoundaryVisualizer visualizer(reversedBounds);
            visualizer.render(perceptron, {{0, 0}}, {0}, output);
        },
        "reject reversed x bounds");

    DecisionBoundaryOptions nonFiniteBounds;
    nonFiniteBounds.yMax = std::numeric_limits<double>::infinity();
    expectInvalidArgument(
        [&] {
            DecisionBoundaryVisualizer visualizer(nonFiniteBounds);
            visualizer.render(perceptron, {{0, 0}}, {0}, output);
        },
        "reject non-finite bounds");

    DecisionBoundaryOptions narrowGrid;
    narrowGrid.width = 1;
    expectInvalidArgument(
        [&] {
            DecisionBoundaryVisualizer visualizer(narrowGrid);
            visualizer.render(perceptron, {{0, 0}}, {0}, output);
        },
        "reject grid width less than 2");

    DecisionBoundaryOptions shortGrid;
    shortGrid.height = 1;
    expectInvalidArgument(
        [&] {
            DecisionBoundaryVisualizer visualizer(shortGrid);
            visualizer.render(perceptron, {{0, 0}}, {0}, output);
        },
        "reject grid height less than 2");
}

void rejectsInvalidVisualizationSamples() {
    Perceptron perceptron(2, 0.001);
    const std::vector<std::vector<double>> inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    const std::vector<double> labels = {0, 0, 0, 1};
    perceptron.train(inputs, labels, 10);

    DecisionBoundaryVisualizer visualizer;
    std::ostringstream output;

    expectInvalidArgument([&] { visualizer.render(perceptron, {{0, 0}}, {0, 1}, output); },
                          "reject mismatched visualization labels");
    expectInvalidArgument([&] { visualizer.render(perceptron, {{0}}, {0}, output); },
                          "reject one-dimensional visualization sample");
    expectInvalidArgument([&] { visualizer.render(perceptron, {{0, 0, 0}}, {0}, output); },
                          "reject three-dimensional visualization sample");
    expectInvalidArgument(
        [&] { visualizer.render(perceptron, {{std::numeric_limits<double>::quiet_NaN(), 0}}, {0}, output); },
        "reject non-finite visualization sample");
    expectInvalidArgument([&] { visualizer.render(perceptron, {{0, 0}}, {2}, output); },
                          "reject non-binary visualization label");
}

void rendersConstantModels() {
    DecisionBoundaryVisualizer visualizer;
    for (double target : {0.0, 1.0}) {
        Perceptron model(2, 1.0);
        std::ostringstream initial;
        visualizer.render(model, {}, {}, initial);
        expect(initial.str().find("Constant class 0") != std::string::npos, "zero scores are class zero");
        const std::vector<double> labels(4, target);
        model.train(binaryLogicInputs(), labels, 10);
        std::ostringstream output;
        visualizer.render(model, binaryLogicInputs(), labels, output);
        const auto rows = plotRowsBeforeLegend(output.str());
        expect(rowsContain(rows, target == 1 ? '+' : '.'), "wrong constant region");
        expect(!rowsContain(rows, '#') && !rowsContain(rows, '!'), "flat model has no line or errors");
        std::ostringstream svg;
        visualizer.renderSvg({model, binaryLogicInputs(), labels}, svg);
        expect(svg.str().find("<line class=\"boundary\"") == std::string::npos, "constant SVG has no line");
        expect((svg.str().find("<polygon") != std::string::npos) == (target == 1), "wrong constant SVG fill");
    }
}

void marksActualErrorsAndPreservesCollisions() {
    const auto& inputs = binaryLogicInputs();
    const std::vector<double> targets{0, 1, 1, 0};
    Perceptron model(2, 0.001);
    model.train(inputs, targets, 25);
    DecisionBoundaryVisualizer plot({0, 1, 0, 1, 5, 3});
    std::ostringstream output;
    plot.render(model, inputs, targets, output);
    const auto rows = plotRowsBeforeLegend(output.str());
    expect(rows.size() == 3 && rows[0] == "1+++0" && rows[2] == "!+++!", "wrong corners on a 5 by 3 plot");
    expect(output.str().find("! (1, 0) target 1, predicted 0") != std::string::npos, "explain the error");
    std::ostringstream close;
    plot.render(model, {{0.99, 0}}, {1}, close);
    expect(plotRowsBeforeLegend(close.str())[2][4] == '1', "use sample prediction before rounding to x=1");
    std::ostringstream shared;
    plot.render(model, {{1, 0}, {0.99, 0}, {0, 1}, {0, 1}}, {1, 1, 1, 1}, shared);
    const auto cells = plotRowsBeforeLegend(shared.str());
    expect(cells[2][4] == '!' && cells[0][0] == '*', "mark duplicates and keep earlier errors visible");
}

void rendersDeterministicSvg() {
    const auto& inputs = binaryLogicInputs();
    const std::vector<double> targets{0, 1, 1, 0};
    Perceptron model(2, 0.001);
    model.train(inputs, targets, 25);
    DecisionBoundaryVisualizer plot;
    std::ostringstream first;
    std::ostringstream second;
    plot.renderSvg({model, inputs, targets}, first);
    plot.renderSvg({model, inputs, targets}, second);
    const auto svg = first.str();
    expect(svg == second.str() && svg.find("<svg ") == 0 && svg.find("</svg>") != std::string::npos,
           "expected a repeatable SVG document");
    expect(svg.find("translate(162.000 342.000)") != std::string::npos, "project input 00");
    expect(svg.find("<line class=\"boundary\" x1=\"378.000\" y1=\"396.000\" x2=\"378.000\" y2=\"72.000\"") !=
               std::string::npos,
           "expected vertical separator at x=1");
    expect(svg.find("class=\"miss\"") != std::string::npos && svg.find("2/4 correct") != std::string::npos,
           "show errors and accuracy in SVG");
    expectInvalidArgument([&] { plot.renderSvg({Perceptron(3, 1), inputs, targets}, first); },
                          "SVG input width");
    expectInvalidArgument(
        [&] { DecisionBoundaryVisualizer({1, 1, 0, 1, 5, 3}).renderSvg({model, inputs, targets}, first); },
        "SVG invalid bounds");
    const std::vector<std::vector<double>> hidden{{0, 1}, {1, 1}, {1, 1}, {1, 0}};
    const DecisionPlot original{model, inputs, targets};
    std::ostringstream invalid;
    expectInvalidArgument([&] { plot.renderXorSvg(original, original, invalid); }, "wrong hidden mapping");
    expectInvalidArgument(
        [&] { plot.renderXorSvg({model, inputs, {0, 1, 1, 1}}, {model, hidden, {0, 1, 1, 1}}, invalid); },
        "wrong XOR labels");
    expectInvalidArgument(
        [&] {
            plot.renderXorSvg({model, {{0, 0}, {0, 1}, {0, 1}, {1, 1}}, targets}, {model, hidden, targets},
                              invalid);
        },
        "duplicate XOR input");
    expectInvalidArgument([&] { plot.renderXorSvg({model, {{0, 0}}, {0}}, {model, {{0, 1}}, {0}}, invalid); },
                          "partial XOR table");
    expect(invalid.str().empty(), "invalid XOR panels emitted a misleading diagram");
    expectInvalidArgument([&] { plot.renderSvg({model, inputs, {0, 1}}, first); }, "SVG label count");
}
} // namespace

int main() {
    try {
        learnsLinearlySeparableLogicGates();
        xorClassesAreNotLinearlySeparable();
        rejectsInvalidConstructorArguments();
        rejectsInvalidTrainingData();
        rejectsInvalidPredictionInput();
        rejectsNonFiniteOperandsBeforeTraining();
        rejectsNonFiniteResultsAtomically();
        exposesDecisionScores();
        reportsConvergenceAndTracesUpdates();
        pocketKeepsEarliestBestState();
        rendersDecisionBoundaryPlot();
        placesSamplesOnNearestGridCell();
        skipsSamplesOutsideVisualizationBounds();
        rejectsNonTwoFeaturePerceptronForVisualization();
        rejectsInvalidVisualizationOptions();
        rejectsInvalidVisualizationSamples();
        rendersConstantModels();
        marksActualErrorsAndPreservesCollisions();
        rendersDeterministicSvg();
    } catch (const std::exception& exception) {
        std::cerr << "Test failed: " << exception.what() << '\n';
        return 1;
    }

    std::cout << "All perceptron tests passed\n";
    return 0;
}
