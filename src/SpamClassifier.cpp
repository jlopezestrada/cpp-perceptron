#include "SpamClassifier.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <istream>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace spam {
namespace {
using Row = std::vector<double>;

std::string normalize(std::string_view message) {
    std::string text;
    bool space = false;
    for (char c : message) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f') {
            space = !text.empty();
            continue;
        }
        if (space) {
            text += ' ';
            space = false;
        }
        text += c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    }
    return text;
}

struct Signal {
    std::string_view name;
    bool present;
};

// Keep each name next to its definition. A signal supplies one input bit.
// Only the fitted weights determine the direction and size of its influence.
std::vector<Signal> extract(std::string_view text) {
    std::vector<std::string_view> words;
    std::size_t run = 0;
    std::size_t longestRun = 0;
    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c >= '0' && c <= '9') {
            longestRun = std::max(longestRun, ++run);
        } else {
            run = 0;
        }
        if (c < 'a' || c > 'z') {
            if (start < i) {
                words.push_back(text.substr(start, i - start));
            }
            start = i + 1;
        }
    }
    if (start < text.size()) {
        words.push_back(text.substr(start));
    }
    const auto has = [&](std::initializer_list<std::string_view> terms) {
        return std::any_of(terms.begin(), terms.end(), [&](std::string_view word) {
            return std::find(words.begin(), words.end(), word) != words.end();
        });
    };
    const auto contains = [&](std::string_view value) { return text.find(value) != std::string_view::npos; };

    return {
        {"link", contains("http://") || contains("https://") || contains("www.") || contains(".com") ||
                     contains(".net") || contains(".co.uk") || contains(".biz")},
        {"currency", contains("$") || contains(u8"\u00a3") || contains(u8"\u20ac") ||
                         has({"gbp", "pounds", "dollars", "usd"})},
        {"number-in-text", longestRun >= 7 && words.size() >= 5},
        {"short-code", (longestRun == 5 || longestRun == 6) && words.size() >= 4},
        {"long-message", text.size() >= 120},
        {"exclamation", contains("!")},
        {"question", contains("?")},
        {"prize", has({"prize", "prizes", "reward", "rewards", "jackpot", "lottery"})},
        {"winner", has({"win", "winner", "won", "winning"})},
        {"congratulations", has({"congrats", "congratulations"})},
        {"claim", has({"claim", "redeem"})},
        {"cash", has({"cash", "bonus"})},
        {"free", has({"free", "freemsg", "freephone"})},
        {"promotion", has({"offer", "offers", "sale", "discount", "deal", "voucher", "coupon", "gift"})},
        {"exclusive", has({"exclusive", "selected", "guaranteed", "eligible", "awarded", "award"})},
        {"urgent", has({"urgent", "immediately", "limited", "expires", "hurry", "final"})},
        {"now", has({"now", "today"})},
        {"click", has({"click", "clicking", "visit", "tap"})},
        {"call", has({"call", "dial", "ring"})},
        {"reply", has({"reply", "send", "respond"})},
        {"text", has({"txt", "text", "sms", "txts"})},
        {"mobile", has({"mobile", "mob", "nokia", "phone", "handset"})},
        {"opt-out", has({"stop", "unsubscribe", "optout"})},
        {"billing", has({"charged", "charge", "cost", "rate", "rates", "subscription", "weekly", "pmin"})},
        {"service", has({"service", "services", "customer", "helpline", "contact"})},
        {"account", has({"account", "verify", "password", "login", "suspended"})},
        {"entertainment", has({"ringtones", "ringtone", "tones", "quiz", "games", "dating", "chat"})},
        {"first-person", has({"i", "me", "my", "we", "our", "us"})},
        {"plans", has({"meeting", "lunch", "home", "tonight", "tomorrow", "dinner", "later", "work"})},
        {"conversation", has({"hey", "ok", "okay", "thanks", "sorry", "yeah", "lol", "mum", "dad"})}};
}

Row encode(const std::vector<Signal>& signals) {
    Row row;
    row.reserve(signals.size());
    for (const auto& signal : signals) {
        row.push_back(signal.present ? 1.0 : 0.0);
    }
    return row;
}

struct Example {
    Row input;
    double label;
};

double ratio(std::size_t numerator, std::size_t denominator) {
    return denominator == 0 ? 0.0 : static_cast<double>(numerator) / static_cast<double>(denominator);
}
} // namespace

std::size_t Evaluation::total() const {
    return truePositives + falsePositives + trueNegatives + falseNegatives;
}

double Evaluation::accuracy() const {
    return ratio(truePositives + trueNegatives, total());
}

double Evaluation::precision() const {
    return ratio(truePositives, truePositives + falsePositives);
}

double Evaluation::recall() const {
    return ratio(truePositives, truePositives + falseNegatives);
}

double Evaluation::f1() const {
    return ratio(2 * truePositives, 2 * truePositives + falsePositives + falseNegatives);
}

TrainingReport train(std::istream& messages) {
    std::vector<Example> training;
    std::vector<Example> heldOut;
    std::unordered_map<std::string, bool> seen;
    std::array<std::size_t, 2> counts{};
    std::size_t duplicates = 0;
    std::string line;
    std::size_t lineNumber = 0;
    while (std::getline(messages, line)) {
        ++lineNumber;
        const auto tab = line.find('\t');
        const auto label = line.substr(0, tab);
        if (tab == std::string::npos || (label != "ham" && label != "spam")) {
            throw std::invalid_argument("Expected ham or spam followed by a tab on line " +
                                        std::to_string(lineNumber));
        }
        const bool isSpam = label == "spam";
        const auto text = normalize(std::string_view(line).substr(tab + 1));
        if (text.empty()) {
            throw std::invalid_argument("Empty message on line " + std::to_string(lineNumber));
        }
        const auto inserted = seen.emplace(text, isSpam);
        if (!inserted.second) {
            if (inserted.first->second != isSpam) {
                throw std::invalid_argument("Conflicting labels for duplicate on line " +
                                            std::to_string(lineNumber));
            }
            ++duplicates;
            continue;
        }

        // Split each class independently after deduplication, before learning any weights.
        auto& count = counts[isSpam ? 1 : 0];
        auto& split = count % 5 == 0 ? heldOut : training;
        ++count;
        split.push_back({encode(extract(text)), isSpam ? 1.0 : 0.0});
    }
    if (messages.bad() || !messages.eof()) {
        throw std::runtime_error("Could not read the labeled messages");
    }
    if (counts[0] < 2 || counts[1] < 2) {
        throw std::invalid_argument(
            "At least two distinct messages per class are needed for training and evaluation");
    }

    // One reproducible permutation avoids presenting all of one class together.
    std::mt19937 random(42);
    for (std::size_t n = training.size(); n > 1; --n) {
        std::swap(training[n - 1], training[random() % n]);
    }
    std::vector<Row> inputs;
    std::vector<double> labels;
    inputs.reserve(training.size());
    labels.reserve(training.size());
    for (auto& sample : training) {
        inputs.push_back(std::move(sample.input));
        labels.push_back(sample.label);
    }
    Perceptron model(inputs.front().size(), 1.0);
    auto result = model.train(inputs, labels, 10, TrainingMode::Pocket);

    Evaluation evaluation;
    for (const auto& example : heldOut) {
        const bool predictedSpam = model.predict(example.input) == 1;
        if (example.label == 1) {
            predictedSpam ? ++evaluation.truePositives : ++evaluation.falseNegatives;
        } else {
            predictedSpam ? ++evaluation.falsePositives : ++evaluation.trueNegatives;
        }
    }
    return {std::move(model), std::move(result), inputs.size(), duplicates, evaluation};
}

Prediction classify(const Perceptron& model, std::string_view message) {
    const auto text = normalize(message);
    if (text.empty()) {
        throw std::invalid_argument("Enter a non-empty message");
    }
    const auto signals = extract(text);
    const auto input = encode(signals);
    const auto decision = model.evaluate(input);
    Prediction result{decision.prediction == 1, decision.score, model.getBias(), {}};
    for (std::size_t i = 0; i < signals.size(); ++i) {
        if (signals[i].present) {
            result.active.push_back({signals[i].name, model.getWeights()[i]});
        }
    }
    return result;
}

void save(const Perceptron& model, std::ostream& output) {
    const auto schema = extract("");
    if (model.getWeights().size() != schema.size()) {
        throw std::invalid_argument("Model has the wrong number of SMS features");
    }
    output << "cpp-sms 1\n";
    for (const auto& signal : schema) {
        output << signal.name << '\n';
    }
    model.save(output);
}

Perceptron load(std::istream& input) {
    std::string kind;
    std::string version;
    if (!(input >> kind >> version) || kind != "cpp-sms" || version != "1") {
        throw std::runtime_error("Expected a cpp-sms version 1 model");
    }
    const auto schema = extract("");
    for (const auto& signal : schema) {
        std::string name;
        if (!(input >> name) || name != signal.name) {
            throw std::runtime_error("SMS feature names or order do not match this classifier");
        }
    }
    auto model = Perceptron::load(input);
    if (model.getWeights().size() != schema.size()) {
        throw std::runtime_error("Wrong feature count in SMS model");
    }
    return model;
}
} // namespace spam
