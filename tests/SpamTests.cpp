#include "SpamClassifier.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Error, typename Action> void expectError(Action action) {
    try {
        action();
    } catch (const Error& error) {
        check(*error.what() != '\0', "Expected an explanation for the error");
        return;
    }
    throw std::runtime_error("Invalid input accepted");
}

void checkExamples(const Perceptron& model) {
    const auto lunch = spam::classify(model, "Are you free for lunch tomorrow?");
    check(!lunch.isSpam && lunch.score == -3, "Lunch question");
    const auto ad = spam::classify(model, "Congratulations! You won a free prize. Claim now!");
    check(ad.isSpam && ad.score == 7, "Prize message");
    double total = ad.bias;
    for (const auto& signal : ad.active) {
        total += signal.weight;
    }
    check(total == ad.score, "Explanation does not add up");
    const auto shortQuestion = spam::classify(model, "Are you free now?");
    check(shortQuestion.isSpam && shortQuestion.score == 1, "Documented false positive");

    const auto tie = spam::classify(model, "  FREE\tfree\r\n");
    check(tie.active.size() == 1 && tie.active.front().feature == "free", "One bit per term group");
    check(tie.score == 0 && !tie.isSpam, "Zero is ham");
    check(spam::classify(model, "Freedom").active.empty(), "Matched a substring of a word");
    check(!spam::classify(model, "Please call 1234567890").isSpam, "Short phone number example");
    check(spam::classify(model, "http://example.org").isSpam, "Link signal");
    expectError<std::invalid_argument>([&] { spam::classify(model, " \t\r\n"); });
    expectError<std::invalid_argument>([] { spam::classify(Perceptron(2, 1), "Hello"); });
}

std::string serialize(const Perceptron& model) {
    std::ostringstream stream;
    spam::save(model, stream);
    return stream.str();
}

void checkFormat(const Perceptron& model) {
    const std::string saved = serialize(model);
    std::istringstream input(saved);
    const auto restored = spam::load(input);
    check(serialize(restored) == saved, "SMS round trip changed the model");
    checkExamples(restored);

    const auto reject = [](const std::string& value) {
        std::istringstream bad(value);
        expectError<std::runtime_error>([&] { spam::load(bad); });
    };
    const auto numeric = saved.find("cpp-perceptron");
    reject(saved.substr(numeric));
    reject("cpp-sms 2" + saved.substr(saved.find('\n')));
    reject("cpp-sms 1\ncurrency\nlink\n" + saved.substr(saved.find("number-in-text")));
    reject(saved.substr(0, numeric) + "cpp-perceptron 1 features 1 learning_rate 1 bias 0 weights 0");
    reject(saved.substr(0, saved.find("weights")));
    expectError<std::invalid_argument>([] { serialize(Perceptron(1, 1)); });
}

spam::TrainingReport fit(const std::string& data) {
    std::istringstream stream(data);
    return spam::train(stream);
}

void checkSplit() {
    // All training rows use either the plans bit or the prize bit, never both.
    const std::string rows = "ham\tDinner\r\nham\t DINNER  \r\nham\tLunch\nham\tMeeting\nham\tWork\n"
                             "spam\tPrize\nspam\tReward\nspam\tJackpot\nspam\tLottery\n";
    const auto good = fit("ham\tHome\nspam\tPrizes\n" + rows);
    check(good.trainingRows == 8 && good.duplicates == 1 && good.heldOut.total() == 2, "Split counts");
    check(good.heldOut.truePositives == 1 && good.heldOut.trueNegatives == 1, "Held-out predictions");
    // Change only the first example in each class. The evaluation must change, the model must stay fixed.
    const auto swapped = fit("ham\tPrizes\nspam\tHome\n" + rows);
    check(swapped.heldOut.falsePositives == 1 && swapped.heldOut.falseNegatives == 1, "Reversed labels");
    check(serialize(good.model) == serialize(swapped.model), "Evaluation data influenced training");
    const auto more = fit("ham\tHome\nspam\tPrizes\n" + rows + "ham\tLater\nspam\tRewards\n");
    check(more.trainingRows == 8 && more.heldOut.total() == 4, "Hold out every fifth row per class");
    check(serialize(more.model) == serialize(good.model), "Split after deduplication changed the model");
}

void checkBadData() {
    for (const auto* data : {"", "ham\tHello\nspam\tCash", "ham\tOne\nham\tTwo\n",
                             "ham\tOne\nspam\tTwo\nham\tOne\nspam\tThree\n"}) {
        expectError<std::invalid_argument>([&] { fit(data); });
    }
    const std::string valid = "ham\tHi there\nham\tHello\nspam\tPrize\nspam\tCash\n";
    for (const auto* row : {"other\tMessage", "spam bad delimiter", "ham\t  ", "spam\t HI   THERE "}) {
        expectError<std::invalid_argument>([&] { fit(valid + row); });
    }
    std::istringstream broken(valid);
    broken.setstate(std::ios::badbit);
    expectError<std::runtime_error>([&] { spam::train(broken); });
}

void checkMetrics() {
    const spam::Evaluation test{3, 1, 4, 2};
    check(test.total() == 10 && test.accuracy() == 0.7, "Accuracy");
    check(test.precision() == 0.75 && test.recall() == 0.6, "Precision or recall");
    check(std::abs(test.f1() - 2.0 / 3.0) < 1e-12, "F1");
    const spam::Evaluation empty;
    check(empty.accuracy() == 0 && empty.precision() == 0 && empty.recall() == 0 && empty.f1() == 0,
          "Undefined metrics should report zero");
}
} // namespace

int main(int argc, char* argv[]) {
    try {
        check(argc == 2, "Supply the bundled SMS model path");
        std::ifstream input(argv[1]);
        const auto model = spam::load(input);
        checkExamples(model);
        checkFormat(model);
        checkSplit();
        checkBadData();
        checkMetrics();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
