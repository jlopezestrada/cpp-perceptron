#include "DecisionBoundaryVisualizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
struct Point {
    double x;
    double y;
};

constexpr double left = 108;
constexpr double top = 72;
constexpr double side = 324;

Point project(Point p, const DecisionBoundaryOptions& bounds) {
    return {left + side * ((p.x - bounds.xMin) / (bounds.xMax - bounds.xMin)),
            top + side * ((bounds.yMax - p.y) / (bounds.yMax - bounds.yMin))};
}

void drawRegions(const DecisionPlot& plot, const DecisionBoundaryOptions& bounds, std::ostream& out) {
    const std::array<Point, 4> corners{{{bounds.xMin, bounds.yMin},
                                        {bounds.xMax, bounds.yMin},
                                        {bounds.xMax, bounds.yMax},
                                        {bounds.xMin, bounds.yMax}}};
    std::array<double, 4> scores{};
    for (std::size_t i = 0; i < corners.size(); ++i) {
        scores[i] = plot.model.decisionFunction({corners[i].x, corners[i].y});
    }

    // Clip the rectangle to the positive half-plane. Interpolate on edges so a
    // vertical separator works exactly like a horizontal or oblique one.
    std::vector<Point> positive;
    std::vector<Point> boundary;
    const auto& weights = plot.model.getWeights();
    const bool constant = weights[0] == 0.0 && weights[1] == 0.0;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const auto j = (i + 1) % corners.size();
        const auto a = project(corners[i], bounds);
        if (scores[i] > 0.0 || (scores[i] == 0.0 && !constant)) {
            positive.push_back(a);
        }
        if (scores[i] == 0.0 && !constant) {
            boundary.push_back(a);
        }
        if ((scores[i] > 0 && scores[j] < 0) || (scores[i] < 0 && scores[j] > 0)) {
            const auto b = project(corners[j], bounds);
            const double scale = std::max(std::abs(scores[i]), std::abs(scores[j]));
            const double distanceA = std::abs(scores[i]) / scale;
            const double t = distanceA / (distanceA + std::abs(scores[j]) / scale);
            const Point cross{a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)};
            positive.push_back(cross);
            boundary.push_back(cross);
        }
    }

    out << R"(<rect x="108" y="72" width="324" height="324" fill="#e9effb"/>)" << '\n';
    if (positive.size() >= 3) {
        out << R"(<polygon fill="#d2f3e8" points=")";
        for (auto p : positive) {
            out << p.x << ',' << p.y << ' ';
        }
        out << "\"/>\n";
    }
    if (boundary.size() == 2) {
        out << "<line class=\"boundary\" x1=\"" << boundary[0].x << "\" y1=\"" << boundary[0].y << "\" x2=\""
            << boundary[1].x << "\" y2=\"" << boundary[1].y << "\"/>\n";
    }
}

void drawAxes(const DecisionBoundaryOptions& bounds, const char* xLabel, const char* yLabel,
              std::ostream& out) {
    for (int tick : {0, 1}) {
        if (bounds.xMin <= tick && tick <= bounds.xMax) {
            const double x = project({static_cast<double>(tick), bounds.yMin}, bounds).x;
            out << "<path class=\"guide\" d=\"M" << x << " 72v324\"/><text x=\"" << x << "\" y=\"420\">"
                << tick << "</text>\n";
        }
        if (bounds.yMin <= tick && tick <= bounds.yMax) {
            const double y = project({bounds.xMin, static_cast<double>(tick)}, bounds).y;
            out << "<path class=\"guide\" d=\"M108 " << y << "h324\"/><text x=\"88\" y=\"" << y + 6 << "\">"
                << tick << "</text>\n";
        }
    }
    out << R"(<rect x="108" y="72" width="324" height="324" fill="none" stroke="#90a5bb"/>)"
        << "<text class=\"axis\" x=\"270\" y=\"449\">" << xLabel << "</text>"
        << "<text class=\"axis\" transform=\"translate(54 234) rotate(-90)\">" << yLabel << "</text>\n";
}

void drawSamples(const DecisionPlot& plot, const DecisionBoundaryOptions& bounds, const DecisionPlot* sources,
                 std::ostream& out) {
    std::map<std::pair<double, double>, std::string> captions;
    for (std::size_t i = 0; i < plot.samples.size(); ++i) {
        const double x = plot.samples[i][0];
        const double y = plot.samples[i][1];
        if (x < bounds.xMin || x > bounds.xMax || y < bounds.yMin || y > bounds.yMax) {
            continue;
        }
        const auto p = project({x, y}, bounds);
        out << "<g class=\"sample\" transform=\"translate(" << p.x << ' ' << p.y << ")\">";
        if (plot.labels[i] == 0) {
            out << R"(<rect x="-10" y="-10" width="20" height="20" rx="3" fill="#2c5299"/>)";
        } else {
            out << R"(<circle r="11" fill="#007562"/>)";
        }
        if (plot.model.predict(plot.samples[i]) != plot.labels[i]) {
            out << R"(<circle class="miss" r="17"/>)";
        }
        out << "</g>\n";
        if (sources) {
            auto& text = captions[{x, y}];
            if (!text.empty()) {
                text += " + ";
            }
            text += sources->samples[i][0] == 0 ? '0' : '1';
            text += sources->samples[i][1] == 0 ? '0' : '1';
        }
    }
    for (const auto& entry : captions) {
        const auto p = project({entry.first.first, entry.first.second}, bounds);
        const bool right = p.x > left + side / 2;
        out << "<text class=\"caption\" text-anchor=\"" << (right ? "end" : "start") << "\" x=\""
            << p.x + (right ? -22 : 22) << "\" y=\"" << p.y + (p.y > top + side / 2 ? 28 : -17) << "\">"
            << entry.second << "</text>\n";
    }
}

void panel(const DecisionPlot& plot, const DecisionBoundaryOptions& bounds, const DecisionPlot* sources,
           const char* title, const char* xLabel, const char* yLabel, std::ostream& out) {
    std::size_t correct = 0;
    for (std::size_t i = 0; i < plot.samples.size(); ++i) {
        correct += plot.model.predict(plot.samples[i]) == plot.labels[i];
    }
    out << "<text class=\"heading\" x=\"36\" y=\"43\">" << title << "</text>\n";
    if (!plot.samples.empty()) {
        out << "<text class=\"accuracy\" x=\"504\" y=\"43\">" << correct << '/' << plot.samples.size()
            << " correct</text>\n";
    }
    drawRegions(plot, bounds, out);
    drawAxes(bounds, xLabel, yLabel, out);
    drawSamples(plot, bounds, sources, out);
}

void startSvg(std::ostringstream& out, bool comparison) {
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(3);
    const char* viewBox = comparison ? "0 0 1080 700" : "0 0 540 536";
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" role=\"img\" viewBox=\"" << viewBox << "\">\n"
        << "<title>" << (comparison ? "XOR in input space and hidden space" : "Perceptron decision boundary")
        << "</title>\n";
    out << R"svg(<style>
text { font: 18px system-ui, sans-serif; fill: #18304a; text-anchor: middle; }
.heading { font-size: 25px; font-weight: 700; text-anchor: start; }
.accuracy { font-weight: 600; text-anchor: end; }
.axis, .caption { font-weight: 650; }
.caption { paint-order: stroke; stroke: white; stroke-width: 4px; stroke-linejoin: round; }
.guide { stroke: #87a3b8; stroke-dasharray: 4 5; fill: none; }
.boundary { stroke: #192f4a; stroke-width: 3; }
.sample { stroke: #fff; stroke-width: 2; }
.miss { fill: none; stroke: #ce431f; stroke-width: 3; }
</style>
<rect width="100%" height="100%" fill="white"/>
)svg";
}

void legend(std::ostream& out) {
    out << R"svg(<g transform="translate(0 486)">
<rect x="25" y="-9" width="18" height="18" rx="3" fill="#2c5299"/><text x="88" y="6">Target 0</text>
<circle cx="158" r="10" fill="#007562"/><text x="212" y="6">Target 1</text>
<circle cx="281" r="11" class="miss"/><text x="326" y="6">Miss</text>
<path d="M383 0h24" stroke="#192f4a" stroke-width="3"/><text x="462" y="6">Boundary</text>
</g>
<text x="270" y="523">Blue predicts 0. Green predicts 1.</text>
)svg";
}
} // namespace

void DecisionBoundaryVisualizer::renderSvg(const DecisionPlot& plot, std::ostream& output) const {
    validate(plot);
    std::ostringstream svg;
    startSvg(svg, false);
    panel(plot, options, nullptr, "Decision boundary", "x", "y", svg);
    legend(svg);
    output << svg.str() << "</svg>\n";
}

void DecisionBoundaryVisualizer::renderXorSvg(const DecisionPlot& original, const DecisionPlot& hidden,
                                              std::ostream& output) const {
    validate(original);
    validate(hidden);
    if (original.labels.size() != 4 || original.labels != hidden.labels) {
        throw std::invalid_argument("the two XOR plots must refer to the same observations");
    }
    // The circuit and captions below describe a specific OR/NAND transformation.
    std::array<bool, 4> seen{};
    for (std::size_t i = 0; i < original.samples.size(); ++i) {
        const auto& row = original.samples[i];
        for (double bit : row) {
            if (bit != 0 && bit != 1) {
                throw std::invalid_argument("XOR input captions require binary values");
            }
        }
        const bool a = row[0] == 1;
        const bool b = row[1] == 1;
        const auto index = static_cast<std::size_t>(2 * row[0] + row[1]);
        if (seen[index] || original.labels[i] != (a != b ? 1.0 : 0.0) ||
            hidden.samples[i][0] != (a || b ? 1.0 : 0.0) || hidden.samples[i][1] != (a && b ? 0.0 : 1.0)) {
            throw std::invalid_argument("Expected each XOR input once with matching OR and NAND features");
        }
        seen[index] = true;
    }
    std::ostringstream svg;
    startSvg(svg, true);
    panel(original, options, &original, "Original inputs", "A", "B", svg);
    svg << "<path d=\"M540 27v420\" stroke=\"#d5dee8\"/><g transform=\"translate(540 0)\">\n";
    panel(hidden, options, &original, "Hidden features", "OR", "NAND", svg);
    svg << "</g><g transform=\"translate(270 -4)\">\n";
    legend(svg);
    svg << R"svg(</g>
<rect y="542" width="1080" height="158" fill="#132c46"/>
<g transform="translate(40 561)">
<path d="M54 26H168M54 94H168M54 26C110 26 110 94 168 94M54 94C110 94 110 26 168 26M272 26C319 26 314 53 358 53M272 94C319 94 314 67 358 67M458 60H523" fill="none" stroke="#96b9d1" stroke-width="3"/>
<g fill="#e9effb"><circle cx="28" cy="26" r="23"/><circle cx="28" cy="94" r="23"/></g>
<g fill="#b9eedc"><rect x="168" y="3" width="104" height="46" rx="12"/><rect x="168" y="71" width="104" height="46" rx="12"/></g>
<rect x="358" y="37" width="100" height="46" rx="12" fill="white"/>
<path d="M510 53l15 7-15 7z" fill="#96b9d1"/>
<g class="axis"><text x="28" y="33">A</text><text x="28" y="101">B</text><text x="220" y="33">OR</text>
<text x="220" y="101">NAND</text><text x="408" y="67">AND</text></g>
<text x="554" y="67" style="fill:white;font-weight:700">XOR</text>
<text x="640" y="37" style="text-anchor:start;fill:#b9eedc;font-weight:700">Four inputs, three hidden points</text>
<text x="640" y="69" style="text-anchor:start;fill:white">01 and 10 both become (1, 1).</text>
<text x="640" y="97" style="text-anchor:start;fill:white">One line can now isolate that point.</text>
</g>
</svg>
)svg";
    output << svg.str();
}
