#ifndef DEMO_H
#define DEMO_H

#include <iosfwd>
#include <string_view>

namespace demo {
void runDemo(std::ostream& out, bool graphs = false);
void printTrace(std::ostream& out);
void printPocket(std::ostream& out);
void printFeatures(std::ostream& out);
void printOrders(std::ostream& out);
void explain(std::ostream& out, std::string_view circuit, std::string_view bits);
void exportReplay(std::ostream& out);
void printSurvey(std::ostream& out);
void printHalfAdder(std::ostream& out);
void printFullAdder(std::ostream& out);
void printSvg(std::ostream& out);
} // namespace demo

#endif
