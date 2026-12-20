#ifndef DEMO_H
#define DEMO_H

#include <iosfwd>

namespace demo {
void runDemo(std::ostream& out, bool graphs = false);
void printTrace(std::ostream& out);
void printPocket(std::ostream& out);
void printSurvey(std::ostream& out);
void printHalfAdder(std::ostream& out);
void printFullAdder(std::ostream& out);
void printSvg(std::ostream& out);
} // namespace demo

#endif
