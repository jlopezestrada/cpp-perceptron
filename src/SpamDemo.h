#ifndef SPAM_DEMO_H
#define SPAM_DEMO_H

#include <iosfwd>

namespace demo {
void printSpam(std::ostream& out, const char* modelPath, const char* message, std::istream& in);
void trainSpam(std::ostream& out, const char* inputPath, const char* outputPath);
} // namespace demo

#endif
