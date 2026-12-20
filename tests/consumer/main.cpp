#include "LogicGates.h"

int main() {
    const logic::Gates gates;
    return gates.predictXor({1, 0}) == 1 && gates.predictXor({1, 1}) == 0 ? 0 : 1;
}
