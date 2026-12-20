cmake_minimum_required(VERSION 3.16)

project(cpp_perceptron LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

function(enable_project_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -pedantic)
    endif()
endfunction()

add_library(perceptron
    src/Perceptron.cpp
    src/ModelIO.cpp
    src/DecisionBoundaryVisualizer.cpp
    src/DecisionBoundarySvg.cpp
)
target_include_directories(perceptron PUBLIC include)
enable_project_warnings(perceptron)

add_library(logic_gates src/LogicGates.cpp)
target_link_libraries(logic_gates PUBLIC perceptron)
enable_project_warnings(logic_gates)

add_library(spam_classifier src/SpamClassifier.cpp)
target_link_libraries(spam_classifier PUBLIC perceptron)
enable_project_warnings(spam_classifier)

set(SMS_MODEL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/models/sms-v1.model")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SMS_MODEL_PATH}")
file(READ "${SMS_MODEL_PATH}" SPAM_MODEL)
configure_file(src/BundledSpam.h.in generated/BundledSpam.h @ONLY)

add_executable(cpp-perceptron src/main.cpp src/Demo.cpp src/SpamDemo.cpp)
target_include_directories(cpp-perceptron PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(cpp-perceptron PRIVATE logic_gates spam_classifier)
enable_project_warnings(cpp-perceptron)

enable_testing()

add_executable(perceptron_tests tests/PerceptronTests.cpp)
target_link_libraries(perceptron_tests PRIVATE perceptron)
enable_project_warnings(perceptron_tests)

add_test(NAME perceptron_tests COMMAND perceptron_tests)

add_executable(serialization_tests tests/SerializationTests.cpp)
target_link_libraries(serialization_tests PRIVATE perceptron)
enable_project_warnings(serialization_tests)
add_test(NAME serialization_tests COMMAND serialization_tests "${CMAKE_CURRENT_BINARY_DIR}/round trip.model")

add_executable(spam_tests tests/SpamTests.cpp)
target_link_libraries(spam_tests PRIVATE spam_classifier)
enable_project_warnings(spam_tests)
add_test(NAME spam_tests COMMAND spam_tests "${SMS_MODEL_PATH}")

add_executable(circuit_tests tests/CircuitTests.cpp)
target_link_libraries(circuit_tests PRIVATE logic_gates)
enable_project_warnings(circuit_tests)
add_test(NAME circuit_tests COMMAND circuit_tests)

add_test(NAME cli_tests COMMAND "${CMAKE_COMMAND}"
    "-DDEMO=$<TARGET_FILE:cpp-perceptron>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/CheckCLI.cmake")
