cmake_minimum_required(VERSION 3.16)

project(cpp_perceptron VERSION 1.0.0 LANGUAGES CXX)
set(CMAKE_CXX_EXTENSIONS OFF)

# A parent project gets just the two dependency-free C++ targets by default.
set(standalone OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(standalone ON)
    include(CTest)
endif()
option(PERCEPTRON_BUILD_DEMO "Build the command-line experiments" ${standalone})

function(enable_project_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -pedantic)
    endif()
endfunction()

add_library(perceptron src/Perceptron.cpp src/ModelIO.cpp)
target_compile_features(perceptron PUBLIC cxx_std_17)
target_include_directories(perceptron PUBLIC include)
enable_project_warnings(perceptron)

add_library(logic_gates src/LogicGates.cpp)
target_link_libraries(logic_gates PUBLIC perceptron)
enable_project_warnings(logic_gates)

if(PERCEPTRON_BUILD_DEMO OR (standalone AND BUILD_TESTING))
    add_library(perceptron_plots src/DecisionBoundaryVisualizer.cpp src/DecisionBoundarySvg.cpp)
    target_link_libraries(perceptron_plots PUBLIC perceptron)
    enable_project_warnings(perceptron_plots)

    add_library(spam_classifier src/SpamClassifier.cpp)
    target_link_libraries(spam_classifier PUBLIC perceptron)
    enable_project_warnings(spam_classifier)
    set(SMS_MODEL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/models/sms-v1.model")
endif()

if(PERCEPTRON_BUILD_DEMO)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SMS_MODEL_PATH}")
    file(READ "${SMS_MODEL_PATH}" SPAM_MODEL)
    configure_file(src/BundledSpam.h.in generated/BundledSpam.h @ONLY)

    add_executable(cpp-perceptron src/main.cpp src/Demo.cpp src/Replay.cpp src/SpamDemo.cpp)
    target_include_directories(cpp-perceptron PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(cpp-perceptron PRIVATE logic_gates perceptron_plots spam_classifier)
    enable_project_warnings(cpp-perceptron)
endif()

if(standalone AND BUILD_TESTING)
    function(perceptron_test target source library)
        add_executable(${target} tests/${source})
        target_link_libraries(${target} PRIVATE ${library})
        enable_project_warnings(${target})
        add_test(NAME ${target} COMMAND ${target} ${ARGN})
    endfunction()

    perceptron_test(perceptron_tests PerceptronTests.cpp perceptron_plots)
    perceptron_test(serialization_tests SerializationTests.cpp perceptron
                    "${CMAKE_CURRENT_BINARY_DIR}/round trip.model")
    perceptron_test(spam_tests SpamTests.cpp spam_classifier "${SMS_MODEL_PATH}")
    perceptron_test(circuit_tests CircuitTests.cpp logic_gates)

    add_test(NAME consumer_tests COMMAND "${CMAKE_COMMAND}"
        "-DGENERATOR=${CMAKE_GENERATOR}" "-DPLATFORM=${CMAKE_GENERATOR_PLATFORM}"
        "-DCOMPILER=${CMAKE_CXX_COMPILER}" "-DCONFIG=$<CONFIG>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/CheckConsumer.cmake")

    if(PERCEPTRON_BUILD_DEMO)
        add_test(NAME cli_tests COMMAND "${CMAKE_COMMAND}"
            "-DDEMO=$<TARGET_FILE:cpp-perceptron>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/CheckCLI.cmake")
        find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME replay_tests COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_replay.py" "$<TARGET_FILE:cpp-perceptron>")
        endif()
    endif()
endif()
