cmake_minimum_required(VERSION 3.16)

# Configure a real parent build from a copy with no models, plots or CLI sources.
set(root "${CMAKE_CURRENT_LIST_DIR}/..")
set(project "${CMAKE_CURRENT_BINARY_DIR}/consumer-test")
file(MAKE_DIRECTORY "${project}")
file(COPY "${CMAKE_CURRENT_LIST_DIR}/consumer/" DESTINATION "${project}")
foreach(path CMakeLists.txt include/Perceptron.h include/LogicGates.h
             src/ModelIO.cpp src/Perceptron.cpp src/LogicGates.cpp)
    configure_file("${root}/${path}" "${project}/perceptron/${path}" COPYONLY)
endforeach()

function(run_checked)
    execute_process(COMMAND ${ARGV} WORKING_DIRECTORY "${project}" RESULT_VARIABLE status)
    if(NOT "${status}" STREQUAL "0")
        message(FATAL_ERROR "Consumer command failed: ${ARGV}")
    endif()
endfunction()

if(NOT CONFIG)
    set(CONFIG Release)
endif()
if(PLATFORM)
    set(platform_args -A "${PLATFORM}")
endif()
run_checked("${CMAKE_COMMAND}" -G "${GENERATOR}" ${platform_args} -S . -B build
            "-DCMAKE_CXX_COMPILER=${COMPILER}" "-DCMAKE_BUILD_TYPE=${CONFIG}")
run_checked("${CMAKE_COMMAND}" --build build --config "${CONFIG}" --parallel 2)
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" -C "${CONFIG}" --output-on-failure --no-tests=error
                WORKING_DIRECTORY "${project}/build" RESULT_VARIABLE status)
if(NOT "${status}" STREQUAL "0")
    message(FATAL_ERROR "Failed to run the external consumer")
endif()
