# Contributing to C++ Perceptron

Keep the learning rule in `src/Perceptron.cpp`, serialization in `src/ModelIO.cpp`, circuits in `src/LogicGates.cpp` and SMS features in `src/SpamClassifier.cpp`. Put console output in `src/Demo.cpp` or `src/SpamDemo.cpp` and argument handling in `src/main.cpp`. Use independent expected answers in the tests.

If you change how the [SMS features](docs/spam.md) are computed, update the schema version, retrain the model and check the worked examples. Use invented messages in tests. Keep the downloaded corpus and private messages out of Git.

## Build and test

From the repository root, use a Makefiles or Ninja build for the compilation database. On Windows the Visual Studio generator can still run the tests, but use Ninja for clang-tidy.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

See the [README](README.md#reproduce-the-figure) to regenerate the SVG when you intentionally change the plots.

If Python 3.8+ is installed, CTest also replays the JSON Lines export using an independent reader. The CLI test always compares the export with the committed reference. See [the replay format](docs/replay.md) before changing any fields. The consumer test builds a small separate CMake project from the core files alone.

## Run hosted checks manually

Pushes and pull requests do not start this build workflow. GitHub manages the repository's automatic CodeQL security scans separately. Go to [Actions → CI](https://github.com/jlopezestrada/cpp-perceptron/actions/workflows/ci.yml), choose **Run workflow** and select the branch. The default runs one Linux GCC job. Select **Run all four compiler builds plus formatting and static analysis** for release checks.

```sh
gh workflow run ci.yml --ref main
gh workflow run ci.yml --ref main -f full=true
```

The workflow uses standard hosted runners, read-only repository access and no artifact uploads or cache actions. It cancels an older run of the same profile on the same ref when another one starts.

## Check the C++ files

CI uses LLVM 18. On Ubuntu 24.04 the package names are `clang-format-18` and `clang-tidy-18`. If your executable names have no version suffix, use `clang-format` and `clang-tidy` after confirming the major version with `--version`.

Run the same checks as CI from the root using a shell with Git and xargs.

```sh
git ls-files -z -- '*.h' '*.cpp' | xargs -0 clang-format-18 --dry-run --Werror
git ls-files -z -- '*.cpp' | xargs -0 clang-tidy-18 -p build
```

[.clang-format](.clang-format) uses four spaces, a 110-column limit and attached braces. To apply the style to one file, run `clang-format-18 -i src/Perceptron.cpp` and inspect the diff. Keep repository-wide formatting changes separate from changes to the learning algorithm.

[.clang-tidy](.clang-tidy) selects checks for invalid memory use, incorrect arithmetic, use after move, avoidable copies and a few readability issues. Warnings from the enabled checks fail CI. Reconfigure CMake after adding sources so `build/compile_commands.json` includes them. Investigate diagnostics before suppressing them and explain any necessary exception at the point of use.
