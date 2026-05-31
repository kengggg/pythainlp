# SPDX-FileCopyrightText: 2016-2026 PyThaiNLP Project
# SPDX-FileType: SOURCE
# SPDX-License-Identifier: Apache-2.0
"""Unit test suite for the Apple MLX attacut-c port (PoC).

These tests require the `mlx-bench` optional dependency group, which pulls in:
- mlx (Apple Silicon only)
- attacut
- torch
- numpy

These tests are NOT run in automated CI workflows due to:
- Apple-Silicon-only `mlx` runtime
- Large PyTorch dependency for the CPU baseline + weight extraction

These tests are kept for manual local benchmarking and may be run in a
dedicated workflow if MLX ever moves from PoC to a supported backend.
"""

from unittest import TestLoader, TestSuite

# Names of module to be tested
test_packages: list[str] = [
    "tests.noauto_mlx.testn_convert_weights",
    "tests.noauto_mlx.testn_model_mlx",
    "tests.noauto_mlx.testn_tokenizer_mlx",
    "tests.noauto_mlx.testn_parity",
]


def load_tests(
    loader: TestLoader, standard_tests: TestSuite, pattern: str
) -> TestSuite:
    """Load test protocol
    See: https://docs.python.org/3/library/unittest.html#id1
    """
    suite = TestSuite()
    for test_package in test_packages:
        tests = loader.loadTestsFromName(test_package)
        suite.addTests(tests)
    return suite


if __name__ == "__main__":
    from unittest import main

    main()
