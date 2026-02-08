# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

UniRA (Unified Array) is a Python library that provides a unified array interface across NumPy, Numba, and CUDA backends. It presents a NumPy-like API while enabling transparent device transfer via `.to(device='cpu')` / `.to(device='gpu')` similar to PyTorch. OpenCL support may be added in the future.

## Key Design Decisions

- **First-class backends**: NumPy (CPU), Numba (JIT CPU), CUDA (GPU). OpenCL is future work.
- **Memory model**: UniRA owns its memory. Data is copied in on construction, not zero-copy wrapped.
- **API scope**: Grow organically — start minimal, add operations as driven by real usage.
- **NumPy-like API**: Operations should mirror NumPy naming and semantics.
- **Device transfer**: PyTorch-style `.to()` for moving arrays between devices.
- **Consistent RNG**: Identical random number generation across all backends (same seed → same results regardless of device).
- **Scipy on GPU**: Implement scipy functions (inverse CDF, beta distribution, etc.) missing from Numba/CUDA.
- **Fix NumPy pain points**: Explicit copy/view semantics for slicing. Named axes design TBD.

## Build & Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"          # editable install with dev dependencies
pip install build twine           # for packaging

python -m build                   # build sdist + wheel
python -m pytest tests/           # run all tests
python -m pytest tests/test_foo.py::test_bar  # run single test
```

## Architecture

- `src/unira/` — main package (src layout)
- UniRA arrays own their data and delegate operations to the active backend (NumPy, Numba, or CUDA)
- Backend implementations should be isolated so that missing backends (e.g., no GPU) degrade gracefully
- Numba and CUDA are optional dependencies; the library must work with NumPy alone
