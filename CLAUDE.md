# PyTorch Development Guide for AI Assistants

This document provides comprehensive guidance for AI assistants working on the PyTorch codebase. It covers codebase structure, development workflows, testing conventions, and key patterns.

## Table of Contents

- [Project Overview](#project-overview)
- [Codebase Structure](#codebase-structure)
- [Development Setup](#development-setup)
- [Building PyTorch](#building-pytorch)
- [Testing](#testing)
- [Code Generation and Operators](#code-generation-and-operators)
- [Coding Conventions](#coding-conventions)
- [Git Workflow](#git-workflow)
- [Common Tasks](#common-tasks)
- [Debugging Tips](#debugging-tips)
- [Key Terminology](#key-terminology)

## Project Overview

PyTorch is a Python package providing:
- Tensor computation (like NumPy) with strong GPU acceleration
- Deep neural networks built on a tape-based autograd system

**Language Split:**
- Python API layer for user-facing interfaces
- C++ backend for performance-critical operations
- CUDA/ROCm for GPU acceleration

**Build System:**
- Primary: CMake
- Package: setuptools (via pyproject.toml)
- Alternative: Bazel (for backwards compatibility)

**Python Support:** Python 3.10+

## Codebase Structure

### Main Directories

```
pytorch/
├── torch/              # Python API layer (user-facing)
│   ├── nn/            # Neural network modules
│   │   ├── modules/   # Layer implementations (Conv, Linear, etc.)
│   │   └── functional.py  # Functional API
│   ├── autograd/      # Automatic differentiation
│   ├── cuda/          # CUDA utilities
│   ├── distributed/   # Distributed training
│   ├── _inductor/     # TorchInductor compiler
│   ├── _dynamo/       # TorchDynamo JIT
│   ├── jit/           # TorchScript
│   └── testing/       # Testing utilities
│
├── aten/              # ATen: Core tensor library (C++)
│   ├── src/ATen/
│   │   ├── native/    # Operator implementations (CPU)
│   │   ├── native/cuda/  # CUDA implementations
│   │   └── native/transformers/  # Specialized ops
│   └── native_functions.yaml  # Operator schema definitions (16K+ lines)
│
├── c10/               # Core infrastructure (C++)
│   ├── core/          # Type system, Device, Allocator
│   ├── cuda/          # CUDA utilities
│   ├── util/          # Common utilities
│   └── macros/        # Compiler macros
│
├── torch/csrc/        # Python-C++ bindings
│   ├── autograd/      # Autograd engine
│   ├── jit/           # TorchScript implementation
│   ├── distributed/   # Distributed backends
│   └── api/           # C++ API (libtorch)
│
├── torchgen/          # Code generator (Python)
│   ├── gen.py         # Main generator
│   └── model.py       # Operator models
│
├── test/              # Test suite
│   ├── test_*.py      # Python unit tests
│   ├── cpp/           # C++ tests
│   └── distributed/   # Distributed tests
│
└── tools/             # Build and development tools
```

### Code Flow: Python → C++

```
User Code (Python)
    ↓
torch/ (Python API: torch.relu(), torch.nn.ReLU)
    ↓
torch/_C/ (C++ extension bindings)
    ↓
torch/csrc/ (Python-C++ bridge)
    ↓
aten/ (Dispatch to appropriate kernel)
    ↓
aten/src/ATen/native/ (CPU/CUDA implementation)
    ↓
c10/ (Core types and infrastructure)
```

## Development Setup

### Prerequisites

- Python 3.10 or later
- C++17 compatible compiler (gcc 9.4+ or clang)
- CUDA toolkit (optional, for GPU support)
- CMake 3.27+
- Ninja (recommended for faster builds)

### Installing from Source

```bash
# Clone repository
git clone https://github.com/pytorch/pytorch
cd pytorch
git submodule sync
git submodule update --init --recursive

# Install dependencies
pip install --group dev

# Build and install in development mode
python -m pip install --no-build-isolation -v -e .
```

**Important:** The `-e` flag creates an editable install. Changes to Python files take effect immediately, but C++ changes require rebuilding.

### Environment Variables for Build Configuration

```bash
# Debug build
DEBUG=1

# Debug symbols with optimizations
REL_WITH_DEB_INFO=1

# Disable components to speed up build
USE_CUDA=0              # Disable CUDA
USE_DISTRIBUTED=0       # Disable distributed
USE_MKLDNN=0           # Disable MKL-DNN
BUILD_TEST=0           # Skip C++ tests
USE_FBGEMM=0           # Disable FBGEMM
USE_NNPACK=0           # Disable NNPACK
USE_QNNPACK=0          # Disable QNNPACK
USE_XNNPACK=0          # Disable XNNPACK
USE_FLASH_ATTENTION=0  # Disable flash attention
USE_MEM_EFF_ATTENTION=0  # Disable memory efficient attention

# Example: Fast CPU-only debug build
DEBUG=1 USE_CUDA=0 USE_DISTRIBUTED=0 BUILD_TEST=0 \
  python -m pip install --no-build-isolation -v -e .
```

### Speed Up Builds

1. **Use Ninja**: `pip install ninja`
2. **Use CCache**: `sudo apt install ccache` (cache compilation artifacts)
3. **Use faster linker**: mold or lld (requires CMake 3.29+)
   ```bash
   CMAKE_LINKER_TYPE=MOLD python -m pip install --no-build-isolation -v -e .
   ```
4. **Precompiled headers**:
   ```bash
   USE_PRECOMPILED_HEADERS=1 python -m pip install --no-build-isolation -v -e .
   ```

### Incremental Builds

After initial setup, rebuild only changed components:

```bash
# Rebuild specific target
cd build
ninja torch_cpu  # or make torch_cpu

# Rebuild and reinstall
python -m pip install --no-build-isolation -v -e .
```

## Building PyTorch

### Full Build

```bash
python -m pip install --no-build-isolation -v -e .
```

### Partial Rebuild

If you only modified C++ code:

```bash
cd build
ninja <target_name>  # e.g., ninja torch_cpu
```

Common targets:
- `torch_cpu` - CPU library
- `torch_cuda` - CUDA library
- `test_<name>` - Specific test binary

### Clean Build

```bash
# Clean build artifacts
python setup.py clean

# Full clean (removes all untracked files)
git clean -xdf
git submodule deinit -f .
git submodule update --init --recursive
python -m pip install --group dev
python -m pip install --no-build-isolation -v -e .
```

## Testing

### Python Testing Framework

PyTorch uses a custom testing framework based on `unittest.TestCase`.

**Standard Test Pattern:**

```python
from torch.testing._internal.common_utils import run_tests, TestCase

class TestFeature(TestCase):
    def test_something(self):
        result = torch.some_op(torch.randn(5))
        expected = torch.tensor([...])
        # Use assertEqual for tensor comparison
        self.assertEqual(result, expected)

    def test_with_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        x = torch.randn(5).cuda()
        result = torch.some_op(x)
        self.assertEqual(result.device.type, 'cuda')

if __name__ == "__main__":
    run_tests()
```

**Key Points:**
- Always use `TestCase` from `torch.testing._internal.common_utils`
- Use `assertEqual()` for tensor equality (handles floating point comparison)
- Use `self.skipTest()` to skip tests conditionally
- Always include `if __name__ == "__main__": run_tests()`

### Running Tests

```bash
# Run entire test suite (NOT recommended)
python test/run_test.py

# Run specific test file
python test/test_torch.py

# Run specific test class
python test/test_torch.py TestTorch

# Run specific test method
python test/test_torch.py TestTorch.test_dir

# Using pytest (unofficial but useful)
pip install pytest
pytest test/test_nn.py -k Loss -v  # Run tests matching "Loss"
```

**Best Practice for Development:**
1. Create a standalone reproduction script first
2. Verify it demonstrates the bug/feature
3. Add test to appropriate test file following local conventions
4. Run ONLY the specific test you're working on

### C++ Testing

C++ tests use Google Test framework:

```bash
# Build test binary
cd build
ninja test_jit  # or make test_jit

# Run specific test
./build/bin/test_jit --gtest_filter=ContainerAliasingTest.MayContainAlias
```

### Linting

```bash
# Run lintrunner (preferred)
lintrunner -a  # auto-apply fixes

# Run make lint (runs all linters)
make lint

# Check specific files
flake8 $(git diff --name-only $(git merge-base --fork-point main))
```

**Note:** Do NOT run pre-commit hooks in CI environments as they may not be configured.

## Code Generation and Operators

PyTorch uses code generation to create operator implementations from YAML schemas.

### Operator Definition Flow

1. **Define schema** in `aten/native_functions.yaml`:
```yaml
- func: my_op(Tensor self, Scalar alpha) -> Tensor
  variants: function, method
  dispatch:
    CPU: my_op_cpu
    CUDA: my_op_cuda
  tags: pointwise
```

2. **Generate code** via `torchgen/`:
   - Parses `native_functions.yaml`
   - Generates C++ function signatures
   - Generates Python bindings
   - Generates dispatch logic

3. **Implement kernels** in `aten/src/ATen/native/`:
   - `MyOp.cpp` - CPU implementation
   - `cuda/MyOp.cu` - CUDA implementation

4. **Python API** automatically available:
   - `torch.my_op(tensor, alpha)`
   - `tensor.my_op(alpha)`

### Key Files for Operators

- `aten/native_functions.yaml` - Operator schemas (16,000+ lines)
- `aten/src/ATen/native/*.cpp` - CPU implementations
- `aten/src/ATen/native/cuda/*.cu` - CUDA implementations
- `torchgen/` - Code generation logic

### Dispatch System

PyTorch uses dynamic dispatch based on:
- Device type (CPU, CUDA, XPU, MPS, etc.)
- Tensor layout (Strided, Sparse, MKL-DNN, etc.)
- Autograd mode (requires_grad, inference)

See `aten/src/ATen/Dispatch.h` and `aten/src/ATen/Dispatch_v2.h` for implementation.

## Coding Conventions

### Python Code Style

- Follow PEP 8
- Line length: 80 characters for docstrings, 120 for code
- Use type hints where appropriate
- Use f-strings for formatting

### Docstring Format

Use Google-style docstrings:

```python
def my_function(x: Tensor, alpha: float = 1.0) -> Tensor:
    """Performs operation on tensor.

    Args:
        x (Tensor): Input tensor
        alpha (float, optional): Scaling factor. Default: 1.0

    Returns:
        Tensor: Output tensor

    Example:
        >>> x = torch.randn(5)
        >>> result = my_function(x, alpha=2.0)
    """
```

**Docstring Type Formatting Rules:**
- Capitalize: `Callable`, `Any`, `Iterable`, `Iterator`, `Generator`
- Lowercase: `list`, `tuple`, `dict`, `str`, `bool`, `int`, `float`
- Use `of` and `or` as delimiters: `list of int`, `str or int`
- Use `optional` after types: `int, optional`
- Square brackets for dict: `dict[str, int]`
- No plural types: `tuple of int` not `tuple of ints`

### C++ Code Style

- Use `clang-format` for automatic formatting
- Use `snake_case` for functions and variables
- Use `CamelCase` for classes
- Use `UPPER_CASE` for macros and constants
- Prefer `const` and `constexpr` where applicable
- Use namespace `at::` for ATen, `c10::` for c10

### API Macros

Windows requires explicit symbol export/import:

```cpp
// Use appropriate *_API macro for public symbols
TORCH_API void my_function();  // torch library
TORCH_CUDA_API void my_cuda_function();  // CUDA library
C10_API void my_core_function();  // c10 library
```

**Exception:** Do NOT use `*_API` for templated functions that should be instantiated at call site.

## Git Workflow

### Branch Naming

Development should occur on feature branches following the pattern:
- `claude/<description>-<session-id>` for AI assistant work
- `feature/<name>` for manual development
- `fix/<issue-number>` for bug fixes

### Making Commits

**IMPORTANT:** Only commit when explicitly requested by the user.

```bash
# Check status
git status
git diff  # see unstaged changes
git diff --staged  # see staged changes

# Stage changes
git add <files>

# Commit with descriptive message
git commit -m "$(cat <<'EOF'
Add feature X to improve Y

- Detail 1
- Detail 2
- Detail 3
EOF
)"

# Check commit
git log -1
git show
```

**Commit Message Guidelines:**
- First line: concise summary (50 chars)
- Blank line
- Detailed description (wrap at 72 chars)
- Focus on "why" not "what"
- Reference issue numbers if applicable

### Pushing Changes

```bash
# Push with upstream tracking
git push -u origin <branch-name>

# For network failures, retry with exponential backoff
# (max 4 retries: 2s, 4s, 8s, 16s)
```

**Important:** Branch names must start with `claude/` and match session ID for push to succeed.

### Creating Pull Requests

Use GitHub CLI:

```bash
# Check current changes
git log origin/main..HEAD
git diff origin/main...HEAD

# Create PR
gh pr create --title "Feature: Add X" --body "$(cat <<'EOF'
## Summary
- Change 1
- Change 2

## Test Plan
- [ ] Test case 1
- [ ] Test case 2
EOF
)"
```

**PR Guidelines:**
- Provide clear summary of changes
- Include test plan
- Reference related issues
- Ensure CI passes before requesting review

## Common Tasks

### Adding a New Operator

1. **Define in `aten/native_functions.yaml`:**
```yaml
- func: my_op(Tensor input, Scalar alpha=1.0) -> Tensor
  variants: function, method
  dispatch:
    CPU: my_op_cpu
    CUDA: my_op_cuda
```

2. **Implement CPU kernel in `aten/src/ATen/native/MyOp.cpp`:**
```cpp
#include <ATen/ATen.h>
#include <ATen/native/PointwiseOps.h>

namespace at::native {

Tensor my_op_cpu(const Tensor& input, const Scalar& alpha) {
  Tensor output = at::empty_like(input);
  // Implementation
  return output;
}

} // namespace at::native
```

3. **Implement CUDA kernel in `aten/src/ATen/native/cuda/MyOp.cu`:**
```cpp
#include <ATen/native/cuda/Loops.cuh>

namespace at::native {

Tensor my_op_cuda(const Tensor& input, const Scalar& alpha) {
  Tensor output = at::empty_like(input);
  // CUDA implementation
  return output;
}

} // namespace at::native
```

4. **Add tests in `test/test_ops.py`:**
```python
def test_my_op(self):
    x = torch.randn(5, 5)
    result = torch.my_op(x, alpha=2.0)
    expected = # ... compute expected result
    self.assertEqual(result, expected)
```

5. **Rebuild:**
```bash
python -m pip install --no-build-isolation -v -e .
```

### Modifying Existing Operator

1. Find implementation:
```bash
# Find in native_functions.yaml
grep "func: op_name" aten/native_functions.yaml

# Find C++ implementation
find aten/src/ATen/native -name "*OpName*"
```

2. Modify implementation file
3. Rebuild relevant library:
```bash
cd build
ninja torch_cpu  # for CPU changes
ninja torch_cuda  # for CUDA changes
```
4. Test changes:
```bash
python test/test_torch.py TestTorch.test_op_name
```

### Adding Python API

For pure Python functionality (no C++ required):

1. Add to appropriate module in `torch/`
2. Follow existing patterns in that module
3. Add comprehensive docstring
4. Add tests in `test/`
5. Update `torch/__init__.py` if adding new top-level function

### Debugging

#### Python Debugging

```bash
# Get C++ stack traces
TORCH_SHOW_CPP_STACKTRACES=1 python script.py

# Run with debugger
python -m pdb script.py
```

#### C++ Debugging with GDB

```bash
# Build with debug symbols
DEBUG=1 python -m pip install --no-build-isolation -v -e .

# Run with GDB
gdb --args python script.py

# Use pytorch-gdb helper (automatically loaded)
# Provides custom commands like torch-tensor-repr
```

#### CUDA Debugging

```bash
# Build with CUDA debug symbols
CUDA_DEVICE_DEBUG=1 DEBUG=1 python -m pip install --no-build-isolation -v -e .

# Use cuda-gdb
cuda-gdb --args python script.py

# Check for memory errors
cuda-memcheck python script.py
```

## Debugging Tips

### Common Build Issues

**Issue:** CMake can't find dependencies
```bash
# Solution: Set CMAKE_PREFIX_PATH
export CMAKE_PREFIX_PATH="${CONDA_PREFIX:-'$(dirname $(which conda))/../'}:${CMAKE_PREFIX_PATH}"
python -m pip install --no-build-isolation -v -e .
```

**Issue:** Ninja not found
```bash
# Solution: Install ninja
pip install ninja
```

**Issue:** Out of memory during build
```bash
# Solution: Limit parallel jobs
export MAX_JOBS=4
python -m pip install --no-build-isolation -v -e .
```

**Issue:** Changes not taking effect
```bash
# For Python changes: No rebuild needed (if using -e install)
# For C++ changes: Must rebuild
python -m pip install --no-build-isolation -v -e .

# Or for specific component:
cd build && ninja torch_cpu
```

### Test Failures

**Flaky tests in CI:**
- Check HUD (https://hud.pytorch.org) to see if failing upstream
- If yes, failure likely unrelated to your changes

**Test fails locally but should pass:**
- Ensure you're running from repository root
- Check if you need to rebuild: `python -m pip install --no-build-isolation -v -e .`
- Try clean build: `python setup.py clean`

### Performance Debugging

Use `py-spy` for profiling:

```bash
pip install py-spy

# Generate flame graph
py-spy record -o profile.svg --native -- python script.py

# Live profiling (htop-like)
py-spy top --native -- python script.py
```

For CUDA kernels, measure effective bandwidth:

```python
from torch.utils.benchmark import Timer

size = 1024
a = torch.randn(size).cuda()
torch.cuda.synchronize()

t = Timer(stmt="torch.relu(a)", globals=globals())
result = t.blocked_autorange()
print(f"Time: {result.median*1e6:.2f} μs")
```

## Key Terminology

See [GLOSSARY.md](GLOSSARY.md) for comprehensive terminology.

**Quick Reference:**
- **ATen**: A Tensor library - foundational tensor and math operations
- **Operation**: Unit of work (e.g., `aten::matmul`)
- **Kernel**: Implementation of an operation for specific device/dtype
- **Native Operation**: Built-in PyTorch operation
- **Dispatch**: Runtime selection of appropriate kernel
- **TorchScript**: JIT compiler and interpreter
- **Autograd**: Automatic differentiation system

**Code Organization Terms:**
- **Leaf Operation**: Basic operation with device-specific kernels
- **Composite/Compound Operation**: Operation built from other ops
- **Device Kernel**: Device-specific implementation
- **Dispatcher**: Routes operations to appropriate kernels
- **Backend**: Target platform (CPU, CUDA, MPS, etc.)

## Additional Resources

- **Contributing Guide**: [CONTRIBUTING.md](CONTRIBUTING.md) - Comprehensive developer documentation
- **Main README**: [README.md](README.md) - Project overview and installation
- **Agent Guidelines**: [AGENTS.md](AGENTS.md) - Special instructions for AI assistants
- **PyTorch Docs**: https://pytorch.org/docs
- **Developer Wiki**: https://github.com/pytorch/pytorch/wiki
- **Dev Infra Office Hours**: https://github.com/pytorch/pytorch/wiki/Dev-Infra-Office-Hours

## Quick Command Reference

```bash
# Build
python -m pip install --no-build-isolation -v -e .

# Test
python test/test_torch.py TestTorch.test_method_name

# Lint
lintrunner -a

# Clean
python setup.py clean

# Rebuild specific component
cd build && ninja torch_cpu

# Check status
git status
git diff

# Commit (use HEREDOC for multiline)
git commit -m "$(cat <<'EOF'
Title

Description
EOF
)"

# Push
git push -u origin branch-name

# Create PR
gh pr create --title "Title" --body "Description"
```

## Important Notes for AI Assistants

1. **Always read files before editing** - The Edit tool requires prior Read
2. **Use TodoWrite for tracking** - Break complex tasks into trackable steps
3. **Test incrementally** - Run specific tests, not entire suite
4. **Commit only when requested** - Never commit proactively
5. **Follow existing patterns** - Examine similar code in the repository
6. **Check AGENTS.md** - Contains special AI assistant instructions
7. **Validate before committing** - Run linter and relevant tests
8. **Use precise tool selection** - Use specialized tools over bash when available
9. **Request clarification** - Ask user if requirements are ambiguous
10. **Reference line numbers** - Use `file:line` format when discussing code

---

**Last Updated:** 2025-11-13
**PyTorch Version:** Main branch
