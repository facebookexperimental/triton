"""isort:skip_file"""

__version__ = '3.10.0+fb'

# ---------------------------------------
# Note: import order is significant here.

# submodules
from .runtime import (
    autotune,
    Config,
    heuristics,
    JITFunction,
    KernelInterface,
    reinterpret,
    TensorWrapper,
    OutOfResources,
    InterpreterError,
    MockTensor,
)
from .runtime.jit import constexpr_function, jit
from .runtime._async_compile import AsyncCompileMode, FutureKernel
from .compiler import compile, CompilationError
from .errors import TritonError
from .runtime._allocation import set_allocator

from . import language
from . import testing
from . import tools
from .runtime.stochastic_rounding import (
    SRStoreSpec,
    StochasticRoundingSpec,
    StochasticRoundingState,
    set_stochastic_rounding_provider,
    stochastic_rounding,
    triton_stochastic_rounding,
)
from . import knobs as _knobs

if _knobs.compilation.compile_trace:
    from .tools import compile_trace as _compile_trace
    _compile_trace.enable(_knobs.compilation.compile_trace)

must_use_result = language.core.must_use_result
aggregate = language.core._aggregate

__all__ = [
    "AsyncCompileMode",
    "aggregate",
    "autotune",
    "cdiv",
    "CompilationError",
    "compile",
    "Config",
    "constexpr_function",
    "FutureKernel",
    "heuristics",
    "InterpreterError",
    "jit",
    "JITFunction",
    "KernelInterface",
    "language",
    "MockTensor",
    "must_use_result",
    "next_power_of_2",
    "OutOfResources",
    "reinterpret",
    "runtime",
    "set_allocator",
    "SRStoreSpec",
    "StochasticRoundingSpec",
    "StochasticRoundingState",
    "set_stochastic_rounding_provider",
    "stochastic_rounding",
    "triton_stochastic_rounding",
    "TensorWrapper",
    "TritonError",
    "testing",
    "tools",
]

# -------------------------------------
# misc. utilities that  don't fit well
# into any specific module
# -------------------------------------


@constexpr_function
def cdiv(x: int, y: int):
    return (x + (y - 1)) // y


@constexpr_function
def next_power_of_2(n: int):
    """Return the smallest power of 2 greater than or equal to n"""
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    n += 1
    return n
