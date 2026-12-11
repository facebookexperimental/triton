"""``wave_uniform_i32`` and the launch options it needs: an extern function from the LLVM library ``sched_barrier.ll``
(package data) that wraps ``llvm.amdgcn.readfirstlane``, so a value is known to be wave-uniform (in an SGPR)."""

from pathlib import Path

import triton.language as tl

_SCHED_LIBRARY_NAME = "tokenspeed_sched"
_READFIRSTLANE_SYMBOL = "__tokenspeed_sched_readfirstlane_i32"
_SCHED_LIBRARY_PATH = str(Path(__file__).with_name("sched_barrier.ll"))


def sched_compile_options() -> dict:
    """Launch options for kernels that use :func:`wave_uniform_i32`."""
    return {"extern_libs": {_SCHED_LIBRARY_NAME: _SCHED_LIBRARY_PATH}}


@tl.core.extern
def wave_uniform_i32(value, _semantic):
    """Lane 0's int32 ``value``, marked wave-uniform (in an SGPR): ``llvm.amdgcn.readfirstlane``."""
    return tl.core.extern_elementwise(
        _SCHED_LIBRARY_NAME,
        _SCHED_LIBRARY_PATH,
        [value],
        {(tl.int32, ): (_READFIRSTLANE_SYMBOL, tl.int32)},
        is_pure=True,
        _semantic=_semantic,
    )
