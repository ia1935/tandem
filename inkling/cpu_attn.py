"""Loader for the C++ host-pool attention kernel (built once with torch's JIT extension builder)."""
import os

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        src = os.path.join(os.path.dirname(__file__), "csrc", "cpu_attn.cpp")
        _EXT = load(name="inkling_cpu_attn", sources=[src], verbose=False,
                    extra_cflags=["-O3", "-march=native", "-fopenmp", "-ffast-math"],
                    extra_ldflags=["-fopenmp"],
                    build_directory=_build_dir())
    return _EXT


def _build_dir():
    d = os.path.expanduser(os.environ.get("INKLING_BUILD", "~/inkling/build"))
    os.makedirs(d, exist_ok=True)
    return d
