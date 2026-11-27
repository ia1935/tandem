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


_CU = {}


def launch_host(ctx: int, stream: int):
    """Enqueue the C++ host-node function on a CUDA stream (captured into a graph during capture).
    Uses the driver API (libcuda is always present with the driver)."""
    import ctypes
    if "fn" not in _CU:
        lib = ctypes.CDLL("libcuda.so.1")
        f = lib.cuLaunchHostFunc
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        f.restype = ctypes.c_int
        _CU["fn"], _CU["ptr"] = f, ext().host_fn_ptr()
    rc = _CU["fn"](ctypes.c_void_p(stream), ctypes.c_void_p(_CU["ptr"]), ctypes.c_void_p(ctx))
    if rc != 0:
        raise RuntimeError(f"cuLaunchHostFunc failed: {rc}")
