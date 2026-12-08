import os
import shutil
import subprocess
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def find_cuda():
    """Return (nvcc_path, cuda_home) if CUDA toolkit is available, else (None, None)."""
    if os.environ.get("VECTORFLOW_NO_CUDA", "").lower() in ("1", "true", "yes"):
        return None, None

    candidates = []
    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        candidates.append(Path(which_nvcc))

    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_var)
        if val:
            candidates.append(Path(val) / "bin" / "nvcc")

    candidates.extend([
        Path("/usr/local/cuda/bin/nvcc"),
        Path("/opt/cuda/bin/nvcc"),
    ])

    for nvcc in candidates:
        if nvcc.is_file() and os.access(nvcc, os.X_OK):
            cuda_home = nvcc.parent.parent
            return str(nvcc), str(cuda_home)
    return None, None


class CudaBuildExt(build_ext):
    """Build C++ extension and compile CUDA kernels with nvcc when available."""

    def build_extensions(self):
        nvcc, cuda_home = find_cuda()
        if nvcc:
            os.makedirs(self.build_temp, exist_ok=True)
            cuda_src = "src/cuda_ops.cu"
            cuda_obj = os.path.join(self.build_temp, "cuda_ops.o")
            cmd = [
                nvcc,
                "-O3",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-DUSE_CUDA",
                "-Iinclude",
                "-c",
                cuda_src,
                "-o",
                cuda_obj,
            ]
            print(f"[vectorflow] Compiling CUDA kernels: {' '.join(cmd)}")
            subprocess.check_call(cmd)

            cuda_include = os.path.join(cuda_home, "include")
            cuda_lib_candidates = [
                os.path.join(cuda_home, "lib64"),
                os.path.join(cuda_home, "lib"),
            ]
            cuda_libs = [p for p in cuda_lib_candidates if os.path.isdir(p)]

            for ext in self.extensions:
                ext.define_macros.append(("USE_CUDA", "1"))
                if os.path.isdir(cuda_include):
                    ext.include_dirs.append(cuda_include)
                ext.library_dirs.extend(cuda_libs)
                ext.libraries.append("cudart")
                ext.extra_objects.append(cuda_obj)
        else:
            print("[vectorflow] nvcc not found; building CPU-only C++ backend.")

        super().build_extensions()


extra_compile_args = ["/std:c++17", "/O2"] if os.name == "nt" else ["-std=c++17", "-O3", "-Wall", "-Wextra"]

core_module = Extension(
    "vectorflow._core",
    sources=[
        "src/matrix.cpp",
        "src/model.cpp",
        "src/python_bindings.cpp",
    ],
    include_dirs=["include"],
    language="c++",
    extra_compile_args=extra_compile_args,
)

setup(
    name="vectorflow",
    version="0.1.0",
    packages=["vectorflow"],
    ext_modules=[core_module],
    cmdclass={"build_ext": CudaBuildExt},
)
