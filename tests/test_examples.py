import ctypes
import platform
import shutil
import subprocess
from pathlib import Path

import jacobi_2d
import pytest
import sgemm
import sgemm_avx2

from claq.check import check
from claq.codegen import compile

_NO_CC = shutil.which("cc") is None
_NO_AVX2 = _NO_CC or platform.machine() not in ("x86_64", "AMD64")


def _build_so(
    tmp_path: Path, name: str, code: str, extra: tuple[str, ...] = ()
) -> ctypes.CDLL:
    src = tmp_path / f"{name}.c"
    lib = tmp_path / f"lib{name}.so"
    src.write_text(code)
    subprocess.run(
        [
            "cc",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unknown-pragmas",
            "-shared",
            "-fPIC",
            *extra,
            str(src),
            "-o",
            str(lib),
        ],
        check=True,
    )
    return ctypes.CDLL(str(lib))


def _check_sgemm(dll: ctypes.CDLL, fn: str, m: int, n: int, k: int) -> None:
    A = (ctypes.c_float * (m * k))(
        *[float((i * 3 + p) % 5 - 2) for i in range(m) for p in range(k)]
    )
    B = (ctypes.c_float * (k * n))(
        *[float((p * 2 + j) % 5 - 2) for p in range(k) for j in range(n)]
    )
    C = (ctypes.c_float * (m * n))(*[1.0] * (m * n))
    getattr(dll, fn)(
        ctypes.c_ssize_t(m), ctypes.c_ssize_t(n), ctypes.c_ssize_t(k), A, B, C
    )
    for i in range(m):
        for j in range(n):
            want = 1.0 + sum(A[i * k + p] * B[p * n + j] for p in range(k))
            assert C[i * n + j] == pytest.approx(want)


def test_check_sgemm():
    check(sgemm.sgemm, sgemm.sgemm_tiled, sgemm.proof)


def test_check_sgemm_avx2():
    check(sgemm_avx2.sgemm, sgemm_avx2.sgemm_avx2, sgemm_avx2.proof)
    c, _ = compile(sgemm_avx2.sgemm_avx2)
    assert "_mm256_fmadd_ps" in c


def test_check_jacobi_2d():
    check(jacobi_2d.jacobi_2d, jacobi_2d.jacobi_2d_blocked, jacobi_2d.proof)


@pytest.mark.skipif(_NO_CC, reason="C compiler not available")
def test_run_sgemm(tmp_path: Path):
    c, _ = compile(sgemm.sgemm_tiled, "sgemm")
    dll = _build_so(tmp_path, "sgemm", c)
    _check_sgemm(dll, "sgemm", 325, 12, 260)
    _check_sgemm(dll, "sgemm", 4, 4100, 3)


@pytest.mark.skipif(_NO_AVX2, reason="x86_64 AVX2 environment required")
def test_run_sgemm_avx2(tmp_path: Path):
    c, _ = compile(sgemm_avx2.sgemm_avx2)
    dll = _build_so(tmp_path, "sgemm_avx2", c, ("-mavx2", "-mfma"))
    _check_sgemm(dll, "sgemm_avx2", 324, 32, 260)
    _check_sgemm(dll, "sgemm_avx2", 4, 4112, 3)


@pytest.mark.skipif(_NO_CC, reason="C compiler not available")
def test_run_jacobi_2d(tmp_path: Path):
    c, _ = compile(jacobi_2d.jacobi_2d_blocked, "jacobi_2d")
    dll = _build_so(tmp_path, "jacobi_2d", c)
    tsteps, n = 5, 140
    a = [[float((i * 7 + j * 3) % 11 - 5) for j in range(n)] for i in range(n)]
    b = [[float((i * 5 + j * 2 + 1) % 9 - 4) for j in range(n)] for i in range(n)]
    A = (ctypes.c_double * (n * n))(*[v for row in a for v in row])
    B = (ctypes.c_double * (n * n))(*[v for row in b for v in row])
    dll.jacobi_2d(ctypes.c_ssize_t(tsteps), ctypes.c_ssize_t(n), A, B)
    for _ in range(tsteps):
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                b[i][j] = 0.2 * (
                    a[i][j] + a[i][j - 1] + a[i][j + 1] + a[i + 1][j] + a[i - 1][j]
                )
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                a[i][j] = 0.2 * (
                    b[i][j] + b[i][j - 1] + b[i][j + 1] + b[i + 1][j] + b[i - 1][j]
                )
    for i in range(n):
        for j in range(n):
            assert A[i * n + j] == pytest.approx(a[i][j], abs=1e-12)
            assert B[i * n + j] == pytest.approx(b[i][j], abs=1e-12)
