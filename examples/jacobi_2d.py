"""PolyBench jacobi-2d with temporal blocking and OpenMP parallelism."""

from pathlib import Path

from claq.check import Proof, check
from claq.codegen import compile
from claq.frontend import alloc, buf, f64, parallel, proc, view
from claq.ir import Add, And, Branch, Div, Input, Lit, Lt, Mul, Sub, Var, Write
from claq.memory import CMemoryHeap

TB = 3
HALO = 2 * TB
TILE = 64
SPAN = TILE + 2 * HALO


@proc
def jacobi_2d(tsteps: int, n: int, A: buf, B: buf):
    A = view(A, (n, n), f64)
    B = view(B, (n, n), f64)
    for t in range(tsteps):
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                B[i, j] = 0.2 * (
                    A[i, j] + A[i, j - 1] + A[i, j + 1] + A[i + 1, j] + A[i - 1, j]
                )
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                A[i, j] = 0.2 * (
                    B[i, j] + B[i, j - 1] + B[i, j + 1] + B[i + 1, j] + B[i - 1, j]
                )


@proc
def jacobi_2d_blocked(tsteps: int, n: int, A: buf, B: buf):
    A = view(A, (n, n), f64)
    B = view(B, (n, n), f64)
    if tsteps >= TB:
        A_next = alloc((n, n), f64, CMemoryHeap)
        for to in range(tsteps // TB):
            for ty in parallel(range((n + TILE - 1) // TILE)):
                for tx in range((n + TILE - 1) // TILE):
                    c = alloc((2, SPAN, SPAN), f64, CMemoryHeap)
                    for i in range(SPAN):
                        for j in range(SPAN):
                            if (
                                0 <= i + TILE * ty - HALO < n
                                and 0 <= j + TILE * tx - HALO < n
                            ):
                                c[0, i, j] = A[
                                    i + TILE * ty - HALO, j + TILE * tx - HALO
                                ]
                    for s in range(TB):
                        for i in range(2 * s + 1, SPAN - 2 * s - 1):
                            for j in range(2 * s + 1, SPAN - 2 * s - 1):
                                if (
                                    0 <= i + TILE * ty - HALO < n
                                    and 0 <= j + TILE * tx - HALO < n
                                ):
                                    if (
                                        i + TILE * ty - HALO == 0
                                        or i + TILE * ty - HALO == n - 1
                                        or j + TILE * tx - HALO == 0
                                        or j + TILE * tx - HALO == n - 1
                                    ):
                                        c[1, i, j] = B[
                                            i + TILE * ty - HALO, j + TILE * tx - HALO
                                        ]
                                    else:
                                        c[1, i, j] = 0.2 * (
                                            c[0, i, j]
                                            + c[0, i, j - 1]
                                            + c[0, i, j + 1]
                                            + c[0, i + 1, j]
                                            + c[0, i - 1, j]
                                        )
                        for i in range(2 * s + 2, SPAN - 2 * s - 2):
                            for j in range(2 * s + 2, SPAN - 2 * s - 2):
                                if (
                                    0 <= i + TILE * ty - HALO < n
                                    and 0 <= j + TILE * tx - HALO < n
                                ):
                                    if (
                                        i + TILE * ty - HALO == 0
                                        or i + TILE * ty - HALO == n - 1
                                        or j + TILE * tx - HALO == 0
                                        or j + TILE * tx - HALO == n - 1
                                    ):
                                        c[0, i, j] = A[
                                            i + TILE * ty - HALO, j + TILE * tx - HALO
                                        ]
                                    else:
                                        c[0, i, j] = 0.2 * (
                                            c[1, i, j]
                                            + c[1, i, j - 1]
                                            + c[1, i, j + 1]
                                            + c[1, i + 1, j]
                                            + c[1, i - 1, j]
                                        )
                    for i in range(TILE):
                        for j in range(TILE):
                            if (
                                1 <= i + TILE * ty < n - 1
                                and 1 <= j + TILE * tx < n - 1
                            ):
                                B[i + TILE * ty, j + TILE * tx] = c[
                                    1, i + HALO, j + HALO
                                ]
                                A_next[i + TILE * ty, j + TILE * tx] = c[
                                    0, i + HALO, j + HALO
                                ]
            for i in parallel(range(1, n - 1)):
                for j in range(1, n - 1):
                    A[i, j] = A_next[i, j]
    for t in range(tsteps % TB):
        for i in parallel(range(1, n - 1)):
            for j in range(1, n - 1):
                B[i, j] = 0.2 * (
                    A[i, j] + A[i, j - 1] + A[i, j + 1] + A[i + 1, j] + A[i - 1, j]
                )
        for i in parallel(range(1, n - 1)):
            for j in range(1, n - 1):
                A[i, j] = 0.2 * (
                    B[i, j] + B[i, j - 1] + B[i, j + 1] + B[i + 1, j] + B[i - 1, j]
                )


tsteps, to, ty, tx, s, t, i, j = map(
    Var, ("tsteps", "to", "ty", "tx", "s", "t", "i", "j")
)
gi = Sub(Add(i, Mul(TILE, ty)), Lit(HALO))
gj = Sub(Add(j, Mul(TILE, tx)), Lit(HALO))
t_tail = Add(Mul(TB, Div(tsteps, TB)), t)
last = Add(Mul(TB, to), Lit(TB - 1))
tile_i, tile_j = Add(i, Mul(TILE, ty)), Add(j, Mul(TILE, tx))
edge = Sub(Var("n"), Lit(1))
interior = And(And(Lt(Lit(0), gi), Lt(gi, edge)), And(Lt(Lit(0), gj), Lt(gj, edge)))
proof = Proof(
    {
        0: Branch(
            And(Lt(Lit(0), to), interior),
            Write(1, (Sub(Mul(TB, to), Lit(1)), gi, gj)),
            Input("A", (gi, gj)),
        ),
        1: Input("B", (gi, gj)),
        2: Write(0, (Add(Mul(TB, to), s), gi, gj)),
        3: Input("A", (gi, gj)),
        4: Write(1, (Add(Mul(TB, to), s), gi, gj)),
        5: Write(0, (last, tile_i, tile_j)),
        6: Write(1, (last, tile_i, tile_j)),
        7: Write(1, (last, i, j)),
        8: Write(0, (t_tail, i, j)),
        9: Write(1, (t_tail, i, j)),
    }
)

if __name__ == "__main__":
    check(jacobi_2d, jacobi_2d_blocked, proof)
    c, h = compile(jacobi_2d_blocked, "jacobi_2d")
    Path("jacobi_2d.c").write_text(c)
    Path("jacobi_2d.h").write_text(h)
