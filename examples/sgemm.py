"""Tiled parallel SGEMM in plain C (OpenBLAS Haswell block sizes)."""

from pathlib import Path

from claq.check import Lemma, Proof, check
from claq.codegen import compile
from claq.dataflow import Write
from claq.frontend import buf, f32, parallel, proc, strided, view
from claq.ir import Add, Div, Mul, Var

MC = 320
KC = 256
NC = 4096


@proc
def panel(M: int, N: int, K: int, A: buf, B: buf, C: buf):
    A = view(A, (strided(M), K), f32)
    B = view(B, (strided(K), N), f32)
    C = view(C, (strided(M), N), f32)
    for i in range(M):
        for j in range(N):
            for k in range(K):
                C[i, j] += A[i, k] * B[k, j]


@proc
def panel_tiled(M: int, N: int, K: int, A: buf, B: buf, C: buf):
    A = view(A, (strided(M), K), f32)
    B = view(B, (strided(K), N), f32)
    C = view(C, (strided(M), N), f32)
    for io in parallel(range(M // MC)):
        for ii in range(MC):
            for k in range(K):
                for j in range(N):
                    C[MC * io + ii, j] += A[MC * io + ii, k] * B[k, j]
    if M % MC > 0:
        for ii in parallel(range(M % MC)):
            for k in range(K):
                for j in range(N):
                    C[MC * (M // MC) + ii, j] += A[MC * (M // MC) + ii, k] * B[k, j]


@proc
def sgemm(M: int, N: int, K: int, A: buf, B: buf, C: buf):
    A = view(A, (M, K), f32)
    B = view(B, (K, N), f32)
    C = view(C, (M, N), f32)
    for i in range(M):
        for j in range(N):
            for k in range(K):
                C[i, j] += A[i, k] * B[k, j]


@proc
def sgemm_tiled(M: int, N: int, K: int, A: buf, B: buf, C: buf):
    A = view(A, (M, K), f32)
    B = view(B, (K, N), f32)
    C = view(C, (M, N), f32)
    for jo in range(N // NC):
        for ko in range(K // KC):
            panel_tiled(
                M,
                NC,
                KC,
                A[0:M, KC * ko : KC * ko + KC],
                B[KC * ko : KC * ko + KC, NC * jo : NC * jo + NC],
                C[0:M, NC * jo : NC * jo + NC],
            )
        if K % KC > 0:
            panel_tiled(
                M,
                NC,
                K % KC,
                A[0:M, KC * (K // KC) : K],
                B[KC * (K // KC) : K, NC * jo : NC * jo + NC],
                C[0:M, NC * jo : NC * jo + NC],
            )
    if N % NC > 0:
        for ko in range(K // KC):
            panel_tiled(
                M,
                N % NC,
                KC,
                A[0:M, KC * ko : KC * ko + KC],
                B[KC * ko : KC * ko + KC, NC * (N // NC) : N],
                C[0:M, NC * (N // NC) : N],
            )
        if K % KC > 0:
            panel_tiled(
                M,
                N % NC,
                K % KC,
                A[0:M, KC * (K // KC) : K],
                B[KC * (K // KC) : K, NC * (N // NC) : N],
                C[0:M, NC * (N // NC) : N],
            )


M, N, K = map(Var, ("M", "N", "K"))
io, ii, j, k = map(Var, ("io", "ii", "j", "k"))
panel_proof = Proof(
    {
        0: Write(0, (Add(Mul(MC, io), ii), j, k)),
        1: Write(0, (Add(Mul(MC, Div(M, MC)), ii), j, k)),
    }
)

jo, ko = map(Var, ("jo", "ko"))
proof = Proof(
    claims={
        0: Write(
            0, (Var("i_0"), Add(Mul(NC, jo), Var("j_0")), Add(Mul(KC, ko), Var("k_0")))
        ),
        1: Write(
            0,
            (
                Var("i_1"),
                Add(Mul(NC, jo), Var("j_1")),
                Add(Mul(KC, Div(K, KC)), Var("k_1")),
            ),
        ),
        2: Write(
            0,
            (
                Var("i_2"),
                Add(Mul(NC, Div(N, NC)), Var("j_2")),
                Add(Mul(KC, ko), Var("k_2")),
            ),
        ),
        3: Write(
            0,
            (
                Var("i_3"),
                Add(Mul(NC, Div(N, NC)), Var("j_3")),
                Add(Mul(KC, Div(K, KC)), Var("k_3")),
            ),
        ),
    },
    lemmas={panel_tiled: Lemma(panel, panel_proof)},
)

if __name__ == "__main__":
    check(sgemm, sgemm_tiled, proof)
    c, h = compile(sgemm_tiled, "sgemm")
    Path("sgemm.c").write_text(c)
    Path("sgemm.h").write_text(h)
