"""AVX2/FMA SGEMM with OpenBLAS Haswell blocking and 4x16 microkernel."""

from pathlib import Path

from avx2 import (
    AVX2,
    mm256_broadcast_ss,
    mm256_fmadd_ps,
    mm256_loadu_ps,
    mm256_storeu_ps,
)

from claq.check import Lemma, Proof, check
from claq.codegen import compile
from claq.frontend import alloc, buf, f32, parallel, proc, strided, view
from claq.ir import Add, Div, Input, Lit, Mul, Sub, Var, Write
from claq.memory import CMemoryHeap

VEC = 8
MR = 4
NR = 16
MC = 320
KC = 256
NC = 4096
NR_V = NR // VEC
MC_R = MC // MR
NC_R = NC // NR


@proc
def microkernel(K: int, A: buf, B: buf, C: buf):
    A = view(A, (K, MR), f32)
    B = view(B, (K, NR), f32)
    C = view(C, (strided(MR), NR), f32)
    for i in range(MR):
        for j in range(NR):
            for k in range(K):
                C[i, j] += A[k, i] * B[k, j]


@proc
def microkernel_avx2(K: int, A: buf, B: buf, C: buf):
    A = view(A, (K, MR), f32)
    B = view(B, (K, NR), f32)
    C = view(C, (strided(MR), NR), f32)
    C_reg = alloc((MR, NR_V, VEC), f32, AVX2)
    for i in range(MR):
        for jo in range(NR_V):
            mm256_loadu_ps(C_reg[i, jo, 0:VEC], C[i, VEC * jo : VEC * jo + VEC])
    b_vec = alloc((NR_V, VEC), f32, AVX2)
    a_vec = alloc((VEC,), f32, AVX2)
    for k in range(K):
        for jo in range(NR_V):
            mm256_loadu_ps(b_vec[jo, 0:VEC], B[k, VEC * jo : VEC * jo + VEC])
        for i in range(MR):
            mm256_broadcast_ss(a_vec[0:VEC], A[k, i : i + 1])
            for jo in range(NR_V):
                mm256_fmadd_ps(C_reg[i, jo, 0:VEC], a_vec[0:VEC], b_vec[jo, 0:VEC])
    for i in range(MR):
        for jo in range(NR_V):
            mm256_storeu_ps(C[i, VEC * jo : VEC * jo + VEC], C_reg[i, jo, 0:VEC])


@proc
def panel(M: int, N: int, K: int, A: buf, B: buf, C: buf):
    A = view(A, (strided(M), K), f32)
    B = view(B, (strided(K), N), f32)
    C = view(C, (strided(M), N), f32)
    assert M % MR == 0
    assert N % NR == 0
    assert N <= NC
    assert K <= KC
    for i in range(M):
        for j in range(N):
            for k in range(K):
                C[i, j] += A[i, k] * B[k, j]


@proc
def panel_avx2(M: int, N: int, K: int, A: buf, B: buf, C: buf):
    A = view(A, (strided(M), K), f32)
    B = view(B, (strided(K), N), f32)
    C = view(C, (strided(M), N), f32)
    assert M % MR == 0
    assert N % NR == 0
    assert N <= NC
    assert K <= KC
    B_pack = alloc((NC_R, KC, NR), f32, CMemoryHeap)
    for jo in parallel(range(N // NR)):
        for k in range(K):
            for ji in range(NR):
                B_pack[jo, k, ji] = B[k, NR * jo + ji]
    A_pack = alloc((MC_R, KC, MR), f32, CMemoryHeap)
    for io in range(M // MC):
        for ii in parallel(range(MC_R)):
            for k in range(K):
                for ir in range(MR):
                    A_pack[ii, k, ir] = A[MC * io + MR * ii + ir, k]
        for jo in parallel(range(N // NR)):
            for ii in range(MC_R):
                microkernel_avx2(
                    K,
                    A_pack[ii, 0:K, 0:MR],
                    B_pack[jo, 0:K, 0:NR],
                    C[
                        MC * io + MR * ii : MC * io + MR * ii + MR,
                        NR * jo : NR * jo + NR,
                    ],
                )
    if M % MC > 0:
        for ii in parallel(range((M % MC) // MR)):
            for k in range(K):
                for ir in range(MR):
                    A_pack[ii, k, ir] = A[MC * (M // MC) + MR * ii + ir, k]
        for jo in parallel(range(N // NR)):
            for ii in range((M % MC) // MR):
                microkernel_avx2(
                    K,
                    A_pack[ii, 0:K, 0:MR],
                    B_pack[jo, 0:K, 0:NR],
                    C[
                        MC * (M // MC) + MR * ii : MC * (M // MC) + MR * ii + MR,
                        NR * jo : NR * jo + NR,
                    ],
                )


@proc
def sgemm(M: int, N: int, K: int, A: buf, B: buf, C: buf):
    A = view(A, (M, K), f32)
    B = view(B, (K, N), f32)
    C = view(C, (M, N), f32)
    assert M % MR == 0
    assert N % NR == 0
    for i in range(M):
        for j in range(N):
            for k in range(K):
                C[i, j] += A[i, k] * B[k, j]


@proc
def sgemm_avx2(M: int, N: int, K: int, A: buf, B: buf, C: buf):
    A = view(A, (M, K), f32)
    B = view(B, (K, N), f32)
    C = view(C, (M, N), f32)
    assert M % MR == 0
    assert N % NR == 0
    for jo in range(N // NC):
        for ko in range(K // KC):
            panel_avx2(
                M,
                NC,
                KC,
                A[0:M, KC * ko : KC * ko + KC],
                B[KC * ko : KC * ko + KC, NC * jo : NC * jo + NC],
                C[0:M, NC * jo : NC * jo + NC],
            )
        if K % KC > 0:
            panel_avx2(
                M,
                NC,
                K % KC,
                A[0:M, KC * (K // KC) : K],
                B[KC * (K // KC) : K, NC * jo : NC * jo + NC],
                C[0:M, NC * jo : NC * jo + NC],
            )
    if N % NC > 0:
        for ko in range(K // KC):
            panel_avx2(
                M,
                N % NC,
                KC,
                A[0:M, KC * ko : KC * ko + KC],
                B[KC * ko : KC * ko + KC, NC * (N // NC) : N],
                C[0:M, NC * (N // NC) : N],
            )
        if K % KC > 0:
            panel_avx2(
                M,
                N % NC,
                K % KC,
                A[0:M, KC * (K // KC) : K],
                B[KC * (K // KC) : K, NC * (N // NC) : N],
                C[0:M, NC * (N // NC) : N],
            )


M, N, K = map(Var, ("M", "N", "K"))
i, k, io, ii, jo, ko = map(Var, ("i", "k", "io", "ii", "jo", "ko"))

microkernel_proof = Proof(
    {
        0: Input("C", (i, Add(Mul(VEC, jo), Var("i_0")))),
        1: Input("B", (k, Add(Mul(VEC, jo), Var("i_1")))),
        2: Input("A", (k, i)),
        3: Write(0, (i, Add(Mul(VEC, jo), Var("i_3")), k)),
        4: Write(0, (i, Add(Mul(VEC, jo), Var("i_4")), Sub(K, Lit(1)))),
    }
)

row = Add(Mul(MC, io), Mul(MR, ii))
tail_row = Add(Mul(MC, Div(M, MC)), Mul(MR, ii))

panel_proof = Proof(
    claims={
        0: Input("B", (k, Add(Mul(NR, jo), Var("ji")))),
        1: Input("A", (Add(row, Var("ir")), k)),
        2: Write(
            0,
            (
                Add(row, Var("i_0")),
                Add(Mul(NR, jo), Var("j_0")),
                Var("k_0"),
            ),
        ),
        3: Input("A", (Add(tail_row, Var("ir")), k)),
        4: Write(
            0,
            (
                Add(tail_row, Var("i_1")),
                Add(Mul(NR, jo), Var("j_1")),
                Var("k_1"),
            ),
        ),
    },
    lemmas={microkernel_avx2: Lemma(microkernel, microkernel_proof)},
)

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
    lemmas={panel_avx2: Lemma(panel, panel_proof)},
)

if __name__ == "__main__":
    check(sgemm, sgemm_avx2, proof)
    c, h = compile(sgemm_avx2)
    Path("sgemm_avx2.c").write_text(c)
    Path("sgemm_avx2.h").write_text(h)
