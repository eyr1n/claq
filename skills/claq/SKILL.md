---
name: claq
description: Write, verify, and compile programs to C with claq. Use when transforming numerical kernels or checking program equivalence with claq.
---

# Using claq

`claq` checks that an optimized implementation `Q` is safe, race-free, and equivalent to a reference specification `P`, and then generates C code from `Q`.

## Imports

```python
from claq.check import Lemma, Proof, check
from claq.codegen import compile
from claq.dataflow import Input, Write, flatten
from claq.frontend import alloc, buf, instr, parallel, proc, strided, view
from claq.frontend import f32, f64, i8, i16, i32, i64, u8, u16, u32, u64
from claq.frontend import exp, pow, select, sqrt
from claq.ir import Add, And, Div, Eq, Le, Lit, Lt, Mod, Mul, Or, Sub, Var
from claq.memory import CMemory, CMemoryHeap, CMemoryStack, Memory
```

## Basic workflow

1. Write a simple reference `@proc` `P` and an optimized `@proc` `Q` with the same signature and `assert` preconditions.
2. For large kernels, split the implementation into layers using `Lemma` (for example: `microkernel` -> `panel` -> top-level `sgemm`).
3. Before writing `Proof`, inspect the flattened statement indices and renamed loop variables:
   ```python
   flat = flatten(impl, {callee: spec_callee})
   for n, s in enumerate(flat.stmts):
       print(n, [v for v, _, _ in s.loops], s.stmt.buf)
   ```
4. Write `Proof(claims, lemmas)` only for cyclic writes (such as reductions). Non-cyclic writes (packing, loads, broadcasts, stores) are unfolded automatically.
   - `claims` maps a flattened `impl` statement index `n` to `Write(spec_stmt, at)`, `Input(buf_name, idxs)`, or conditional cases `((cond, target), ..., (None, target))` (the `None` default case must be last).
   - Expressions in `at`, `idxs`, and `cond` use `claq.ir` constructors (`Var`, `Lit`, `Add`, `Sub`, `Mul(c, x)`, `Div(x, d)`, `Mod(x, d)`, `Eq`, `Lt`, `Le`, `And`, `Or`) over the flattened `impl` loop variables and size parameters.
   - `lemmas` maps `{impl_callee: Lemma(spec_callee, sub_proof)}`.
5. Verify with `check(P, Q, proof)` and generate C code with `c, h = compile(Q, "fn_name")` (or `compile(Q)` to use `Q.name`).

## DSL reference

- **Parameters**: `N: int` (positive `ptrdiff_t`) and `A: buf`, bound at the top of the function with `A = view(A, dims, dtype)` or `A = view(A, dims, dtype, mem)` (positional arguments only; default `CMemory`).
- **DTypes and casts**: `f32`, `f64`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`. Mixed-dtype expressions require explicit casts such as `i32(a[i])` or `f64(x[i])`.
- **Selection**: `select(x, v, y, z)` for data-dependent `x < v ? y : z`.
- **Math functions**: `sqrt(x)`, `exp(x)`, and `pow(x, y)` for `f32` and `f64` (link with `-lm`).
- **Strided windows**: mark strided axes with `strided(dim)` (for example, `view(C, (strided(MR), NR), f32)`).
- **Local buffers**: `t = alloc(dims, dtype, mem)` (positional; `mem` may be `CMemoryStack`, `CMemoryHeap`, a custom `Memory` subclass, or omitted/`None` for specifications only).
- **Custom hardware**: subclass `Memory` (`global_`, `alloc`, `free`, `window`) and define instructions with `@instr(template, global_="")` using `{x}`, `{x_data}`, and `{x_int}`.
- **Parallel loops**: `for i in parallel(range(lo, hi)):` generates `#pragma omp parallel for` and is statically checked for data-race freedom.

## Tips

- **Keep verification fast**: examples like `sgemm_avx2.py` and `jacobi_2d.py` finish in under 1 second. If `check()` takes more than a few tens of seconds, stop and simplify the code (split with `Lemma`, keep loops rolled, or simplify `parallel` loops) instead of waiting.
- **Keep loops rolled in the IR**: write rolled loops (`for i in range(MR): for jo in range(NR_V):`) and let the C compiler unroll them. Unrolling in the IR creates many statements and slows down `check()`.
- **Keep `parallel` loops simple**: avoid collapsing 2D loops with `//` and `%` and nested `if/else` inside `parallel`, which slows down data-race checking.
- **Arithmetic is uninterpreted**: `+`, `-`, `*`, `/`, `select`, `sqrt`, `exp`, `pow`, and casts do not assume associativity or `0 + x == x`. For reductions like `C += A * B`, load `C` into the accumulator before the `k` loop rather than starting from `0` and adding `C` at the end.
- **No aliasing in calls**: do not pass the same buffer twice to a single call.
- **Examples**: see [examples/](https://github.com/eyr1n/claq/tree/main/examples) (`sgemm.py`, `sgemm_avx2.py`, `jacobi_2d.py`, `avx2.py`) for multi-level proofs and SIMD instructions.
