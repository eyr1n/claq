# Claq (Claim + program equivalence)

Claq is a domain-specific language embedded in Python for program transformation and program equivalence checking.

Claq is designed for program optimization using LLMs. An LLM generates an optimized implementation `Q` and a proof of equivalence to a simple specification `P`. Claq does not trust `Q` or the proof. It checks that `Q` is equivalent to `P` using the proof, and then generates C code from `Q`.

## Try it with an LLM

Try sending the following prompt to your coding agent:

> **Prompt**
>
> Optimize matrix multiplication for this CPU using claq (https://github.com/eyr1n/claq), verify it, and benchmark the C code.

> **Example output (Claude Code on dual Intel Xeon Platinum 8358, 64 cores, summarized)**
>
> Median GFLOP/s for single-precision `C += A*B` on the dual Xeon 8358:
>
> | Size | Threads | naive C | **claq** | OpenBLAS | MKL |
> | --- | ---: | ---: | ---: | ---: | ---: |
> | 2048³ | 1 | 15 | **168** | 172 | 199 |
> | 256³ | 64 | 936 | **453** | 816 | 1392 |
> | 1024³ | 64 | 477 | **3308** | 2748 | 5692 |
> | 4096³ | 64 | 165 | **5779** | 5584 | 6873 |
> | 8192³ | 64 | 158 | **5796** | 6358 | 7412 |
>
> - **Speed:** at 4096³ on 64 cores it is about 35× faster than naive C. It is roughly level with OpenBLAS from 1024³ up, and reaches 58–84% of MKL there.
> - **Design:** it uses a 14×32 AVX-512 kernel, shared packed matrices and an 8×8 task grid, and works for any matrix size.
> - **Verified:** claq proved memory safety, no data races, and equivalence to the plain triple loop in about 11 s. The proof trusts my AVX-512 instruction descriptions, claq's code generator and gcc, and ignores fused multiply-add rounding.
> - **Tested:** 2,286 sizes matched a separate reference bit for bit, and claq rejected all four bugs I introduced on purpose.
> - **Weak spots:** 256³ on 64 threads is slower than naive C, and thread counts that don't divide 64 are unbalanced.

## Installation

Python 3.13 or later is required.

```sh
# with uv
uv add claq

# with pip
pip install claq
```

An Agent Skill is also included in [skills/claq/SKILL.md](https://github.com/eyr1n/claq/blob/main/skills/claq/SKILL.md). You can install it with:

```sh
npx skills add eyr1n/claq
```

## How it works

`@proc` converts a restricted Python function with quasi-affine loops into a static-control IR. `check(P, Q, proof)` verifies `Q` against `P` in three stages, and `compile(Q)` generates C code.

```mermaid
flowchart TD
    P["Reference P (@proc)"] --> CHECK
    Q["Optimized Q (@proc)"] --> CHECK
    PR["Proof (lemmas, claims)"] --> CHECK

    subgraph CHECK["check(P, Q, proof)"]
        direction TD
        S1["Safety checking"] --> S2["Array dataflow analysis"] --> S3["Equivalence checking"]
    end

    CHECK -->|verified| CG["compile(Q)"] --> OUT["C code"]
```

### Safety checking

Using quasi-affine integer sets, Claq checks array bounds, window bounds, and callee `assert` preconditions. It rejects aliased buffer arguments in calls and checks that `parallel` loops have no data races.

### Array dataflow analysis

When `Proof.lemmas` is given, Claq checks each lemma separately and replaces helper calls with their specifications during inlining. It then runs array dataflow analysis to find the last write (or initial value) for each array read and output element.

### Equivalence checking

Claq checks equivalence between `P` and `Q` by induction in `QF_UFLIA` (uninterpreted functions and linear integer arithmetic). `Proof.claims` maps each cyclic write in `Q` to the corresponding write in `P`, and non-cyclic writes are unfolded automatically. Arithmetic operations are treated as uninterpreted functions, so equivalence also holds for floating-point arithmetic.

## Related works

- Language design and code generation: Yuka Ikarashi, Gilbert Louis Bernstein, Alex Reinking, Hasan Genc, and Jonathan Ragan-Kelley, "[Exocompilation for Productive Programming of Hardware Accelerators](https://doi.org/10.1145/3519939.3523446)," in Proceedings of the 43rd ACM SIGPLAN International Conference on Programming Language Design and Implementation (PLDI), June 2022
- Equivalence checking: Basile Clément and Albert Cohen, "[End-to-End Translation Validation for the Halide Language](https://doi.org/10.1145/3527328)," in Proceedings of the ACM on Programming Languages (OOPSLA), April 2022
- Array dataflow analysis: Paul Feautrier, "[Dataflow analysis of array and scalar references](https://doi.org/10.1007/BF01407931)," in International Journal of Parallel Programming, February 1991

## License

[MIT](https://github.com/eyr1n/claq/blob/main/LICENSE)
