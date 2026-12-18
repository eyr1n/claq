import pytest

from claq.check import Lemma, Proof, check
from claq.codegen import compile
from claq.frontend import alloc, buf, f32, i8, i32, parallel, proc, u8, view
from claq.ir import Add, App, Branch, Eq, Input, Lit, Lt, Mul, Sub, Var, Write


def test_oob_read():
    @proc
    def bad(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        for i in range(N):
            y[i] = x[i + 1]

    with pytest.raises(ValueError):
        check(bad, bad, Proof({0: Write(0, (Var("i"),))}))


def test_oob_write():
    @proc
    def bad(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        for i in range(N):
            y[i + 1] = x[i]

    with pytest.raises(ValueError):
        check(bad, bad, Proof({0: Write(0, (Var("i"),))}))


def test_call_requires_fail():
    @proc
    def callee(N: int, x: buf):
        x = view(x, (N,), f32)
        assert N % 4 == 0
        for i in range(N):
            x[i] = 0.0

    @proc
    def caller(N: int, x: buf):
        x = view(x, (N,), f32)
        callee(N, x[0:N])

    with pytest.raises(ValueError):
        check(caller, caller, Proof({0: Write(0, (Var("i_0"),))}))


def test_window_oob_fail():
    @proc
    def callee(N: int, x: buf):
        x = view(x, (N,), f32)
        for i in range(N):
            x[i] = 0.0

    @proc
    def caller(N: int, x: buf):
        x = view(x, (N,), f32)
        callee(N + 1, x[0 : N + 1])

    with pytest.raises(ValueError):
        check(caller, caller, Proof({0: Write(0, (Var("i_0"),))}))


def test_aliasing_fail():
    @proc
    def callee(N: int, a: buf, b: buf):
        a = view(a, (N,), f32)
        b = view(b, (N,), f32)
        for i in range(N):
            b[i] = a[i]

    @proc
    def caller(N: int, x: buf):
        x = view(x, (N,), f32)
        callee(N, x[0:N], x[0:N])

    with pytest.raises(ValueError):
        check(caller, caller, Proof({0: Write(0, (Var("i_0"),))}))


def test_parallel_ok():
    @proc
    def spec(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        for i in range(N):
            y[i] = x[i] * 2.0

    @proc
    def impl(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        for i in parallel(range(N)):
            y[i] = x[i] * 2.0

    check(spec, impl, Proof({0: Write(0, (Var("i"),))}))


def test_parallel_race_raw():
    @proc
    def spec(N: int, x: buf):
        x = view(x, (N,), f32)
        for i in range(1, N):
            x[i] = x[i - 1] + 1.0

    @proc
    def impl(N: int, x: buf):
        x = view(x, (N,), f32)
        for i in parallel(range(1, N)):
            x[i] = x[i - 1] + 1.0

    with pytest.raises(ValueError):
        check(spec, impl, Proof({0: Write(0, (Var("i"),))}))


def test_parallel_race_waw():
    @proc
    def spec(N: int, x: buf, s: buf):
        x = view(x, (N,), f32)
        s = view(s, (1,), f32)
        for i in range(N):
            s[0] += x[i]

    @proc
    def impl(N: int, x: buf, s: buf):
        x = view(x, (N,), f32)
        s = view(s, (1,), f32)
        for i in parallel(range(N)):
            s[0] += x[i]

    with pytest.raises(ValueError):
        check(spec, impl, Proof({0: Write(0, (Var("i"),))}))


def test_fused_prophecy():
    @proc
    def spec(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        assert N % 4 == 0
        t = alloc((N,), f32)
        for i in range(N):
            t[i] = x[i] + 1.0
        for i in range(N):
            y[i] = t[i] * 2.0

    @proc
    def impl(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        assert N % 4 == 0
        for io in parallel(range(N // 4)):
            for ii in range(4):
                y[4 * io + ii] = (x[4 * io + ii] + 1.0) * 2.0

    at = Add(Mul(4, Var("io")), Var("ii"))
    with pytest.raises(ValueError):
        check(spec, impl, Proof({0: Write(1, (at,))}))
    check(spec, impl, Proof({0: App("mul", (Write(0, (at,)), App("2.0", ())))}))


def test_wrong_output_fail():
    @proc
    def spec(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        for i in range(N):
            y[i] = x[i] + 1.0

    @proc
    def impl(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        for i in range(N):
            y[i] = x[i] + 2.0

    i = Var("i")
    with pytest.raises(ValueError):
        check(spec, impl, Proof({0: App("add", (Input("x", (i,)), App("2.0", ())))}))


def test_uninit_local_fail():
    @proc
    def bad(N: int, y: buf):
        y = view(y, (N,), f32)
        t = alloc((N,), f32)
        for i in range(N):
            y[i] = t[i]

    with pytest.raises(ValueError):
        check(bad, bad, Proof({0: Write(0, (Var("i"),))}))


def test_no_algebraic_reassoc():
    @proc
    def spec(N: int, a: buf, b: buf, c: buf, out: buf):
        a = view(a, (N,), f32)
        b = view(b, (N,), f32)
        c = view(c, (N,), f32)
        out = view(out, (N,), f32)
        for i in range(N):
            out[i] = (a[i] + b[i]) + c[i]

    @proc
    def impl(N: int, a: buf, b: buf, c: buf, out: buf):
        a = view(a, (N,), f32)
        b = view(b, (N,), f32)
        c = view(c, (N,), f32)
        out = view(out, (N,), f32)
        for i in range(N):
            out[i] = a[i] + (b[i] + c[i])

    with pytest.raises(ValueError):
        check(spec, impl, Proof({0: Write(0, (Var("i"),))}))


def test_dtype_mismatch_fail():
    with pytest.raises(TypeError):

        @proc
        def bad_assign(N: int, x: buf, y: buf):
            x = view(x, (N,), i32)
            y = view(y, (N,), u8)
            for i in range(N):
                y[i] = x[i]

    with pytest.raises(TypeError):

        @proc
        def bad_float(N: int, x: buf, y: buf):
            x = view(x, (N,), i32)
            y = view(y, (N,), i32)
            for i in range(N):
                y[i] = x[i] + 1.5


def test_cast():
    @proc
    def spec(N: int, a: buf, b: buf, c: buf):
        a = view(a, (N,), i8)
        b = view(b, (N,), i8)
        c = view(c, (N,), i32)
        for i in range(N):
            c[i] = i32(a[i]) * i32(b[i])

    @proc
    def impl(N: int, a: buf, b: buf, c: buf):
        a = view(a, (N,), i8)
        b = view(b, (N,), i8)
        c = view(c, (N,), i32)
        for i in parallel(range(N)):
            c[i] = i32(a[i]) * i32(b[i])

    i = Var("i")
    check(spec, impl, Proof({0: Write(0, (i,))}))
    c_src, _ = compile(impl)
    assert "(int32_t)" in c_src

    @proc
    def copy(N: int, x: buf, y: buf):
        x = view(x, (N,), i32)
        y = view(y, (N,), i32)
        for i in range(N):
            y[i] = x[i]

    @proc
    def roundtrip(N: int, x: buf, y: buf):
        x = view(x, (N,), i32)
        y = view(y, (N,), i32)
        t = alloc((N,), u8)
        for i in range(N):
            t[i] = u8(x[i])
            y[i] = i32(t[i])

    with pytest.raises(ValueError):
        check(
            copy,
            roundtrip,
            Proof({0: App("cast_i32_u8", (Input("x", (i,)),)), 1: Write(0, (i,))}),
        )


def test_reduction_prophecy():
    @proc
    def spec(M: int, N: int, A: buf, x: buf, y: buf):
        A = view(A, (M, N), f32)
        x = view(x, (N,), f32)
        y = view(y, (M,), f32)
        assert M % 4 == 0
        assert N % 4 == 0
        for i in range(M):
            for j in range(N):
                y[i] += A[i, j] * x[j]

    @proc
    def impl(M: int, N: int, A: buf, x: buf, y: buf):
        A = view(A, (M, N), f32)
        x = view(x, (N,), f32)
        y = view(y, (M,), f32)
        assert M % 4 == 0
        assert N % 4 == 0
        for io in parallel(range(M // 4)):
            for jo in range(N // 4):
                for ii in range(4):
                    for ji in range(4):
                        y[4 * io + ii] += A[4 * io + ii, 4 * jo + ji] * x[4 * jo + ji]

    io, jo, ii, ji = map(Var, ("io", "jo", "ii", "ji"))
    with pytest.raises(ValueError):
        check(spec, impl)
    with pytest.raises(ValueError):
        check(
            spec, impl, Proof({0: Write(0, (Add(Mul(4, jo), ji), Add(Mul(4, io), ii)))})
        )
    check(spec, impl, Proof({0: Write(0, (Add(Mul(4, io), ii), Add(Mul(4, jo), ji)))}))


def test_conditional_prophecy():
    @proc
    def spec(N: int, a: buf, b: buf):
        a = view(a, (N,), f32)
        b = view(b, (N,), f32)
        for t in range(3):
            b[0] = a[0]
            b[N - 1] = a[N - 1]
            for i in range(1, N - 1):
                b[i] = (a[i - 1] + a[i + 1]) * 0.5
            for i in range(N):
                a[i] = b[i]

    @proc
    def impl(N: int, a: buf, b: buf):
        a = view(a, (N,), f32)
        b = view(b, (N,), f32)
        for t in range(3):
            for i in range(N):
                if i == 0 or i == N - 1:
                    b[i] = a[i]
                else:
                    b[i] = (a[i - 1] + a[i + 1]) * 0.5
            for i in range(N):
                a[i] = b[i]

    N, t, i = map(Var, ("N", "t", "i"))
    last = Eq(i, Sub(N, Lit(1)))
    claims = {1: Write(2, (t, i)), 2: Write(3, (t, i))}
    boundary = Branch(last, Write(1, (t,)), Write(0, (t,)))
    check(spec, impl, Proof({0: boundary, **claims}))
    with pytest.raises(ValueError):
        check(
            spec,
            impl,
            Proof({0: Branch(last, Write(1, (t,)), Write(1, (t,))), **claims}),
        )


def test_empty_domain():
    @proc
    def empty(N: int, x: buf, y: buf):
        x = view(x, (0,), f32)
        y = view(y, (N,), f32)
        if N == 0:
            y[0] = x[0]
        for i in range(N):
            y[i] = 0.0

    i = Var("i")
    check(empty, empty, Proof({0: Write(0, ()), 1: Write(1, (i,))}))
    with pytest.raises(ValueError):
        check(empty, empty, Proof({0: Write(0, ()), 1: Write(0, ())}))


def test_lemma_ok_and_bad_fail():
    @proc
    def add_spec(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        for i in range(N):
            y[i] += x[i]

    @proc
    def add_fast(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        for i in parallel(range(N)):
            y[i] += x[i]

    @proc
    def add_bad(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        for i in range(N):
            y[i] = x[i]

    @proc
    def outer_spec(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        for i in range(N):
            y[i] += x[i]

    @proc
    def outer_ok(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        add_fast(N, x[0:N], y[0:N])

    @proc
    def outer_bad(N: int, x: buf, y: buf):
        x = view(x, (N,), f32)
        y = view(y, (N,), f32)
        add_bad(N, x[0:N], y[0:N])

    inner = Lemma(add_spec, Proof({0: Write(0, (Var("i"),))}))
    outer = {0: Write(0, (Var("i_0"),))}
    check(outer_spec, outer_ok, Proof(outer, {add_fast: inner}))
    with pytest.raises(ValueError):
        check(outer_spec, outer_bad, Proof(outer, {add_bad: inner}))


def test_packed_product():
    @proc
    def spec(N: int, a: buf, b: buf, y: buf):
        a = view(a, (N,), f32)
        b = view(b, (N,), f32)
        y = view(y, (1,), f32)
        for i in range(N):
            y[0] += a[i] * b[i]

    @proc
    def impl(N: int, a: buf, b: buf, y: buf):
        a = view(a, (N,), f32)
        b = view(b, (N,), f32)
        y = view(y, (1,), f32)
        packed = alloc(((N + 3) // 4, 4), f32)
        tmp = alloc((1,), f32)
        for i in range(4 * ((N + 3) // 4)):
            if i < N:
                tmp[0] = a[i]
            else:
                tmp[0] = 0.0
            packed[i // 4, i % 4] = tmp[0]
        for i in range(N):
            tmp[0] = packed[i // 4, i % 4] * b[i]
            y[0] += tmp[0]

    i, n = Var("i"), Var("N")
    a, b = Input("a", (i,)), Input("b", (i,))
    zero = App("0.0", ())
    pack = Branch(Lt(i, n), a, zero)
    claims = {0: a, 1: zero, 2: pack, 3: App("mul", (a, b)), 4: Write(0, (i,))}
    check(spec, impl, Proof(claims))
    for index, wrong in (
        (0, Input("a", (n,))),
        (1, App("1.0", ())),
        (2, Branch(Lt(i, n), a, App("1.0", ()))),
        (3, App("add", (a, b))),
        (3, App("mul", (b, a))),
        (4, Write(0, (n,))),
    ):
        with pytest.raises(ValueError):
            check(spec, impl, Proof({**claims, index: wrong}))
    del claims[3]
    with pytest.raises(ValueError):
        check(spec, impl, Proof(claims))
