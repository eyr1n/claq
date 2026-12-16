from collections import deque

from claq.ir import (
    Add,
    Alloc,
    And,
    App,
    Assign,
    Buf,
    Call,
    Cond,
    Ctrl,
    Data,
    Div,
    DType,
    Eq,
    For,
    If,
    Interval,
    Le,
    Lit,
    Lt,
    Mod,
    Mul,
    Or,
    Proc,
    Read,
    Stmt,
    Sub,
    Var,
    Window,
    ctrl_vars,
    eval_ctrl,
)
from claq.memory import CMemory, Memory

_NARROW = frozenset({DType.i8, DType.u8, DType.i16, DType.u16})

type _Bufs = dict[str, tuple[tuple[Ctrl, ...], DType, type[Memory], tuple[bool, ...]]]


_CTYPE: dict[DType, str] = {
    DType.f32: "float",
    DType.f64: "double",
    DType.i8: "int8_t",
    DType.u8: "uint8_t",
    DType.i16: "int16_t",
    DType.u16: "uint16_t",
    DType.i32: "int32_t",
    DType.u32: "uint32_t",
    DType.i64: "int64_t",
    DType.u64: "uint64_t",
}

_C_PREAMBLE = """\
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define claq_floor_div(a, c) ((a) / (c) - ((a) % (c) < 0))
#define claq_floor_mod(a, c) ((a) % (c) + ((a) % (c) < 0) * (c))
#define claq_select(x, v, y, z) ((x) < (v) ? (y) : (z))
"""

_H_TEMPLATE = """\
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

{decls}
#ifdef __cplusplus
}}
#endif
"""


def compile(proc: Proc, name: str | None = None) -> tuple[str, str]:
    if proc.instr is not None:
        raise ValueError(f"cannot compile instruction {proc.name!r}")
    top = proc.name if name is None else name
    hidden = _static_procs(proc, top)
    names = {proc: top, **hidden}
    every = [(top, proc), *((n, p) for p, n in hidden.items())]

    all_called = [
        q for _, p in every for s in p.body for q in _stmt_calls(s, include_instr=True)
    ]
    memories = dict.fromkeys(
        m for _, p in every for s in p.body for m in _stmt_memories(s)
    )
    pool = {CMemory: CMemory(), **{m: m() for m in memories}}
    globals_ = dict.fromkeys(
        g
        for g in (
            *(inst.global_ for inst in pool.values()),
            *(q.global_ for q in all_called),
        )
        if g
    )
    includes = "\n".join(globals_)
    parts = [_C_PREAMBLE]
    if includes:
        parts.append(includes + "\n")

    wins: dict[tuple[int, DType, bool], None] = {}
    for p in (*(p for _, p in every), *all_called):
        written = _writes(p.body)
        for b in p.bufs:
            if any(b.strided):
                wins[(len(b.dims), b.dtype, b.name not in written)] = None
    win_defs = [_win_def(*w) for w in wins]
    if win_defs:
        parts.append("\n".join(win_defs))

    declared = [f"static {_signature(n, p)};" for p, n in hidden.items()]
    if declared:
        parts.append("\n".join(declared) + "\n")

    for n, p in every:
        head = f"{'static ' if p in hidden else ''}{_signature(n, p)}"
        bufs: _Bufs = {b.name: (b.dims, b.dtype, CMemory, b.strided) for b in p.bufs}
        body = [
            f"    {line}" for s in p.body for line in _stmt_to_c(s, bufs, names, pool)
        ]
        parts.append("\n".join([f"{head} {{", *body, "}"]) + "\n")

    h_parts = [*win_defs, f"{_signature(top, proc)};\n"]
    return "\n".join(parts), _H_TEMPLATE.format(decls="\n".join(h_parts))


def _static_procs(proc: Proc, top: str) -> dict[Proc, str]:
    out: dict[Proc, str] = {}
    todo = deque(q for s in proc.body for q in _stmt_calls(s, include_instr=False))
    while todo:
        p = todo.popleft()
        if p is proc or p in out:
            continue
        if p.name == top or p.name in out.values():
            raise ValueError(f"duplicate procedure {p.name!r}")
        out[p] = p.name
        todo.extend(q for s in p.body for q in _stmt_calls(s, include_instr=False))
    return out


def _stmt_calls(s: Stmt, *, include_instr: bool) -> list[Proc]:
    match s:
        case Assign():
            return []
        case For(_, _, _, body) | Alloc(_, _, _, _, body):
            return [
                q for t in body for q in _stmt_calls(t, include_instr=include_instr)
            ]
        case If(_, then, orelse):
            return [
                q
                for t in (*then, *orelse)
                for q in _stmt_calls(t, include_instr=include_instr)
            ]
        case Call(p):
            return [p] if include_instr or p.instr is None else []


def _writes(body: tuple[Stmt, ...]) -> frozenset[str]:
    out: set[str] = set()
    for s in body:
        match s:
            case Assign(buf):
                out.add(buf)
            case For(_, _, _, inner) | Alloc(_, _, _, _, inner):
                out |= _writes(inner)
            case If(_, then, orelse):
                out |= _writes(then) | _writes(orelse)
            case Call(p, args):
                inner = _writes(p.body)
                out.update(
                    a.buf
                    for a, param in zip(args, p.params, strict=True)
                    if isinstance(param, Buf)
                    and isinstance(a, Window)
                    and param.name in inner
                )
    return frozenset(out)


def _stmt_memories(s: Stmt) -> list[type[Memory]]:
    match s:
        case Assign() | Call():
            return []
        case For(_, _, _, body):
            return [m for t in body for m in _stmt_memories(t)]
        case If(_, then, orelse):
            return [m for t in (*then, *orelse) for m in _stmt_memories(t)]
        case Alloc(buf, _, _, mem, body):
            if mem is None:
                raise ValueError(f"unplaced buffer {buf!r}")
            return [mem, *(m for t in body for m in _stmt_memories(t))]


def _win_name(rank: int, dtype: DType, read_only: bool) -> str:
    suffix = "c" if read_only else ""
    return f"claq_win_{rank}{dtype.name}{suffix}"


def _win_def(rank: int, dtype: DType, read_only: bool) -> str:
    name = _win_name(rank, dtype, read_only)
    guard = name.upper()
    const = "const " if read_only else ""
    return (
        f"#ifndef {guard}\n"
        f"#define {guard}\n"
        f"struct {name} {{\n"
        f"    {const}{_CTYPE[dtype]} *const data;\n"
        f"    const ptrdiff_t strides[{rank}];\n"
        f"}};\n"
        f"#endif\n"
    )


def _signature(name: str, p: Proc) -> str:
    writes = _writes(p.body)
    params: list[str] = []
    for param in p.params:
        if isinstance(param, str):
            params.append(f"ptrdiff_t {param}")
        else:
            if param.mem is not CMemory:
                raise TypeError(f"non-CMemory parameter {param.name!r}")
            read_only = param.name not in writes
            if any(param.strided):
                w = _win_name(len(param.dims), param.dtype, read_only)
                params.append(f"struct {w} {param.name}")
            else:
                const = "const " if read_only else ""
                params.append(f"{const}{_CTYPE[param.dtype]} *{param.name}")
    return f"void {name}({', '.join(params) or 'void'})"


def _stmt_to_c(
    s: Stmt,
    bufs: _Bufs,
    names: dict[Proc, str],
    pool: dict[type[Memory], Memory],
) -> list[str]:
    def block(body: tuple[Stmt, ...], bs: _Bufs) -> list[str]:
        return [f"    {line}" for t in body for line in _stmt_to_c(t, bs, names, pool)]

    match s:
        case Assign(buf, idxs, rhs):
            _, dtype, mem, _ = bufs[buf]
            if not issubclass(mem, CMemory):
                raise TypeError(f"memory not addressable: {buf!r}")
            lhs = _access(buf, idxs, bufs, pool)
            match rhs:
                case App("add", (old, inc)) if old == Read(buf, idxs):
                    return [f"{lhs} += {_data_to_c(inc, dtype, bufs, pool)};"]
            return [f"{lhs} = {_data_to_c(rhs, dtype, bufs, pool)};"]
        case For(var, lo, hi, body, par):
            head = (
                f"for (ptrdiff_t {var} = {_ctrl_to_c(lo)}; "
                f"{var} < {_ctrl_to_c(hi)}; {var}++) {{"
            )
            pragma = ["#pragma omp parallel for"] if par else []
            return [*pragma, head, *block(body, bufs), "}"]
        case If(cond, then, orelse):
            out = [f"if ({_cond_to_c(cond)}) {{", *block(then, bufs)]
            if orelse:
                out += ["} else {", *block(orelse, bufs)]
            return [*out, "}"]
        case Alloc(buf, dims, dtype, mem, body):
            assert mem is not None
            shape = [_size_to_c(d) for d in dims]
            inner = {**bufs, buf: (dims, dtype, mem, (False,) * len(dims))}
            inst = pool[mem]
            return [
                *inst.alloc(buf, _CTYPE[dtype], shape).splitlines(),
                *(line for t in body for line in _stmt_to_c(t, inner, names, pool)),
                *inst.free(buf).splitlines(),
            ]
        case Call():
            return _call_to_c(s, bufs, names, pool)


def _call_to_c(
    c: Call,
    bufs: _Bufs,
    names: dict[Proc, str],
    pool: dict[type[Memory], Memory],
) -> list[str]:
    p = c.proc
    writes = _writes(p.body)
    values: dict[str, str] = {}
    args: list[str] = []
    for a, param in zip(c.args, p.params, strict=True):
        if isinstance(param, str):
            assert not isinstance(a, Window)
            expr = _ctrl_to_c(a)
            values[param] = expr
            args.append(expr)
            continue
        assert isinstance(a, Window)
        mem = bufs[a.buf][2]
        if not (
            mem is param.mem or (param.mem is CMemory and issubclass(mem, CMemory))
        ):
            raise TypeError(f"memory mismatch for {param.name!r}")
        start = tuple(d.lo if isinstance(d, Interval) else d for d in a.idxs)
        data = _access(a.buf, start, bufs, pool)
        steps = _window_strides(a, param, bufs)
        values[f"{param.name}_data"] = data
        values[f"{param.name}_int"] = a.buf
        if any(param.strided):
            w = _win_name(len(param.dims), param.dtype, param.name not in writes)
            val = f"(struct {w}){{&{data}, {{{', '.join(steps)}}}}}"
            values[param.name] = f"({val})"
            args.append(val)
        elif param.mem is CMemory:
            values[param.name] = f"(&{data})"
            args.append(f"&{data}")
        else:
            values[param.name] = data
            args.append(data)
    if p.instr is not None:
        return p.instr.format(**values).splitlines()
    return [f"{names[p]}({', '.join(args)});"]


def _window_strides(w: Window, b: Buf, bufs: _Bufs) -> list[str]:
    if b.mem is not CMemory:
        return []
    dims, _, _, src_strided = bufs[w.buf]
    ranges = [k for k, d in enumerate(w.idxs) if isinstance(d, Interval)]
    steps = _strides(w.buf, bufs)
    for p, (k, is_strided) in enumerate(zip(ranges, b.strided, strict=True)):
        if is_strided:
            continue
        if p == len(ranges) - 1:
            if k != len(dims) - 1 or src_strided[k]:
                raise ValueError(f"non-contiguous window for {b.name!r}")
        else:
            nxt = ranges[p + 1]
            d = w.idxs[nxt]
            assert isinstance(d, Interval)
            if (
                nxt != k + 1
                or src_strided[k]
                or _size_to_c(d.lo) != "0"
                or _size_to_c(d.hi) != _size_to_c(dims[nxt])
            ):
                raise ValueError(f"non-contiguous window for {b.name!r}")
    return [steps[k] for k in ranges]


def _size_to_c(d: Ctrl) -> str:
    return _ctrl_to_c(d) if ctrl_vars(d) else str(eval_ctrl(d, {}))


def _access(
    buf: str,
    idxs: tuple[Ctrl, ...],
    bufs: _Bufs,
    pool: dict[type[Memory], Memory],
) -> str:
    _, _, mem, strided = bufs[buf]
    base = f"{buf}.data" if any(strided) else buf
    return pool[mem].window(base, [_ctrl_to_c(i) for i in idxs], _strides(buf, bufs))


def _strides(buf: str, bufs: _Bufs) -> list[str]:
    dims, _, _, strided = bufs[buf]
    shape = [_size_to_c(d) for d in dims]
    steps = [""] * len(shape)
    for k in range(len(shape) - 1, -1, -1):
        if strided[k]:
            steps[k] = f"{buf}.strides[{k}]"
        elif k == len(shape) - 1:
            steps[k] = "1"
        elif steps[k + 1] == "1":
            steps[k] = shape[k + 1]
        else:
            steps[k] = f"{shape[k + 1]} * {steps[k + 1]}"
    return steps


def _ctrl_to_c(e: Ctrl) -> str:
    match e:
        case Var(name):
            return name
        case Lit(v):
            return str(v) if v >= 0 else f"({v})"
        case Add(a, b):
            return f"({_ctrl_to_c(a)} + {_ctrl_to_c(b)})"
        case Sub(a, b):
            return f"({_ctrl_to_c(a)} - {_ctrl_to_c(b)})"
        case Mul(c, x):
            return f"({c} * {_ctrl_to_c(x)})"
        case Div(a, d):
            return f"claq_floor_div({_ctrl_to_c(a)}, {d})"
        case Mod(a, d):
            return f"claq_floor_mod({_ctrl_to_c(a)}, {d})"


def _cond_to_c(q: Cond) -> str:
    match q:
        case Eq(a, b):
            return f"{_ctrl_to_c(a)} == {_ctrl_to_c(b)}"
        case Lt(a, b):
            return f"{_ctrl_to_c(a)} < {_ctrl_to_c(b)}"
        case Le(a, b):
            return f"{_ctrl_to_c(a)} <= {_ctrl_to_c(b)}"
        case And(a, b):
            return f"({_cond_to_c(a)}) && ({_cond_to_c(b)})"
        case Or(a, b):
            return f"({_cond_to_c(a)}) || ({_cond_to_c(b)})"


def _data_to_c(
    e: Data,
    dtype: DType | None,
    bufs: _Bufs,
    pool: dict[type[Memory], Memory],
) -> str:
    match e:
        case App(name, ()):
            return name if dtype is None else f"(({_CTYPE[dtype]}){name})"
        case Read(buf, idxs):
            mem = bufs[buf][2]
            if not issubclass(mem, CMemory):
                raise TypeError(f"memory not addressable: {buf!r}")
            return _access(buf, idxs, bufs, pool)
        case App("neg", (arg,)):
            expr = f"(-({_data_to_c(arg, dtype, bufs, pool)}))"
            return f"(({_CTYPE[dtype]}){expr})" if dtype in _NARROW else expr
        case App(op, (arg,)) if op.startswith("cast_"):
            parts = op.split("_")
            dst = DType.__members__.get(parts[-1]) if len(parts) in (2, 3) else None
            src = DType.__members__.get(parts[1]) if len(parts) == 3 else None
            if dst is None or (len(parts) == 3 and src is None):
                raise ValueError(f"unsupported op {op!r}")
            return f"(({_CTYPE[dst]})({_data_to_c(arg, src, bufs, pool)}))"
        case App("select", (x, v, y, z)):
            return f"claq_select({_data_to_c(x, dtype, bufs, pool)}, {_data_to_c(v, dtype, bufs, pool)}, {_data_to_c(y, dtype, bufs, pool)}, {_data_to_c(z, dtype, bufs, pool)})"
        case App("sqrt", (arg,)):
            fn = "sqrtf" if dtype is DType.f32 else "sqrt"
            return f"{fn}({_data_to_c(arg, dtype, bufs, pool)})"
        case App("exp", (arg,)):
            fn = "expf" if dtype is DType.f32 else "exp"
            return f"{fn}({_data_to_c(arg, dtype, bufs, pool)})"
        case App("pow", (lhs, rhs)):
            fn = "powf" if dtype is DType.f32 else "pow"
            return f"{fn}({_data_to_c(lhs, dtype, bufs, pool)}, {_data_to_c(rhs, dtype, bufs, pool)})"
        case App(op, (lhs, rhs)) if op in ("add", "sub", "mul", "div"):
            sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
            lhs_c = _data_to_c(lhs, dtype, bufs, pool)
            rhs_c = _data_to_c(rhs, dtype, bufs, pool)
            if dtype is DType.u16:
                return f"((uint16_t)((uint32_t)({lhs_c}) {sym} (uint32_t)({rhs_c})))"
            expr = f"({lhs_c} {sym} {rhs_c})"
            return f"(({_CTYPE[dtype]}){expr})" if dtype in _NARROW else expr
        case App(op, _):
            raise ValueError(f"unsupported op {op!r}")
