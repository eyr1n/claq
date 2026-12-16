import ast
import builtins
import inspect
import textwrap
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import reduce
from typing import Any, Literal, Self, overload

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


def parallel(iterations: range, /) -> range:
    raise NotImplementedError


f32, f64, i8, u8, i16, u16, i32, u32, i64, u64 = DType


class _Strided: ...


def strided(n: int, /) -> _Strided:
    raise NotImplementedError


def select(x: float, v: float, y: float, z: float, /) -> float:
    raise NotImplementedError


def sqrt(x: float, /) -> float:
    raise NotImplementedError


def exp(x: float, /) -> float:
    raise NotImplementedError


def pow(x: float, y: float, /) -> float:
    raise NotImplementedError


class buf:
    @overload
    def __getitem__(self, idx: int | tuple[int, ...]) -> float: ...
    @overload
    def __getitem__(self, idx: slice | tuple[int | slice, ...]) -> Self: ...
    def __getitem__(self, idx: Any) -> Any:
        raise NotImplementedError

    def __setitem__(self, idx: int | tuple[int, ...], val: float) -> None:
        raise NotImplementedError


def view(
    b: buf,
    dims: tuple[int | _Strided, ...],
    dtype: DType,
    mem: type[Memory] = CMemory,
    /,
) -> buf:
    raise NotImplementedError


def alloc(
    dims: tuple[int, ...], dtype: DType, mem: type[Memory] | None = None, /
) -> buf:
    raise NotImplementedError


def proc[**P](f: Callable[P, None]) -> Proc[P]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(f))).body[0]
    if not isinstance(tree, ast.FunctionDef):
        raise TypeError("expected function definition")
    env = {
        **vars(builtins),
        **getattr(f, "__globals__", {}),
        **inspect.getclosurevars(f).nonlocals,
    }
    return _Lower(tree, env).proc()


def instr[**P](
    template: str, global_: str = ""
) -> Callable[[Callable[P, None]], Proc[P]]:
    def decorate(f: Callable[P, None]) -> Proc[P]:
        return replace(proc(f), instr=template, global_=global_)

    return decorate


type _ExprType = DType | Literal["float"] | None


def _merge_dtype(a: _ExprType, b: _ExprType) -> _ExprType:
    if a is None:
        return b
    if b is None or a == b:
        return a
    if a == "float" and b in (DType.f32, DType.f64):
        return b
    if b == "float" and a in (DType.f32, DType.f64):
        return a
    raise TypeError(f"dtype mismatch: {a} vs {b}")


@dataclass(frozen=True)
class _Lower:
    tree: ast.FunctionDef
    env: Mapping[str, Any]

    def lookup(self, node: ast.expr) -> Any:
        match node:
            case ast.Name(name):
                return self.env.get(name)
            case ast.Attribute(value, name):
                return getattr(self.lookup(value), name, None)
            case _:
                return None

    def proc(self) -> Proc:
        a = self.tree.args
        if a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults:
            raise SyntaxError("unsupported parameter syntax")
        order: list[tuple[str, bool]] = []
        for p in a.args:
            ann = self.lookup(p.annotation) if p.annotation is not None else None
            if ann is int:
                order.append((p.arg, False))
            elif ann is buf:
                order.append((p.arg, True))
            else:
                raise TypeError(f"unsupported parameter type for {p.arg!r}")

        scope = frozenset(name for name, is_buf in order if not is_buf)
        raw_set = frozenset(name for name, is_buf in order if is_buf)
        body = self.tree.body
        if ast.get_docstring(self.tree) is not None:
            body = body[1:]

        bound: dict[str, Buf] = {}
        arrays: dict[str, tuple[DType, int]] = {}
        requires: list[Cond] = []
        while body:
            match body[0]:
                case ast.Assert(test):
                    requires.append(self.cond(test, scope))
                    body = body[1:]
                case ast.Assign(
                    [ast.Name(local)],
                    ast.Call(f, [ast.Name(param), *rest], []),
                ) if self.lookup(f) is view:
                    if param not in raw_set:
                        raise NameError(f"unknown buffer parameter {param!r}")
                    if param in bound:
                        raise ValueError(f"duplicate view for {param!r}")
                    if local not in (param, "_"):
                        raise ValueError(f"view must bind to {param!r}")
                    dtype, dims, flags, mem = self.parse_spec(
                        rest, scope, allow_strided=True
                    )
                    place = CMemory if mem is None else mem
                    if any(flags) and not issubclass(place, CMemory):
                        raise TypeError("strided window requires CMemory")
                    bound[param] = Buf(param, dims, dtype, place, flags)
                    if local != "_":
                        arrays[param] = (dtype, len(dims))
                    body = body[1:]
                case _:
                    break

        params: tuple[str | Buf, ...] = tuple(
            bound[name] if is_buf else name for name, is_buf in order
        )
        stmts = self.block(body, scope, arrays, raw_set)
        return Proc(params, tuple(requires), stmts, None, "", self.tree.name)

    def parse_spec(
        self, args: list[ast.expr], scope: frozenset[str], *, allow_strided: bool
    ) -> tuple[DType, tuple[Ctrl, ...], tuple[bool, ...], type[Memory] | None]:
        if len(args) not in (2, 3):
            raise SyntaxError("expected dims, dtype[, mem]")
        dims_node, dtype_node, *mem_nodes = args
        if not isinstance(dims_node, ast.Tuple):
            raise TypeError("dims must be a tuple")
        if not dims_node.elts:
            raise ValueError("empty dims")
        dt = self.lookup(dtype_node)
        if not isinstance(dt, DType):
            raise TypeError("expected element type")
        dims: list[Ctrl] = []
        flags: list[bool] = []
        for e in dims_node.elts:
            match e:
                case ast.Call(f, [dim], []) if self.lookup(f) is strided:
                    if not allow_strided:
                        raise SyntaxError("strided only allowed in view")
                    dims.append(self.ctrl(dim, scope))
                    flags.append(True)
                case _:
                    dims.append(self.ctrl(e, scope))
                    flags.append(False)
        mem: type[Memory] | None = None
        if mem_nodes and not (
            not allow_strided
            and isinstance(mem_nodes[0], ast.Constant)
            and mem_nodes[0].value is None
        ):
            m = self.lookup(mem_nodes[0])
            if not (isinstance(m, type) and issubclass(m, Memory)):
                raise TypeError("expected Memory subclass")
            mem = m
        return dt, tuple(dims), tuple(flags), mem

    def block(
        self,
        body: list[ast.stmt],
        scope: frozenset[str],
        arrays: dict[str, tuple[DType, int]],
        reserved: frozenset[str],
    ) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for i, s in enumerate(body):
            match s:
                case ast.Pass():
                    continue
                case ast.Assign([ast.Name(name)], ast.Call(f, args, [])) if (
                    self.lookup(f) is alloc
                ):
                    if name in scope or name in arrays or name in reserved:
                        raise ValueError(f"duplicate name {name!r}")
                    dtype, dims, _, mem = self.parse_spec(
                        args, scope, allow_strided=False
                    )
                    rest = self.block(
                        body[i + 1 :],
                        scope,
                        arrays | {name: (dtype, len(dims))},
                        reserved | {name},
                    )
                    out.append(Alloc(name, dims, dtype, mem, rest))
                    return tuple(out)
                case _:
                    out.append(self.stmt(s, scope, arrays, reserved))
        return tuple(out)

    def stmt(
        self,
        s: ast.stmt,
        scope: frozenset[str],
        arrays: dict[str, tuple[DType, int]],
        reserved: frozenset[str],
    ) -> Stmt:
        match s:
            case ast.Assign([ast.Subscript() as target], value):
                at = self.read(target, scope, arrays)
                rhs, dt = self.data(value, scope, arrays, reserved)
                _merge_dtype(dt, arrays[at.buf][0])
                return Assign(at.buf, at.idxs, rhs)
            case ast.AugAssign(ast.Subscript() as target, ast.Add(), value):
                at = self.read(target, scope, arrays)
                rhs, dt = self.data(value, scope, arrays, reserved)
                _merge_dtype(dt, arrays[at.buf][0])
                return Assign(at.buf, at.idxs, App("add", (at, rhs)))
            case ast.For(ast.Name(var), it, body, []):
                is_par = False
                match it:
                    case ast.Call(wrapper, [inner], []) if (
                        self.lookup(wrapper) is parallel
                    ):
                        is_par, it = True, inner
                if not (
                    isinstance(it, ast.Call)
                    and self.lookup(it.func) is range
                    and not it.keywords
                ):
                    raise SyntaxError("unsupported for target")
                if var in scope or var in arrays or var in reserved:
                    raise ValueError(f"duplicate name {var!r}")
                match [self.ctrl(a, scope) for a in it.args]:
                    case [hi]:
                        lo: Ctrl = Lit(0)
                    case [lo, hi]:
                        pass
                    case _:
                        raise TypeError("range takes 1 or 2 arguments")
                return For(
                    var,
                    lo,
                    hi,
                    self.block(body, scope | {var}, arrays, reserved),
                    is_par,
                )
            case ast.If(test, body, orelse):
                return If(
                    self.cond(test, scope),
                    self.block(body, scope, arrays, reserved),
                    self.block(orelse, scope, arrays, reserved),
                )
            case ast.Expr(ast.Call(f, args, [])) if isinstance(self.lookup(f), Proc):
                return self.call(self.lookup(f), args, scope, arrays)
            case _:
                raise SyntaxError("unsupported statement")

    def call(
        self,
        p: Proc,
        args: list[ast.expr],
        scope: frozenset[str],
        arrays: dict[str, tuple[DType, int]],
    ) -> Call:
        out: list[Ctrl | Window] = []
        for a, param in zip(args, p.params, strict=True):
            if isinstance(param, str):
                out.append(self.ctrl(a, scope))
                continue
            match a:
                case ast.Subscript(ast.Name(name), idxs) if name in arrays:
                    dtype, rank = arrays[name]
                    elts = idxs.elts if isinstance(idxs, ast.Tuple) else [idxs]
                    if len(elts) != rank:
                        raise TypeError(f"rank mismatch for {name!r}")
                    if dtype != param.dtype:
                        raise TypeError(f"dtype mismatch for {param.name!r}")
                    win_idxs: list[Ctrl | Interval] = []
                    for d in elts:
                        match d:
                            case ast.Slice(ast.expr() as lo, ast.expr() as hi, None):
                                win_idxs.append(
                                    Interval(self.ctrl(lo, scope), self.ctrl(hi, scope))
                                )
                            case ast.Slice():
                                raise SyntaxError("window slice requires lo:hi")
                            case _:
                                win_idxs.append(self.ctrl(d, scope))
                    w = Window(name, tuple(win_idxs))
                    if sum(isinstance(d, Interval) for d in w.idxs) != len(param.dims):
                        raise TypeError(f"rank mismatch for {param.name!r}")
                    out.append(w)
                case _:
                    raise TypeError(f"expected buffer window for {param.name!r}")
        return Call(p, tuple(out))

    def cond(self, e: ast.expr, scope: frozenset[str]) -> Cond:
        match e:
            case ast.BoolOp(op, values):
                join = And if isinstance(op, ast.And) else Or
                return reduce(join, [self.cond(v, scope) for v in values])
            case ast.Compare(left, ops, rights):
                sides = [self.ctrl(x, scope) for x in (left, *rights)]
                parts: list[Cond] = []
                for op, a, b in zip(ops, sides[:-1], sides[1:], strict=True):
                    match op:
                        case ast.Eq():
                            parts.append(Eq(a, b))
                        case ast.Lt():
                            parts.append(Lt(a, b))
                        case ast.LtE():
                            parts.append(Le(a, b))
                        case ast.Gt():
                            parts.append(Lt(b, a))
                        case ast.GtE():
                            parts.append(Le(b, a))
                        case _:
                            raise SyntaxError("unsupported comparison")
                return reduce(And, parts)
            case _:
                raise SyntaxError("unsupported condition")

    def ctrl(self, e: ast.expr, scope: frozenset[str]) -> Ctrl:
        match e:
            case ast.Constant(v) if type(v) is int:
                return Lit(v)
            case ast.Name(name):
                if name in scope:
                    return Var(name)
                v = self.lookup(e)
                if type(v) is int:
                    return Lit(v)
                raise NameError(f"unknown control name {name!r}")
            case ast.UnaryOp(ast.USub(), x):
                return Mul(-1, self.ctrl(x, scope))
            case ast.BinOp(left, op, right):
                a, b = self.ctrl(left, scope), self.ctrl(right, scope)
                match op:
                    case ast.Add():
                        return Add(a, b)
                    case ast.Sub():
                        return Sub(a, b)
                    case ast.Mult():
                        if not ctrl_vars(a):
                            return Mul(eval_ctrl(a, {}), b)
                        if not ctrl_vars(b):
                            return Mul(eval_ctrl(b, {}), a)
                        raise ValueError("non-affine multiplication")
                    case ast.FloorDiv() | ast.Mod():
                        c = eval_ctrl(b, {})
                        return Div(a, c) if isinstance(op, ast.FloorDiv) else Mod(a, c)
        raise SyntaxError("unsupported control expression")

    def read(
        self,
        e: ast.Subscript,
        scope: frozenset[str],
        arrays: dict[str, tuple[DType, int]],
    ) -> Read:
        match e.value:
            case ast.Name(name) if name in arrays:
                _, rank = arrays[name]
                elts = e.slice.elts if isinstance(e.slice, ast.Tuple) else [e.slice]
                idxs = tuple(self.ctrl(x, scope) for x in elts)
                if len(idxs) != rank:
                    raise TypeError(f"rank mismatch for {name!r}")
                return Read(name, idxs)
            case _:
                raise NameError("unknown buffer")

    def data(
        self,
        e: ast.expr,
        scope: frozenset[str],
        arrays: dict[str, tuple[DType, int]],
        reserved: frozenset[str],
    ) -> tuple[Data, _ExprType]:
        match e:
            case ast.Constant(int() | float() as v) if type(v) is not bool:
                lit = App("neg", (App(str(-v), ()),)) if v < 0 else App(str(v), ())
                return lit, ("float" if type(v) is float else None)
            case ast.Name(name) if (
                name not in scope and name not in arrays and name not in reserved
            ):
                v = self.lookup(e)
                if type(v) in (int, float):
                    lit = App("neg", (App(str(-v), ()),)) if v < 0 else App(str(v), ())
                    return lit, ("float" if type(v) is float else None)
            case ast.Subscript():
                r = self.read(e, scope, arrays)
                return r, arrays[r.buf][0]
            case ast.UnaryOp(ast.USub(), x):
                d, dt = self.data(x, scope, arrays, reserved)
                return App("neg", (d,)), dt
            case ast.Call(f, [arg], []) if isinstance(self.lookup(f), DType):
                dst: DType = self.lookup(f)
                d, src = self.data(arg, scope, arrays, reserved)
                if src == dst:
                    return d, dst
                op = (
                    f"cast_{src.name}_{dst.name}"
                    if isinstance(src, DType)
                    else f"cast_{dst.name}"
                )
                return App(op, (d,)), dst
            case ast.Call(f, [x, v, y, z], []) if self.lookup(f) is select:
                dx, dtx = self.data(x, scope, arrays, reserved)
                dv, dtv = self.data(v, scope, arrays, reserved)
                dy, dty = self.data(y, scope, arrays, reserved)
                dz, dtz = self.data(z, scope, arrays, reserved)
                dt = reduce(_merge_dtype, (dtx, dtv, dty, dtz))
                return App("select", (dx, dv, dy, dz)), dt
            case ast.Call(f, [arg], []) if self.lookup(f) is sqrt:
                d, dt = self.data(arg, scope, arrays, reserved)
                return App("sqrt", (d,)), _merge_dtype(dt, "float")
            case ast.Call(f, [arg], []) if self.lookup(f) is exp:
                d, dt = self.data(arg, scope, arrays, reserved)
                return App("exp", (d,)), _merge_dtype(dt, "float")
            case ast.Call(f, [left, right], []) if self.lookup(f) is pow:
                dl, dtl = self.data(left, scope, arrays, reserved)
                dr, dtr = self.data(right, scope, arrays, reserved)
                return App("pow", (dl, dr)), _merge_dtype(
                    _merge_dtype(dtl, dtr), "float"
                )
            case ast.BinOp(left, op, right):
                name = {
                    ast.Add: "add",
                    ast.Sub: "sub",
                    ast.Mult: "mul",
                    ast.Div: "div",
                }.get(type(op))
                if name:
                    dl, dtl = self.data(left, scope, arrays, reserved)
                    dr, dtr = self.data(right, scope, arrays, reserved)
                    return App(name, (dl, dr)), _merge_dtype(dtl, dtr)
        raise SyntaxError("unsupported data expression")
