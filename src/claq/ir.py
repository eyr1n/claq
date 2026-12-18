from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum, auto
from typing import Final

from claq.memory import Memory


class DType(Enum):
    f32 = auto()
    f64 = auto()
    i8 = auto()
    u8 = auto()
    i16 = auto()
    u16 = auto()
    i32 = auto()
    u32 = auto()
    i64 = auto()
    u64 = auto()

    def __call__(self, x: float, /) -> float:
        raise NotImplementedError


type Ctrl = Var | Lit | Add | Sub | Mul | Div | Mod


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Lit:
    value: int


@dataclass(frozen=True)
class Add:
    lhs: Ctrl
    rhs: Ctrl


@dataclass(frozen=True)
class Sub:
    lhs: Ctrl
    rhs: Ctrl


@dataclass(frozen=True)
class Mul:
    lhs: int
    rhs: Ctrl


@dataclass(frozen=True)
class Div:
    lhs: Ctrl
    rhs: int

    def __post_init__(self) -> None:
        if self.rhs <= 0:
            raise ValueError("divisor must be positive")


@dataclass(frozen=True)
class Mod:
    lhs: Ctrl
    rhs: int

    def __post_init__(self) -> None:
        if self.rhs <= 0:
            raise ValueError("divisor must be positive")


type Cond = Eq | Lt | Le | And | Or


@dataclass(frozen=True)
class Eq:
    lhs: Ctrl
    rhs: Ctrl


@dataclass(frozen=True)
class Lt:
    lhs: Ctrl
    rhs: Ctrl


@dataclass(frozen=True)
class Le:
    lhs: Ctrl
    rhs: Ctrl


@dataclass(frozen=True)
class And:
    lhs: Cond
    rhs: Cond


@dataclass(frozen=True)
class Or:
    lhs: Cond
    rhs: Cond


@dataclass(frozen=True)
class Write:
    stmt: int
    at: tuple[Ctrl, ...]


@dataclass(frozen=True)
class Input:
    buf: str
    idxs: tuple[Ctrl, ...]


type Data = Read | App[Data]
type Prophecy = Input | Write | App[Prophecy] | Branch[Prophecy]


@dataclass(frozen=True)
class Read:
    buf: str
    idxs: tuple[Ctrl, ...]


@dataclass(frozen=True)
class App[T]:
    op: str
    args: Final[tuple[T, ...]]


@dataclass(frozen=True)
class Branch[T]:
    cond: Final[Cond]
    then: Final[T]
    orelse: Final[T]


type Stmt = Assign | For | If | Alloc | Call


@dataclass(frozen=True)
class Assign:
    buf: str
    idxs: tuple[Ctrl, ...]
    rhs: Data


@dataclass(frozen=True)
class For:
    var: str
    lo: Ctrl
    hi: Ctrl
    body: tuple[Stmt, ...]
    parallel: bool


@dataclass(frozen=True)
class If:
    cond: Cond
    body: tuple[Stmt, ...]
    orelse: tuple[Stmt, ...]


@dataclass(frozen=True)
class Alloc:
    buf: str
    dims: tuple[Ctrl, ...]
    dtype: DType
    mem: type[Memory] | None
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class Interval:
    lo: Ctrl
    hi: Ctrl


@dataclass(frozen=True)
class Window:
    buf: str
    idxs: tuple[Ctrl | Interval, ...]


@dataclass(frozen=True)
class Call:
    proc: "Proc"
    args: tuple[Ctrl | Window, ...]


@dataclass(frozen=True)
class Buf:
    name: str
    dims: tuple[Ctrl, ...]
    dtype: DType
    mem: type[Memory]
    strided: tuple[bool, ...]


@dataclass(frozen=True)
class Proc[**P = ...]:
    params: tuple[str | Buf, ...]
    requires: tuple[Cond, ...]
    body: tuple[Stmt, ...]
    instr: str | None
    global_: str
    name: str

    @property
    def sizes(self) -> tuple[str, ...]:
        return tuple(p for p in self.params if isinstance(p, str))

    @property
    def bufs(self) -> tuple[Buf, ...]:
        return tuple(p for p in self.params if isinstance(p, Buf))

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> None:
        raise NotImplementedError


type Loop = tuple[str, Ctrl, Ctrl]
type Guard = tuple[Cond, bool]


def walk_stmts(body: tuple[Stmt, ...]) -> Iterator[Stmt]:
    for s in body:
        yield s
        match s:
            case For(_, _, _, inner) | Alloc(_, _, _, _, inner):
                yield from walk_stmts(inner)
            case If(_, then, orelse):
                yield from walk_stmts(then)
                yield from walk_stmts(orelse)


def eval_ctrl(e: Ctrl, env: Mapping[str, int]) -> int:
    match e:
        case Var(name):
            return env[name]
        case Lit(value):
            return value
        case Add(lhs, rhs):
            return eval_ctrl(lhs, env) + eval_ctrl(rhs, env)
        case Sub(lhs, rhs):
            return eval_ctrl(lhs, env) - eval_ctrl(rhs, env)
        case Mul(lhs, rhs):
            return lhs * eval_ctrl(rhs, env)
        case Div(lhs, rhs):
            return eval_ctrl(lhs, env) // rhs
        case Mod(lhs, rhs):
            return eval_ctrl(lhs, env) % rhs


def ctrl_vars(e: Ctrl) -> frozenset[str]:
    match e:
        case Var(name):
            return frozenset({name})
        case Lit(_):
            return frozenset()
        case Add(lhs, rhs) | Sub(lhs, rhs):
            return ctrl_vars(lhs) | ctrl_vars(rhs)
        case Mul(_, rhs):
            return ctrl_vars(rhs)
        case Div(lhs, _) | Mod(lhs, _):
            return ctrl_vars(lhs)


def subst_ctrl(e: Ctrl, m: Mapping[str, Ctrl]) -> Ctrl:
    match e:
        case Var(name):
            return m[name]
        case Lit(_):
            return e
        case Add(lhs, rhs):
            return Add(subst_ctrl(lhs, m), subst_ctrl(rhs, m))
        case Sub(lhs, rhs):
            return Sub(subst_ctrl(lhs, m), subst_ctrl(rhs, m))
        case Mul(lhs, rhs):
            return Mul(lhs, subst_ctrl(rhs, m))
        case Div(lhs, rhs):
            return Div(subst_ctrl(lhs, m), rhs)
        case Mod(lhs, rhs):
            return Mod(subst_ctrl(lhs, m), rhs)


def subst_cond(q: Cond, m: Mapping[str, Ctrl]) -> Cond:
    match q:
        case Eq(lhs, rhs):
            return Eq(subst_ctrl(lhs, m), subst_ctrl(rhs, m))
        case Lt(lhs, rhs):
            return Lt(subst_ctrl(lhs, m), subst_ctrl(rhs, m))
        case Le(lhs, rhs):
            return Le(subst_ctrl(lhs, m), subst_ctrl(rhs, m))
        case And(lhs, rhs):
            return And(subst_cond(lhs, m), subst_cond(rhs, m))
        case Or(lhs, rhs):
            return Or(subst_cond(lhs, m), subst_cond(rhs, m))


def fold_data[T](
    e: Data, read: Callable[[Read], T], app: Callable[[str, tuple[T, ...]], T]
) -> T:
    match e:
        case Read():
            return read(e)
        case App(op, args):
            return app(op, tuple(fold_data(a, read, app) for a in args))


def data_reads(e: Data) -> tuple[Read, ...]:
    return fold_data(
        e, lambda r: (r,), lambda _, args: tuple(r for arg in args for r in arg)
    )
