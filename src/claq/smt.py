from collections.abc import Iterator

import z3

from claq.ir import (
    Add,
    And,
    Cond,
    Ctrl,
    Data,
    Div,
    Eq,
    Guard,
    Le,
    Lit,
    Loop,
    Lt,
    Mod,
    Mul,
    Or,
    Proc,
    Sub,
    Var,
    fold_data,
)

type SymEnv = dict[str, z3.ArithRef]

# Halide TV §7.3: abstract data sort (QF_UFLIA)
DATA = z3.DeclareSort("Data")


def atom(name: str, args: list[z3.ArithRef]) -> z3.ExprRef:
    return z3.Function(f"v.{name}", *([z3.IntSort()] * len(args)), DATA)(*args)


def ctrl_to_z3(e: Ctrl, env: SymEnv) -> z3.ArithRef:
    match e:
        case Var(name) if name in env:
            return env[name]
        case Lit(v) if type(v) is int:
            return z3.IntVal(v)
        case Add(a, b):
            return ctrl_to_z3(a, env) + ctrl_to_z3(b, env)
        case Sub(a, b):
            return ctrl_to_z3(a, env) - ctrl_to_z3(b, env)
        case Mul(c, x) if type(c) is int:
            return c * ctrl_to_z3(x, env)
        case Div(a, d) if type(d) is int:
            return ctrl_to_z3(a, env) / d
        case Mod(a, d) if type(d) is int:
            return ctrl_to_z3(a, env) % d
        case _:
            raise ValueError("invalid control expression")


def cond_to_z3(q: Cond, env: SymEnv) -> z3.BoolRef:
    match q:
        case Eq(a, b):
            return ctrl_to_z3(a, env) == ctrl_to_z3(b, env)
        case Lt(a, b):
            return ctrl_to_z3(a, env) < ctrl_to_z3(b, env)
        case Le(a, b):
            return ctrl_to_z3(a, env) <= ctrl_to_z3(b, env)
        case And(a, b):
            return z3.And(cond_to_z3(a, env), cond_to_z3(b, env))
        case Or(a, b):
            return z3.Or(cond_to_z3(a, env), cond_to_z3(b, env))
        case _:
            raise ValueError("invalid condition")


def app_to_z3(op: str, args: tuple[z3.ExprRef, ...]) -> z3.ExprRef:
    return z3.Function(f"op.{op}.{len(args)}", *([DATA] * len(args)), DATA)(*args)


def data_to_z3(e: Data, reads: Iterator[z3.ExprRef]) -> z3.ExprRef:
    return fold_data(e, lambda _: next(reads), app_to_z3)


# ⋀ (x > 0) ∧ ⋀ requires
def premises_to_z3(p: Proc) -> list[z3.BoolRef]:
    env: SymEnv = {x: z3.Int(x) for x in p.sizes}
    return [env[x] > 0 for x in p.sizes] + [cond_to_z3(q, env) for q in p.requires]


def instance_env(p: Proc, loops: tuple[Loop, ...]) -> SymEnv:
    env: SymEnv = {x: z3.Int(x) for x in p.sizes}
    return env | {v: z3.Int(f"{v}@") for v, _, _ in loops}


def at_env(
    p: Proc, loops: tuple[Loop, ...], point: tuple[Ctrl, ...], env: SymEnv
) -> SymEnv:
    out: SymEnv = {x: z3.Int(x) for x in p.sizes}
    return out | {
        v: ctrl_to_z3(e, env) for (v, _, _), e in zip(loops, point, strict=True)
    }


# ⋀ (lo ≤ v < hi) ∧ ⋀ guards
def domain_to_z3(
    loops: tuple[Loop, ...], guards: tuple[Guard, ...], env: SymEnv
) -> z3.BoolRef:
    parts: list[z3.BoolRef] = []
    for v, lo, hi in loops:
        parts += [ctrl_to_z3(lo, env) <= env[v], env[v] < ctrl_to_z3(hi, env)]
    for q, yes in guards:
        c = cond_to_z3(q, env)
        parts.append(c if yes else z3.Not(c))
    return z3.And(parts)


# ⋀ (0 ≤ i < d)
def bounds_to_z3(
    idxs: tuple[Ctrl, ...], dims: tuple[Ctrl, ...], env: SymEnv
) -> z3.BoolRef:
    parts: list[z3.BoolRef] = []
    for i, d in zip(idxs, dims, strict=True):
        x = ctrl_to_z3(i, env)
        parts += [0 <= x, x < ctrl_to_z3(d, env)]
    return z3.And(parts)


# (⋀ premises ⟹ goal) ⟺ UNSAT(⋀ premises ∧ ¬goal)
def prove_z3(where: str, premises: list[z3.BoolRef], goal: z3.BoolRef) -> None:
    solver = z3.SolverFor("QF_UFLIA")
    solver.add(*premises, z3.Not(goal))
    res = solver.check()
    if res == z3.sat:
        raise ValueError(f"{where}: {solver.model()}")
    if res != z3.unsat:
        raise ValueError(f"{where}: {solver.reason_unknown()}")
