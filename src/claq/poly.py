from collections.abc import Sequence
from functools import reduce

import islpy as isl

from claq.ir import (
    Add,
    And,
    Cond,
    Ctrl,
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
)


def isl_space(proc: Proc, dims: Sequence[str]) -> isl.Space:
    return isl.Space.create_from_names(
        isl.DEFAULT_CONTEXT, set=list(dims), params=list(proc.sizes)
    )


def ctrl_to_isl(e: Ctrl, sp: isl.Space) -> isl.Aff:
    ls = isl.LocalSpace.from_space(sp)

    def go(e: Ctrl) -> isl.Aff:
        match e:
            case Var(name):
                for t in (isl.dim_type.set, isl.dim_type.param):
                    pos = sp.find_dim_by_name(t, name)
                    if pos >= 0:
                        return isl.Aff.var_on_domain(ls, t, pos)
                raise KeyError(name)
            case Lit(value):
                return isl.Aff.val_on_domain(
                    ls, isl.Val.int_from_si(isl.DEFAULT_CONTEXT, value)
                )
            case Add(lhs, rhs):
                return go(lhs) + go(rhs)
            case Sub(lhs, rhs):
                return go(lhs) - go(rhs)
            case Mul(lhs, rhs):
                return go(rhs).scale_val(isl.Val.int_from_si(isl.DEFAULT_CONTEXT, lhs))
            case Div(lhs, rhs):
                return (
                    go(lhs)
                    .scale_down_val(isl.Val.int_from_si(isl.DEFAULT_CONTEXT, rhs))
                    .floor()
                )
            case Mod(lhs, rhs):
                return go(lhs).mod_val(isl.Val.int_from_si(isl.DEFAULT_CONTEXT, rhs))

    return go(e)


def cond_to_isl(q: Cond, sp: isl.Space) -> isl.Set:
    match q:
        case Eq(lhs, rhs):
            return ctrl_to_isl(lhs, sp).eq_set(ctrl_to_isl(rhs, sp))
        case Lt(lhs, rhs):
            return ctrl_to_isl(lhs, sp).lt_set(ctrl_to_isl(rhs, sp))
        case Le(lhs, rhs):
            return ctrl_to_isl(lhs, sp).le_set(ctrl_to_isl(rhs, sp))
        case And(lhs, rhs):
            return cond_to_isl(lhs, sp).intersect(cond_to_isl(rhs, sp))
        case Or(lhs, rhs):
            return cond_to_isl(lhs, sp).union(cond_to_isl(rhs, sp))


# ∀ x ∈ sizes. x > 0 ∧ ⋀ requires
def premises_to_isl(proc: Proc) -> isl.Set:
    sp = isl_space(proc, ())
    zero = ctrl_to_isl(Lit(0), sp)
    out = isl.Set.universe(sp)
    for x in proc.sizes:
        out = out.intersect(zero.lt_set(ctrl_to_isl(Var(x), sp)))
    for q in proc.requires:
        out = out.intersect(cond_to_isl(q, sp))
    return out.params()


# Feautrier §2.3 eq. (1)-(2), §6: D(s) = { a | ⋀ (lo ≤ v < hi) ∧ ⋀ guards ∧ premises }
def domain_to_isl(
    proc: Proc, loops: tuple[Loop, ...], guards: tuple[Guard, ...]
) -> isl.Set:
    sp = isl_space(proc, [v for v, _, _ in loops])
    out = isl.Set.universe(sp)
    for v, lo, hi in loops:
        x = ctrl_to_isl(Var(v), sp)
        out = out.intersect(ctrl_to_isl(lo, sp).le_set(x))
        out = out.intersect(x.lt_set(ctrl_to_isl(hi, sp)))
    for q, yes in guards:
        test = cond_to_isl(q, sp)
        out = out.intersect(test) if yes else out.subtract(test)
    return out.intersect_params(premises_to_isl(proc))


# Exo §3.1; Halide TV §4.4 (S-Assign): ⋀ (0 ≤ i < d)
def bounds_to_isl(idxs: Sequence[Ctrl], dims: Sequence[Ctrl], sp: isl.Space) -> isl.Set:
    zero = ctrl_to_isl(Lit(0), sp)
    out = isl.Set.universe(sp)
    for i, d in zip(idxs, dims, strict=True):
        x = ctrl_to_isl(i, sp)
        out = out.intersect(zero.le_set(x)).intersect(x.lt_set(ctrl_to_isl(d, sp)))
    return out


# Feautrier §3.1: M[f(a)] : D(s) → A
def access_map(dom: isl.Set, idxs: Sequence[Ctrl], target: str | None) -> isl.Map:
    sp = dom.get_space()
    parts = [
        isl.PwMultiAff.from_pw_aff(isl.PwAff.from_aff(ctrl_to_isl(i, sp))) for i in idxs
    ]
    m = isl.Map.from_pw_multi_aff(reduce(lambda a, b: a.flat_range_product(b), parts))
    if target is not None:
        m = m.set_tuple_name(isl.dim_type.out, target)
    return m.intersect_domain(dom)


# premise ⊆ goal ⟺ premise \ goal = ∅
def prove_isl(where: str, premise: isl.Set, goal: isl.Set) -> None:
    bad = premise.subtract(goal)
    if not bad.is_empty():
        raise ValueError(f"{where}: {bad.sample_point()}")


def _sum_terms(terms: list[Ctrl], const: int) -> Ctrl:
    if const or not terms:
        terms = [*terms, Lit(const)]
    return reduce(Add, terms)


# Feautrier §3.3.1: isl.Aff → quasi-affine form
def aff_to_ctrl(a: isl.Aff) -> Ctrl:
    den = a.get_denominator_val()
    terms: list[Ctrl] = []
    for t in (isl.dim_type.param, isl.dim_type.in_):
        for j in range(a.dim(t)):
            c = a.get_coefficient_val(t, j).mul(den).to_python()
            if c:
                name = a.get_dim_name(t, j)
                assert name is not None
                terms.append(Var(name) if c == 1 else Mul(c, Var(name)))
    for j in range(a.dim(isl.dim_type.div)):
        c = a.get_coefficient_val(isl.dim_type.div, j).mul(den).to_python()
        if c:
            div = aff_to_ctrl(a.get_div(j))
            terms.append(div if c == 1 else Mul(c, div))
    num = _sum_terms(terms, a.get_constant_val().mul(den).to_python())
    d = den.to_python()
    return num if d == 1 else Div(num, d)


def _constraint_to_cond(c: isl.Constraint) -> Cond:
    terms: list[Ctrl] = []
    for t in (isl.dim_type.param, isl.dim_type.set):
        for j in range(c.dim(t)):
            k = c.get_coefficient_val(t, j).to_python()
            if k:
                name = c.get_dim_name(t, j)
                assert name is not None
                terms.append(Var(name) if k == 1 else Mul(k, Var(name)))
    for j in range(c.dim(isl.dim_type.div)):
        k = c.get_coefficient_val(isl.dim_type.div, j).to_python()
        if k:
            div = aff_to_ctrl(c.get_div(j))
            terms.append(div if k == 1 else Mul(k, div))
    e = _sum_terms(terms, c.get_constant_val().to_python())
    return Eq(e, Lit(0)) if c.is_equality() else Le(Lit(0), e)


# Feautrier §3.3.1: isl.Set → ⋁ ⋀ (e = 0 | 0 ≤ e)
def set_to_cond(s: isl.Set) -> Cond | None:
    disjuncts: list[Cond] = []
    for b in s.compute_divs().get_basic_sets():
        parts = [_constraint_to_cond(c) for c in b.get_constraints()]
        if not parts:
            return None
        disjuncts.append(reduce(And, parts))
    if not disjuncts:
        return Lt(Lit(0), Lit(0))
    return reduce(Or, disjuncts)
