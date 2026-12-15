from collections.abc import Mapping
from dataclasses import dataclass, field

import islpy as isl
import z3

from claq.dataflow import Case, Dataflow, Input, Write, analyze, flatten
from claq.ir import (
    Alloc,
    Assign,
    Buf,
    Call,
    Cond,
    Ctrl,
    Eq,
    For,
    Guard,
    If,
    Interval,
    Lit,
    Loop,
    Lt,
    Proc,
    Read,
    Stmt,
    Sub,
    Var,
    Window,
    data_reads,
    subst_cond,
    subst_ctrl,
)
from claq.poly import (
    access_map,
    bounds_to_isl,
    cond_to_isl,
    ctrl_to_isl,
    domain_to_isl,
    isl_space,
    premises_to_isl,
    prove_isl,
)
from claq.smt import (
    DATA,
    SymEnv,
    at_env,
    atom,
    bounds_to_z3,
    cond_to_z3,
    ctrl_to_z3,
    data_to_z3,
    domain_to_z3,
    instance_env,
    premises_to_z3,
    prove_z3,
)


# Exo: distinct buffer arguments per Call
def _check_aliasing(p: Proc) -> None:
    def go(body: tuple[Stmt, ...]) -> None:
        for s in body:
            match s:
                case For(_, _, _, inner) | Alloc(_, _, _, _, inner):
                    go(inner)
                case If(_, then, orelse):
                    go(then)
                    go(orelse)
                case Call(callee, args):
                    names = [a.buf for a in args if isinstance(a, Window)]
                    if len(set(names)) < len(names):
                        raise ValueError(f"aliased arguments in {callee.name!r}")
                    _check_aliasing(callee)

    go(p.body)


# Exo §3.1 Fig. 1 (Assert Check): ⋀ (n > 0) ∧ ⋀ requires[sizes] ∧ ⋀ (hi - lo = d[sizes])
def _call_conditions(c: Call) -> list[Cond]:
    p = c.proc
    sizes = {
        param: a
        for param, a in zip(p.params, c.args, strict=True)
        if isinstance(param, str) and not isinstance(a, Window)
    }
    out: list[Cond] = [Lt(Lit(0), n) for n in sizes.values()]
    out += [subst_cond(q, sizes) for q in p.requires]
    for param, a in zip(p.params, c.args, strict=True):
        if isinstance(param, Buf) and isinstance(a, Window):
            spans = [d for d in a.idxs if isinstance(d, Interval)]
            for r, d in zip(spans, param.dims, strict=True):
                out.append(Eq(Sub(r.hi, r.lo), subst_ctrl(d, sizes)))
    return out


# Exo §3.1 (Bounds Check): ⋀ (0 ≤ lo ≤ hi ≤ dim) ∧ ⋀ (0 ≤ idx < dim)
def _window_in_bounds(w: Window, dims: tuple[Ctrl, ...], sp: isl.Space) -> isl.Set:
    zero = ctrl_to_isl(Lit(0), sp)
    out = isl.Set.universe(sp)
    for d, n in zip(w.idxs, dims, strict=True):
        size = ctrl_to_isl(n, sp)
        if isinstance(d, Interval):
            lo, hi = ctrl_to_isl(d.lo, sp), ctrl_to_isl(d.hi, sp)
            out = (
                out.intersect(zero.le_set(lo))
                .intersect(lo.le_set(hi))
                .intersect(hi.le_set(size))
            )
        else:
            x = ctrl_to_isl(d, sp)
            out = out.intersect(zero.le_set(x)).intersect(x.lt_set(size))
    return out


# Exo §3.1 Fig. 1 (Bounds Check, Assert Check):
# D(s) ⊆ (dims ≥ 0 ∧ bounds ∧ call_conditions ∧ window_bounds)
def _check_bounds(p: Proc) -> None:
    whole = domain_to_isl(p, (), ())
    zero_whole = ctrl_to_isl(Lit(0), whole.get_space())
    for b in p.bufs:
        for d in b.dims:
            prove_isl(
                f"negative dimension: {b.name!r}",
                whole,
                zero_whole.le_set(ctrl_to_isl(d, whole.get_space())),
            )

    def go(
        body: tuple[Stmt, ...],
        loops: tuple[Loop, ...],
        guards: tuple[Guard, ...],
        arrays: dict[str, tuple[Ctrl, ...]],
    ) -> None:
        for s in body:
            match s:
                case For(var, lo, hi, inner):
                    go(inner, (*loops, (var, lo, hi)), guards, arrays)
                case If(cond, then, orelse):
                    go(then, loops, (*guards, (cond, True)), arrays)
                    go(orelse, loops, (*guards, (cond, False)), arrays)
                case Assign(buf, idxs, rhs):
                    here = domain_to_isl(p, loops, guards)
                    sp = here.get_space()
                    for r in (Read(buf, idxs), *data_reads(rhs)):
                        prove_isl(
                            f"out of bounds: {r.buf!r}",
                            here,
                            bounds_to_isl(r.idxs, arrays[r.buf], sp),
                        )
                case Alloc(buf, dims, _, _, inner):
                    here = domain_to_isl(p, loops, guards)
                    sp = here.get_space()
                    zero = ctrl_to_isl(Lit(0), sp)
                    for d in dims:
                        prove_isl(
                            f"negative dimension: {buf!r}",
                            here,
                            zero.le_set(ctrl_to_isl(d, sp)),
                        )
                    go(inner, loops, guards, {**arrays, buf: dims})
                case Call(callee, args):
                    here = domain_to_isl(p, loops, guards)
                    sp = here.get_space()
                    for q in _call_conditions(s):
                        prove_isl(
                            f"precondition failed: {callee.name!r}",
                            here,
                            cond_to_isl(q, sp),
                        )
                    for w in args:
                        if isinstance(w, Window):
                            prove_isl(
                                f"window out of bounds: {w.buf!r}",
                                here,
                                _window_in_bounds(w, arrays[w.buf], sp),
                            )
                    _check_bounds(callee)

    go(p.body, (), (), {b.name: b.dims for b in p.bufs})


# Exo §5.5-5.7 (Commutes, -A(a), ⋃_x), §9; Halide TV §4.3-4.4 (U-Par, S-ParLoop):
# ∀ i < i'. (Wr(i) ∩ All(i') = ∅) ∧ (All(i) ∩ Wr(i') = ∅)
def _check_parallel(p: Proc) -> None:
    flat = flatten(p)
    for var, region in flat.parallel:
        if not region:
            continue
        loops = flat.stmts[region.start].loops
        k = [v for v, _, _ in loops].index(var)
        names = [v for v, _, _ in loops[: k + 1]]
        writes = everything = isl.UnionMap("{ }")

        for n in region:
            s = flat.stmts[n]
            here = domain_to_isl(p, s.loops, s.guards)
            accesses = [(s.stmt.buf, s.stmt.idxs, True)] + [
                (r.buf, r.idxs, False) for r in data_reads(s.stmt.rhs)
            ]
            for buf, idxs, is_write in accesses:
                # Exo §5.5 (-A(a)); Halide TV Fig. 5 (S-Allocate)
                if var in flat.scopes.get(buf, ()):
                    continue
                m = access_map(here, idxs, f"A_{buf}")
                # Exo §5.4 (⋃_x)
                m = m.project_out(isl.dim_type.in_, k + 1, len(s.loops) - k - 1)
                u = isl.UnionMap.from_map(m.set_tuple_name(isl.dim_type.in_, "P"))
                everything = everything.union(u)
                if is_write:
                    writes = writes.union(u)

        iteration = isl.Set.universe(
            isl_space(p, names).set_tuple_name(isl.dim_type.set, "P")
        )
        order = isl.Map.from_domain_and_range(iteration, iteration)
        for j in range(k):
            order = order.equate(isl.dim_type.in_, j, isl.dim_type.out, j)
        order = order.order_lt(isl.dim_type.in_, k, isl.dim_type.out, k)

        # (Wr_1 ∩ All_2) ∪ (All_1 ∩ Wr_2)
        pairs = writes.apply_range(everything.reverse()).union(
            everything.apply_range(writes.reverse())
        )
        conflicts = pairs.intersect(isl.UnionMap.from_map(order)).intersect_params(
            premises_to_isl(p)
        )
        if not conflicts.is_empty():
            raise ValueError(f"data race in {var!r}: {conflicts.sample()}")


# Halide TV §1, §4.2: prophetic annotation (refinement mapping)
type Prophecy = Write | Input | tuple[Case, ...]


@dataclass(frozen=True)
class Proof:
    claims: Mapping[int, Prophecy] = field(default_factory=dict)
    lemmas: Mapping[Proc, "Lemma"] = field(default_factory=dict)


# Exo §3.3 Fig. 2: call_eqv
@dataclass(frozen=True)
class Lemma:
    spec: Proc
    proof: Proof = field(default_factory=Proof)


# Halide TV §2, §4.1, §4.4, §5.2: prophetic inductive verification & acyclic unfolding
@dataclass(frozen=True)
class _Verifier:
    spec: Dataflow
    impl: Dataflow
    claims: Mapping[int, Prophecy]

    def _write_sym(self, side: str, df: Dataflow, n: int, env: SymEnv) -> z3.ExprRef:
        s = df.flat.stmts[n]
        return atom(f"{side}.{n}", [env[v] for v, _, _ in s.loops])

    def _input_sym(
        self, side: str, df: Dataflow, inp: Input, env: SymEnv
    ) -> z3.ExprRef:
        coords = [ctrl_to_z3(i, env) for i in inp.idxs]
        scope = df.flat.scopes.get(inp.buf)
        if scope is None:
            return atom(f"in.{inp.buf}", coords)
        return atom(f"local.{side}.{inp.buf}", [*(env[v] for v in scope), *coords])

    def eval_prophecy(
        self, p: Prophecy, env: SymEnv, referenced: set[int]
    ) -> z3.ExprRef:
        cases = p if isinstance(p, tuple) else ((None, p),)
        result: z3.ExprRef = z3.Const("absent", DATA)
        for cond, target in reversed(cases):
            if isinstance(target, Write):
                referenced.add(target.stmt)
                s_p = self.spec.flat.stmts[target.stmt]
                e_p = at_env(self.spec.flat.proc, s_p.loops, target.at, env)
                val = self._write_sym("spec", self.spec, target.stmt, e_p)
            else:
                val = self._input_sym("spec", self.spec, target, env)
            result = val if cond is None else z3.If(cond_to_z3(cond, env), val, result)
        return result

    # Halide TV §2, §4.4, §5.2: prophecy substitution & acyclic unfolding
    def eval_cases(
        self,
        side: str,
        cases: tuple[Case, ...],
        env: SymEnv,
        visited: frozenset[int],
        referenced: set[int] | None = None,
        stop: frozenset[int] = frozenset(),
    ) -> z3.ExprRef:
        df = self.impl if side == "impl" else self.spec
        result: z3.ExprRef = z3.Const("absent", DATA)
        for cond, src in reversed(cases):
            match src:
                case Input():
                    val = self._input_sym(side, df, src, env)
                case Write(n, at):
                    s = df.flat.stmts[n]
                    e = at_env(df.flat.proc, s.loops, at, env)
                    if referenced is not None and n in self.claims:
                        val = self.eval_prophecy(self.claims[n], e, referenced)
                    elif n in stop or n in visited:
                        val = self._write_sym(side, df, n, e)
                    else:
                        val = self.eval_rhs(side, n, e, visited | {n}, referenced, stop)
            result = val if cond is None else z3.If(cond_to_z3(cond, env), val, result)
        return result

    def eval_rhs(
        self,
        side: str,
        n: int,
        env: SymEnv,
        visited: frozenset[int],
        referenced: set[int] | None = None,
        stop: frozenset[int] = frozenset(),
    ) -> z3.ExprRef:
        df = self.impl if side == "impl" else self.spec
        s = df.flat.stmts[n]
        reads = [
            self.eval_cases(side, df.reads[n, k], env, visited, referenced, stop)
            for k in range(len(data_reads(s.stmt.rhs)))
        ]
        return data_to_z3(s.stmt.rhs, iter(reads))

    # Halide TV §2, §4.4 (S-Assign):
    # premises ∧ D_impl(n) ∧ cond_k ∧ ⋀_{j<k} ¬cond_j
    #   ∧ (D_spec(m) ⟹ spec_m = rhs_spec(m)) ⟹ D_spec(m) ∧ rhs_impl(n) = spec_m
    # exhaustiveness: premises ∧ D_impl(n) ∧ ⋀_j ¬cond_j ⟹ ⊥
    def check_step(self, n: int, facts: list[z3.BoolRef]) -> None:
        s = self.impl.flat.stmts[n]
        env = instance_env(self.impl.flat.proc, s.loops)
        here = [*facts, domain_to_z3(s.loops, s.guards, env)]
        referenced: set[int] = set()
        lhs = self.eval_rhs("impl", n, env, frozenset({n}), referenced=referenced)
        stop = frozenset(referenced)

        claim = self.claims[n]
        cases = claim if isinstance(claim, tuple) else ((None, claim),)
        earlier_false: list[z3.BoolRef] = []
        exhaustive = False
        for cond, target in cases:
            if cond is None:
                branch = list(earlier_false)
                exhaustive = True
            else:
                c_z3 = cond_to_z3(cond, env)
                branch = [*earlier_false, c_z3]
                earlier_false.append(z3.Not(c_z3))

            if isinstance(target, Input):
                dims = {b.name: b.dims for b in self.spec.flat.proc.bufs}[target.buf]
                ok = bounds_to_z3(target.idxs, dims, env)
                rhs = self._input_sym("spec", self.spec, target, env)
                prove_z3(f"statement {n}", [*here, *branch], z3.And(ok, lhs == rhs))
            else:
                m = target.stmt
                s_p = self.spec.flat.stmts[m]
                e_p = at_env(self.spec.flat.proc, s_p.loops, target.at, env)
                sym = self._write_sym("spec", self.spec, m, e_p)
                ok = domain_to_z3(s_p.loops, s_p.guards, e_p)
                spec_def = z3.Implies(
                    ok,
                    sym == self.eval_rhs("spec", m, e_p, frozenset({m}), stop=stop),
                )
                prove_z3(
                    f"statement {n}",
                    [*here, *branch, spec_def],
                    z3.And(ok, lhs == sym),
                )
            if exhaustive:
                break

        if not exhaustive:
            prove_z3(
                f"statement {n}: non-exhaustive prophecy",
                [*here, *earlier_false],
                z3.BoolVal(False),
            )

    # Halide TV §2: premises ∧ bounds(pos) ⟹ out_impl(pos) = out_spec(pos)
    def check_output(self, buf: Buf, facts: list[z3.BoolRef]) -> None:
        spec_vars, spec_cases = self.spec.outputs[buf.name]
        impl_vars, impl_cases = self.impl.outputs[buf.name]
        size_env: SymEnv = {x: z3.Int(x) for x in self.spec.flat.proc.sizes}
        pos = [z3.FreshInt("at") for _ in impl_vars]
        impl_env = size_env | dict(zip(impl_vars, pos, strict=True))
        spec_env = size_env | dict(zip(spec_vars, pos, strict=True))
        inside = bounds_to_z3(tuple(Var(v) for v in impl_vars), buf.dims, impl_env)
        referenced: set[int] = set()
        lhs = self.eval_cases(
            "impl", impl_cases, impl_env, frozenset(), referenced=referenced
        )
        rhs = self.eval_cases(
            "spec", spec_cases, spec_env, frozenset(), stop=frozenset(referenced)
        )
        prove_z3(f"output {buf.name!r}", [*facts, inside], lhs == rhs)


def check(spec: Proc, impl: Proc, proof: Proof | None = None) -> None:
    if proof is None:
        proof = Proof()
    if (spec.params, spec.requires) != (impl.params, impl.requires):
        raise TypeError("signature mismatch")

    for p in (spec, impl):
        _check_aliasing(p)
        _check_bounds(p)
        _check_parallel(p)

    for g, lemma in proof.lemmas.items():
        check(lemma.spec, g, lemma.proof)

    use = {g: lemma.spec for g, lemma in proof.lemmas.items()}
    spec_df, impl_df = analyze(spec), analyze(impl, use)
    for n, claim in proof.claims.items():
        if not (0 <= n < len(impl_df.flat.stmts)):
            raise ValueError(f"invalid impl statement {n}")
        cases = claim if isinstance(claim, tuple) else ((None, claim),)
        for k, (cond, target) in enumerate(cases):
            if cond is None and k != len(cases) - 1:
                raise ValueError("default prophecy case must be last")
            if isinstance(target, Write) and not (
                0 <= target.stmt < len(spec_df.flat.stmts)
            ):
                raise ValueError(f"invalid spec statement {target.stmt}")

    verifier = _Verifier(spec_df, impl_df, proof.claims)
    facts = premises_to_z3(spec)
    for n in proof.claims:
        verifier.check_step(n, facts)
    for b in spec.bufs:
        verifier.check_output(b, facts)
