from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import islpy as isl
import z3

from claq.dataflow import (
    FlatProc,
    SourceFunction,
    SourceFunctions,
    compute_source_functions,
    flatten,
)
from claq.ir import (
    Alloc,
    App,
    Assign,
    Branch,
    Buf,
    Call,
    Cond,
    Ctrl,
    Eq,
    For,
    Guard,
    If,
    Input,
    Interval,
    Lit,
    Loop,
    Lt,
    Proc,
    Prophecy,
    Read,
    Stmt,
    Sub,
    Var,
    Window,
    Write,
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
    SymEnv,
    app_to_z3,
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
def _check_accesses(p: Proc) -> None:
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
                    # Exo: distinct buffer arguments per Call
                    windows = [a for a in args if isinstance(a, Window)]
                    if len({w.buf for w in windows}) < len(windows):
                        raise ValueError(f"aliased arguments in {callee.name!r}")
                    here = domain_to_isl(p, loops, guards)
                    sp = here.get_space()
                    for q in _call_conditions(s):
                        prove_isl(
                            f"precondition failed: {callee.name!r}",
                            here,
                            cond_to_isl(q, sp),
                        )
                    for w in windows:
                        prove_isl(
                            f"window out of bounds: {w.buf!r}",
                            here,
                            _window_in_bounds(w, arrays[w.buf], sp),
                        )
                    _check_accesses(callee)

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


# Halide TV §1, §4.2: prophetic annotations
@dataclass(frozen=True)
class Proof:
    claims: Mapping[int, Prophecy] = field(default_factory=dict)
    lemmas: Mapping[Proc, "Lemma"] = field(default_factory=dict)


# Exo §3.3 Fig. 2: call_eqv
@dataclass(frozen=True)
class Lemma:
    spec: Proc
    proof: Proof = field(default_factory=Proof)


def _initial(flat: FlatProc, side: str, inp: Input, env: SymEnv) -> z3.ExprRef:
    coords = [ctrl_to_z3(i, env) for i in inp.idxs]
    scope = flat.scopes.get(inp.buf)
    if scope is None:
        return atom(f"in.{inp.buf}", coords)
    return atom(f"local.{side}.{inp.buf}", [*(env[v] for v in scope), *coords])


def _rhs(
    functions: SourceFunctions,
    n: int,
    env: SymEnv,
    read: Callable[[SourceFunction, SymEnv], z3.ExprRef],
) -> z3.ExprRef | None:
    rhs = functions.flat.stmts[n].stmt.rhs
    values = []
    for i, _ in enumerate(data_reads(rhs)):
        source = functions.sources[n, i]
        if source is None:
            return None
        values.append(read(source, env))
    return data_to_z3(rhs, iter(values))


@dataclass(frozen=True)
class _Checker:
    spec: SourceFunctions
    impl: SourceFunctions
    claims: Mapping[int, Prophecy]
    facts: list[z3.BoolRef]

    def prophecy(self, expr: Prophecy, env: SymEnv) -> z3.ExprRef:
        match expr:
            case Input():
                return _initial(self.spec.flat, "spec", expr, env)
            case Write(m, at):
                return atom(f"spec.{m}", [ctrl_to_z3(i, env) for i in at])
            case App(op, args):
                return app_to_z3(op, tuple(self.prophecy(a, env) for a in args))
            case Branch(cond, then, orelse):
                return z3.If(
                    cond_to_z3(cond, env),
                    self.prophecy(then, env),
                    self.prophecy(orelse, env),
                )

    def impl_read(self, source: SourceFunction, env: SymEnv) -> z3.ExprRef:
        match source:
            case Input():
                return _initial(self.impl.flat, "impl", source, env)
            case Write(n, point):
                stmt = self.impl.flat.stmts[n]
                at = at_env(self.impl.flat.proc, stmt.loops, point, env)
                return self.prophecy(self.claims[n], at)
            case Branch(cond, then, orelse):
                return z3.If(
                    cond_to_z3(cond, env),
                    self.impl_read(then, env),
                    self.impl_read(orelse, env),
                )

    def compare(
        self,
        where: str,
        context: list[z3.BoolRef],
        lhs: z3.ExprRef,
        expected: Prophecy,
        env: SymEnv,
    ) -> None:
        dims = {b.name: b.dims for b in self.spec.flat.proc.bufs}
        definitions: list[z3.BoolRef] = []
        goals: list[z3.BoolRef] = []

        def require(expr: Prophecy, active: z3.BoolRef) -> None:
            match expr:
                case Input(buf, idxs):
                    goals.append(z3.Implies(active, bounds_to_z3(idxs, dims[buf], env)))
                case Write(m, point):
                    stmt = self.spec.flat.stmts[m]
                    at = at_env(self.spec.flat.proc, stmt.loops, point, env)
                    domain = domain_to_z3(stmt.loops, stmt.guards, at)
                    rhs = _rhs(self.spec, m, at, self.prophecy)
                    goals.append(z3.Implies(active, domain))
                    if rhs is not None:
                        definitions.append(
                            z3.Implies(
                                z3.And(active, domain), self.prophecy(expr, env) == rhs
                            )
                        )
                case App(_, args):
                    for arg in args:
                        require(arg, active)
                case Branch(cond, then, orelse):
                    test = cond_to_z3(cond, env)
                    require(then, z3.And(active, test))
                    require(orelse, z3.And(active, z3.Not(test)))

        require(expected, z3.BoolVal(True))
        goals.append(lhs == self.prophecy(expected, env))
        prove_z3(where, [*context, *definitions], z3.And(goals))

    # Halide TV §4.4, S-Assign
    def check_step(self, n: int) -> None:
        stmt = self.impl.flat.stmts[n]
        env = instance_env(self.impl.flat.proc, stmt.loops)
        lhs = _rhs(self.impl, n, env, self.impl_read)
        if lhs is None:
            return
        self.compare(
            f"statement {n}",
            [*self.facts, domain_to_z3(stmt.loops, stmt.guards, env)],
            lhs,
            self.claims[n],
            env,
        )

    # Halide TV §2: premises ∧ bounds(pos) ⟹ out_impl(pos) = out_spec(pos)
    def check_output(self, buf: Buf) -> None:
        spec_vars, spec_source = self.spec.output_sources[buf.name]
        impl_vars, impl_source = self.impl.output_sources[buf.name]
        if spec_source is None or impl_source is None:
            return
        sizes: SymEnv = {x: z3.Int(x) for x in self.spec.flat.proc.sizes}
        pos = [z3.FreshInt("at") for _ in impl_vars]
        impl_env = sizes | dict(zip(impl_vars, pos, strict=True))
        spec_env = sizes | dict(zip(spec_vars, pos, strict=True))
        inside = bounds_to_z3(tuple(Var(v) for v in impl_vars), buf.dims, impl_env)
        self.compare(
            f"output {buf.name!r}",
            [*self.facts, inside],
            self.impl_read(impl_source, impl_env),
            spec_source,
            spec_env,
        )


def check(spec: Proc, impl: Proc, proof: Proof | None = None) -> None:
    if proof is None:
        proof = Proof()
    if (spec.params, spec.requires) != (impl.params, impl.requires):
        raise TypeError("signature mismatch")

    for p in (spec, impl):
        _check_accesses(p)
        _check_parallel(p)

    for g, lemma in proof.lemmas.items():
        check(lemma.spec, g, lemma.proof)

    use = {g: lemma.spec for g, lemma in proof.lemmas.items()}
    spec_sources = compute_source_functions(spec)
    impl_sources = compute_source_functions(impl, use)
    claims = proof.claims
    statements = range(len(impl_sources.flat.stmts))
    for n in claims:
        if type(n) is not int or n not in statements:
            raise ValueError(f"invalid impl statement {n}")
    if missing := sorted(set(statements) - claims.keys()):
        raise ValueError(f"missing prophecy for impl statements {missing}")

    ranks = {b.name: len(b.dims) for b in spec.bufs}
    writes = spec_sources.flat.stmts

    def validate(expr: Prophecy) -> None:
        match expr:
            case Input(buf, idxs):
                if buf not in ranks:
                    raise ValueError(f"unknown input buffer {buf!r}")
                if len(idxs) != ranks[buf]:
                    raise ValueError(f"wrong input rank for {buf!r}")
            case Write(m, at):
                if type(m) is not int or not 0 <= m < len(writes):
                    raise ValueError(f"invalid spec statement {m}")
                if len(at) != len(writes[m].loops):
                    raise ValueError(f"wrong iteration rank for spec statement {m}")
            case App(_, args):
                for arg in args:
                    validate(arg)
            case Branch(_, then, orelse):
                validate(then)
                validate(orelse)
            case _:
                raise ValueError("invalid prophecy")

    for expr in claims.values():
        validate(expr)
    checker = _Checker(spec_sources, impl_sources, claims, premises_to_z3(spec))
    for n in statements:
        checker.check_step(n)
    for buf in spec.bufs:
        checker.check_output(buf)
