from collections.abc import Mapping
from dataclasses import dataclass
from itertools import count

import islpy as isl

from claq.ir import (
    Add,
    Alloc,
    App,
    Assign,
    Branch,
    Call,
    Ctrl,
    Data,
    For,
    Guard,
    If,
    Input,
    Interval,
    Lit,
    Loop,
    Proc,
    Read,
    Stmt,
    Var,
    Window,
    Write,
    data_reads,
    fold_data,
    subst_cond,
    subst_ctrl,
    walk_stmts,
)
from claq.poly import access_map, aff_to_ctrl, domain_to_isl, set_to_cond


# Exo App. A.1 Def. A.4, Fig. 8: φ(idxs)
def _locate(w: Window, idxs: tuple[Ctrl, ...], m: dict[str, Ctrl]) -> tuple[Ctrl, ...]:
    inner = iter(idxs)
    return tuple(
        Add(d.lo, subst_ctrl(next(inner), m)) if isinstance(d, Interval) else d
        for d in w.idxs
    )


# Exo App. A.2 Fig. 8: φ ∘ φ_win
def _compose(w: Window, m: dict[str, Ctrl], ws: dict[str, Window]) -> Window:
    outer, inner = ws[w.buf], iter(w.idxs)
    dims: list[Ctrl | Interval] = []
    for d in outer.idxs:
        if not isinstance(d, Interval):
            dims.append(d)
            continue
        match next(inner):
            case Interval(lo, hi):
                dims.append(
                    Interval(Add(d.lo, subst_ctrl(lo, m)), Add(d.lo, subst_ctrl(hi, m)))
                )
            case at:
                dims.append(Add(d.lo, subst_ctrl(at, m)))
    return Window(outer.buf, tuple(dims))


def _fresh(base: str, tag: int, used: set[str]) -> str:
    name = f"{base}_{tag}"
    while name in used:
        name += "_"
    used.add(name)
    return name


def _subst_stmt(
    s: Stmt, m: dict[str, Ctrl], ws: dict[str, Window], tag: int, used: set[str]
) -> Stmt:
    def body(
        ts: tuple[Stmt, ...], m: dict[str, Ctrl], ws: dict[str, Window]
    ) -> tuple[Stmt, ...]:
        return tuple(_subst_stmt(t, m, ws, tag, used) for t in ts)

    match s:
        case Assign(buf, idxs, rhs):

            def read(r: Read) -> Data:
                w = ws[r.buf]
                return Read(w.buf, _locate(w, r.idxs, m))

            w = ws[buf]
            return Assign(w.buf, _locate(w, idxs, m), fold_data(rhs, read, App))
        case For(var, lo, hi, ts, par):
            new = _fresh(var, tag, used)
            return For(
                new,
                subst_ctrl(lo, m),
                subst_ctrl(hi, m),
                body(ts, {**m, var: Var(new)}, ws),
                par,
            )
        case If(cond, then, orelse):
            return If(subst_cond(cond, m), body(then, m, ws), body(orelse, m, ws))
        case Alloc(buf, dims, dtype, mem, ts):
            new = _fresh(buf, tag, used)
            new_dims = tuple(subst_ctrl(d, m) for d in dims)
            whole = Window(new, tuple(Interval(Lit(0), d) for d in new_dims))
            return Alloc(new, new_dims, dtype, mem, body(ts, m, {**ws, buf: whole}))
        case Call(proc, args):
            return Call(
                proc,
                tuple(
                    _compose(a, m, ws) if isinstance(a, Window) else subst_ctrl(a, m)
                    for a in args
                ),
            )


@dataclass(frozen=True)
class FlatStmt:
    stmt: Assign
    loops: tuple[Loop, ...]
    guards: tuple[Guard, ...]
    schedule: tuple[int | str, ...]


@dataclass(frozen=True)
class FlatProc:
    proc: Proc
    stmts: tuple[FlatStmt, ...]
    scopes: Mapping[str, tuple[str, ...]]
    parallel: tuple[tuple[str, range], ...]


# Exo §3.3 Fig. 2 (inline, call_eqv); Feautrier §2.3: sequencing predicate ≺ (2d+1 schedule)
def flatten(p: Proc, replace: Mapping[Proc, Proc] | None = None) -> FlatProc:
    stmts: list[FlatStmt] = []
    parallel_regions: list[tuple[str, range]] = []
    scopes: dict[str, tuple[str, ...]] = {}
    used = {*p.sizes, *(b.name for b in p.bufs)}
    for s in walk_stmts(p.body):
        match s:
            case For(name) | Alloc(name):
                used.add(name)
    allocs, tags = count(), count()

    def go(
        body: tuple[Stmt, ...],
        names: dict[str, str],
        loops: tuple[Loop, ...],
        guards: tuple[Guard, ...],
        schedule: tuple[int | str, ...],
        sub: Mapping[Proc, Proc],
    ) -> None:
        def read(r: Read) -> Data:
            return Read(names.get(r.buf, r.buf), r.idxs)

        for k, s in enumerate(body):
            here = (*schedule, k)
            match s:
                case Assign(buf, idxs, rhs):
                    new = Assign(names.get(buf, buf), idxs, fold_data(rhs, read, App))
                    stmts.append(FlatStmt(new, loops, guards, here))
                case For(var, lo, hi, inner, par):
                    start = len(stmts)
                    go(inner, names, (*loops, (var, lo, hi)), guards, (*here, var), sub)
                    if par:
                        parallel_regions.append((var, range(start, len(stmts))))
                case If(cond, then, orelse):
                    for branch, inner in enumerate((then, orelse)):
                        go(
                            inner,
                            names,
                            loops,
                            (*guards, (cond, branch == 0)),
                            (*here, branch),
                            sub,
                        )
                case Alloc(buf, _, _, _, inner):
                    key = _fresh(buf, next(allocs), used)
                    scopes[key] = tuple(v for v, _, _ in loops)
                    go(inner, {**names, buf: key}, loops, guards, here, sub)
                case Call(callee, args):
                    next_sub: Mapping[Proc, Proc] = {} if callee in sub else sub
                    callee = sub.get(callee, callee)
                    size_map: dict[str, Ctrl] = {}
                    win_map: dict[str, Window] = {}
                    for param, a in zip(callee.params, args, strict=True):
                        if isinstance(param, str):
                            assert not isinstance(a, Window)
                            size_map[param] = a
                        else:
                            assert isinstance(a, Window)
                            win_map[param.name] = Window(
                                names.get(a.buf, a.buf), a.idxs
                            )
                    tag = next(tags)
                    inlined = tuple(
                        _subst_stmt(t, size_map, win_map, tag, used)
                        for t in callee.body
                    )
                    go(inlined, {}, loops, guards, here, next_sub)

    go(p.body, {}, (), (), (), replace or {})
    return FlatProc(p, tuple(stmts), scopes, tuple(parallel_regions))


# Feautrier §3.3.1: QUAST
type SourceFunction = Write | Input | Branch[SourceFunction]


@dataclass(frozen=True)
class SourceFunctions:
    flat: FlatProc
    sources: Mapping[tuple[int, int], SourceFunction | None]
    output_sources: Mapping[str, tuple[tuple[str, ...], SourceFunction | None]]


@dataclass(frozen=True)
class _AccessRelations:
    writes: isl.UnionMap
    reads: isl.UnionMap
    schedule: isl.UnionMap
    sinks: Mapping[str, tuple[isl.Set, Input]]
    output_vars: Mapping[str, tuple[str, ...]]


def build_access_relations(flat: FlatProc) -> _AccessRelations:
    proc = flat.proc
    used = set(proc.sizes)
    output_vars = {
        buf.name: tuple(_fresh(f"out_{j}", dim, used) for dim in range(len(buf.dims)))
        for j, buf in enumerate(proc.bufs)
    }

    def cell(buf: str, idxs: tuple[Ctrl, ...]) -> tuple[Ctrl, ...]:
        return (*map(Var, flat.scopes.get(buf, ())), *idxs)

    depth = max((len(stmt.schedule) for stmt in flat.stmts), default=1)
    writes = reads = schedule = isl.UnionMap("{ }")
    sinks: dict[str, tuple[isl.Set, Input]] = {}

    def add_read(
        name: str, domain: isl.Set, inp: Input, time: tuple[Ctrl, ...]
    ) -> None:
        nonlocal reads, schedule
        domain = domain.set_tuple_name(name)
        sinks[name] = (domain, inp)
        access = access_map(domain, cell(inp.buf, inp.idxs), f"A_{inp.buf}")
        reads = reads.union(isl.UnionMap.from_map(access))
        schedule = schedule.union(isl.UnionMap.from_map(access_map(domain, time, None)))

    for stmt_id, stmt in enumerate(flat.stmts):
        time = tuple(Var(x) if isinstance(x, str) else Lit(x) for x in stmt.schedule)
        time += (Lit(0),) * (depth - len(time))
        domain = domain_to_isl(proc, stmt.loops, stmt.guards)
        write_domain = domain.set_tuple_name(f"S{stmt_id}")
        assignment = stmt.stmt
        access = access_map(
            write_domain, cell(assignment.buf, assignment.idxs), f"A_{assignment.buf}"
        )
        writes = writes.union(isl.UnionMap.from_map(access))
        write_time = access_map(write_domain, (*time, Lit(1)), None)
        schedule = schedule.union(isl.UnionMap.from_map(write_time))
        for read_id, read in enumerate(data_reads(assignment.rhs)):
            add_read(
                f"R{stmt_id}_{read_id}",
                domain,
                Input(read.buf, read.idxs),
                (*time, Lit(0)),
            )

    # Feautrier §4.3: output statements (∀ (s, a). (s, a) ≺ end)
    last = 1 + max((int(stmt.schedule[0]) for stmt in flat.stmts), default=0)
    exit_time = (Lit(last),) + (Lit(0),) * depth
    for j, buf in enumerate(proc.bufs):
        coords = output_vars[buf.name]
        whole = tuple((v, Lit(0), d) for v, d in zip(coords, buf.dims, strict=True))
        inp = Input(buf.name, tuple(map(Var, coords)))
        add_read(f"E{j}", domain_to_isl(proc, whole, ()), inp, exit_time)

    return _AccessRelations(writes, reads, schedule, sinks, output_vars)


def extract_source_functions(
    flat: FlatProc, accesses: _AccessRelations, flow: isl.UnionFlow
) -> SourceFunctions:
    sourced: list[isl.Map] = []
    flow.get_must_dependence().reverse().foreach_map(sourced.append)
    unsourced: list[isl.Map] = []
    flow.get_must_no_source().foreach_map(unsourced.append)

    found: dict[str, list[tuple[isl.Set, Write | Input]]] = {
        name: [] for name in accesses.sinks
    }
    for relation in sourced:
        sink = relation.get_tuple_name(isl.dim_type.in_)
        writer = int(relation.get_tuple_name(isl.dim_type.out)[1:])
        pieces: list[tuple[isl.Set, isl.MultiAff]] = []
        relation.as_pw_multi_aff().foreach_piece(
            lambda w, a, ps=pieces: ps.append((w, a))
        )
        for where, at in pieces:
            point = tuple(
                aff_to_ctrl(at.get_aff(d)) for d in range(at.dim(isl.dim_type.out))
            )
            found[sink].append((where, Write(writer, point)))

    for relation in unsourced:
        sink = relation.get_tuple_name(isl.dim_type.in_)
        _, initial = accesses.sinks[sink]
        found[sink].append((relation.domain(), initial))

    def quast(sink: str) -> SourceFunction | None:
        domain, _ = accesses.sinks[sink]
        pieces = found[sink]
        if not pieces and domain.is_empty():
            return None
        tree: SourceFunction = pieces[-1][1]
        for where, leaf in reversed(pieces[:-1]):
            tree = Branch(set_to_cond(where.coalesce().gist(domain)), leaf, tree)
        return tree

    sources = {
        (stmt_id, read_id): quast(f"R{stmt_id}_{read_id}")
        for stmt_id, stmt in enumerate(flat.stmts)
        for read_id, _ in enumerate(data_reads(stmt.stmt.rhs))
    }
    output_sources = {
        buf.name: (accesses.output_vars[buf.name], quast(f"E{j}"))
        for j, buf in enumerate(flat.proc.bufs)
    }
    return SourceFunctions(flat, sources, output_sources)


# Feautrier §3.2 eq. (8)-(13), §4.3; Halide TV §4.5 (lexmax):
# S(t, b) = max_≺ ({ (s, a) | f_s(a) = g_t(b) ∧ (s, a) ≺ (t, b) ∧ a ∈ D(s) } ∪ { ⊥ })
def compute_source_functions(
    proc: Proc, replace: Mapping[Proc, Proc] | None = None
) -> SourceFunctions:
    flat = flatten(proc, replace)
    accesses = build_access_relations(flat)
    flow = (
        isl.UnionAccessInfo.from_sink(accesses.reads)
        .set_must_source(accesses.writes)
        .set_schedule_map(accesses.schedule)
        .compute_flow()
    )
    return extract_source_functions(flat, accesses, flow)
