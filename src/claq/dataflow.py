from collections.abc import Mapping
from dataclasses import dataclass
from itertools import count

import islpy as isl

from claq.ir import (
    Add,
    Alloc,
    App,
    Assign,
    Call,
    Cond,
    Ctrl,
    Data,
    For,
    Guard,
    If,
    Interval,
    Lit,
    Loop,
    Proc,
    Read,
    Stmt,
    Var,
    Window,
    data_reads,
    fold_data,
    subst_cond,
    subst_ctrl,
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


def _collect_names(stmts: tuple[Stmt, ...]) -> set[str]:
    out: set[str] = set()
    for s in stmts:
        match s:
            case For(var, _, _, body):
                out.add(var)
                out |= _collect_names(body)
            case If(_, then, orelse):
                out |= _collect_names(then) | _collect_names(orelse)
            case Alloc(buf, _, _, _, body):
                out.add(buf)
                out |= _collect_names(body)
    return out


# Exo §3.3 Fig. 2 (inline, call_eqv); Feautrier §2.3: sequencing predicate ≺ (2d+1 schedule)
def flatten(p: Proc, replace: Mapping[Proc, Proc] | None = None) -> FlatProc:
    stmts: list[FlatStmt] = []
    parallel_regions: list[tuple[str, range]] = []
    scopes: dict[str, tuple[str, ...]] = {}
    used = {*p.sizes, *(b.name for b in p.bufs), *_collect_names(p.body)}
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


# Feautrier §2.3, §3.2: operation coordinate (s, a)
@dataclass(frozen=True)
class Write:
    stmt: int
    at: tuple[Ctrl, ...]


# Feautrier §3.2, §4.1: void source ⊥ (initial cell value)
@dataclass(frozen=True)
class Input:
    buf: str
    idxs: tuple[Ctrl, ...]


# Feautrier §3.3.1: quast
type Case = tuple[Cond | None, Write | Input]


@dataclass(frozen=True)
class Dataflow:
    flat: FlatProc
    reads: Mapping[tuple[int, int], tuple[Case, ...]]
    outputs: Mapping[str, tuple[tuple[str, ...], tuple[Case, ...]]]


# Feautrier §3.2 eq. (8)-(13), §4.3; Halide TV §4.5 (lexmax):
# S(t, b) = max_≺ { (s, a) | f_s(a) = g_t(b) ∧ (s, a) ≺ (t, b) ∧ a ∈ D(s) } ∪ { ⊥ }
def analyze(p: Proc, replace: Mapping[Proc, Proc] | None = None) -> Dataflow:
    flat = flatten(p, replace)
    used = set(p.sizes)
    out_vars = {
        b.name: tuple(_fresh(f"out_{j}", d, used) for d in range(len(b.dims)))
        for j, b in enumerate(p.bufs)
    }

    def cell(buf: str, idxs: tuple[Ctrl, ...]) -> tuple[Ctrl, ...]:
        return (*map(Var, flat.scopes.get(buf, ())), *idxs)

    def umap(m: isl.Map) -> isl.UnionMap:
        return isl.UnionMap.from_map(m)

    depth = max((len(s.schedule) for s in flat.stmts), default=1)
    writes = sinks = sched = isl.UnionMap("{ }")
    sink_domain: dict[str, isl.Set] = {}

    for n, s in enumerate(flat.stmts):
        times: list[Ctrl] = [
            Var(x) if isinstance(x, str) else Lit(x) for x in s.schedule
        ]
        times += [Lit(0)] * (depth - len(times))
        dom = domain_to_isl(p, s.loops, s.guards)
        here = dom.set_tuple_name(f"S{n}")
        writes = writes.union(
            umap(access_map(here, cell(s.stmt.buf, s.stmt.idxs), f"A_{s.stmt.buf}"))
        )
        # (t, b, read) ≺ (t, b, write)
        sched = sched.union(umap(access_map(here, (*times, Lit(1)), None)))
        for k, r in enumerate(data_reads(s.stmt.rhs)):
            name = f"R{n}_{k}"
            sink_domain[name] = dom.set_tuple_name(name)
            sinks = sinks.union(
                umap(access_map(sink_domain[name], cell(r.buf, r.idxs), f"A_{r.buf}"))
            )
            sched = sched.union(
                umap(access_map(sink_domain[name], (*times, Lit(0)), None))
            )

    # Feautrier §4.3: output statements (∀ (s, a). (s, a) ≺ end)
    last = 1 + max((int(s.schedule[0]) for s in flat.stmts), default=0)
    end_time = (Lit(last), *([Lit(0)] * depth))
    for j, b in enumerate(p.bufs):
        name = f"E{j}"
        vs = out_vars[b.name]
        whole = tuple((v, Lit(0), d) for v, d in zip(vs, b.dims, strict=True))
        sink_domain[name] = domain_to_isl(p, whole, ()).set_tuple_name(name)
        sinks = sinks.union(
            umap(access_map(sink_domain[name], tuple(map(Var, vs)), f"A_{b.name}"))
        )
        sched = sched.union(umap(access_map(sink_domain[name], end_time, None)))

    flow = (
        isl.UnionAccessInfo.from_sink(sinks)
        .set_must_source(writes)
        .set_schedule_map(sched)
        .compute_flow()
    )
    sourced: list[isl.Map] = []
    flow.get_must_dependence().reverse().foreach_map(sourced.append)
    unsourced: list[isl.Map] = []
    flow.get_must_no_source().foreach_map(unsourced.append)

    found: dict[str, list[Case]] = {name: [] for name in sink_domain}
    for m in sourced:
        sink = m.get_tuple_name(isl.dim_type.in_)
        writer = int(m.get_tuple_name(isl.dim_type.out)[1:])
        pieces: list[tuple[isl.Set, isl.MultiAff]] = []
        m.as_pw_multi_aff().foreach_piece(lambda w, a, ps=pieces: ps.append((w, a)))
        for where, at in pieces:
            point = tuple(
                aff_to_ctrl(at.get_aff(d)) for d in range(at.dim(isl.dim_type.out))
            )
            cond = set_to_cond(where.coalesce().gist(sink_domain[sink]))
            found[sink].append((cond, Write(writer, point)))

    for m in unsourced:
        sink = m.get_tuple_name(isl.dim_type.in_)
        cond = set_to_cond(m.domain().coalesce().gist(sink_domain[sink]))
        if sink.startswith("E"):
            b_name = p.bufs[int(sink[1:])].name
            found[sink].append((cond, Input(b_name, tuple(map(Var, out_vars[b_name])))))
        else:
            n, k = map(int, sink[1:].split("_"))
            r = data_reads(flat.stmts[n].stmt.rhs)[k]
            found[sink].append((cond, Input(r.buf, r.idxs)))

    def make_cases(sink: str) -> tuple[Case, ...]:
        out = sorted(found[sink], key=lambda c: isinstance(c[1], Input))
        if out:
            out[-1] = (None, out[-1][1])
        return tuple(out)

    reads = {
        (n, k): make_cases(f"R{n}_{k}")
        for n, s in enumerate(flat.stmts)
        for k in range(len(data_reads(s.stmt.rhs)))
    }
    outputs = {
        b.name: (out_vars[b.name], make_cases(f"E{j}")) for j, b in enumerate(p.bufs)
    }
    return Dataflow(flat, reads, outputs)
