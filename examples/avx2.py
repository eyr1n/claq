from claq.frontend import buf, f32, instr, view
from claq.memory import Memory


class AVX2(Memory):
    global_ = "#include <immintrin.h>"

    def alloc(self, name: str, ctype: str, shape: list[str]) -> str:
        if (
            ctype != "float"
            or shape[-1] != "8"
            or any(not n.isdecimal() or int(n) == 0 for n in shape[:-1])
        ):
            raise ValueError(f"invalid AVX2 shape for {name!r}")
        dims = "".join(f"[{n}]" for n in shape[:-1])
        return f"__m256 {name}{dims};"

    def window(self, name: str, indices: list[str], strides: list[str]) -> str:
        if indices[-1] != "0":
            raise ValueError(f"unaligned AVX2 window for {name!r}")
        return name + "".join(f"[{i}]" for i in indices[:-1])


@instr("{dst_data} = _mm256_loadu_ps(&{src_data});")
def mm256_loadu_ps(dst: buf, src: buf):
    dst = view(dst, (8,), f32, AVX2)
    src = view(src, (8,), f32)
    for i in range(8):
        dst[i] = src[i]


@instr("_mm256_storeu_ps(&{dst_data}, {src_data});")
def mm256_storeu_ps(dst: buf, src: buf):
    dst = view(dst, (8,), f32)
    src = view(src, (8,), f32, AVX2)
    for i in range(8):
        dst[i] = src[i]


@instr("{dst_data} = _mm256_broadcast_ss(&{src_data});")
def mm256_broadcast_ss(dst: buf, src: buf):
    dst = view(dst, (8,), f32, AVX2)
    src = view(src, (1,), f32)
    for i in range(8):
        dst[i] = src[0]


@instr("{dst_data} = _mm256_fmadd_ps({a_data}, {b_data}, {dst_data});")
def mm256_fmadd_ps(dst: buf, a: buf, b: buf):
    dst = view(dst, (8,), f32, AVX2)
    a = view(a, (8,), f32, AVX2)
    b = view(b, (8,), f32, AVX2)
    for i in range(8):
        dst[i] += a[i] * b[i]
