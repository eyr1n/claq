from abc import ABC, abstractmethod


class Memory(ABC):
    global_: str = ""

    def alloc(self, name: str, ctype: str, shape: list[str]) -> str:
        raise NotImplementedError

    def free(self, name: str) -> str:
        return ""

    @abstractmethod
    def window(self, name: str, indices: list[str], strides: list[str]) -> str:
        raise NotImplementedError


class CMemory(Memory):
    def window(self, name: str, indices: list[str], strides: list[str]) -> str:
        terms = [
            i if s == "1" else f"({i}) * ({s})"
            for i, s in zip(indices, strides, strict=True)
        ]
        return f"{name}[{' + '.join(terms)}]"


class CMemoryStack(CMemory):
    def alloc(self, name: str, ctype: str, shape: list[str]) -> str:
        for n in shape:
            if not n.isdecimal() or int(n) == 0:
                raise ValueError(f"invalid stack shape for {name!r}")
        return f"{ctype} {name}[{' * '.join(shape)}];"


class CMemoryHeap(CMemory):
    global_ = "#include <stdlib.h>"

    def alloc(self, name: str, ctype: str, shape: list[str]) -> str:
        count = " * ".join(f"(size_t)({n})" for n in shape)
        return f"{ctype} *{name} = ({ctype} *)malloc({count} * sizeof({ctype}));"

    def free(self, name: str) -> str:
        return f"free({name});"
