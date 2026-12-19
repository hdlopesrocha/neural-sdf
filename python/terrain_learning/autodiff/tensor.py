"""NumPy-backed reverse-mode Tensor with broadcasting and exact gradients."""

from __future__ import annotations

import numpy as np

_RNG = np.random.default_rng(0)


def seed_rng(seed: int) -> None:
    global _RNG
    _RNG = np.random.default_rng(int(seed))


def rng() -> np.random.Generator:
    return _RNG


def _as_array(data, dtype=np.float64) -> np.ndarray:
    if isinstance(data, Tensor):
        return data.data
    return np.asarray(data, dtype=dtype)


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if grad.shape == shape:
        return grad
    g = grad
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g.reshape(shape)


def _acc_grad(t: "Tensor | None", g) -> None:
    if t is None or not t.requires_grad or g is None:
        return
    arr = np.asarray(g, dtype=np.float64)
    if arr.shape != t.data.shape:
        arr = _unbroadcast(arr, t.data.shape)
    if t.grad is None:
        t.grad = arr.copy()
    else:
        t.grad = t.grad + arr


class Tensor:
    __slots__ = ("data", "requires_grad", "_prev", "_backward", "grad", "_op")

    def __init__(self, data, requires_grad: bool = False, _prev=(), _backward=None, _op: str = ""):
        if isinstance(data, Tensor):
            data = data.data
        arr = np.asarray(data, dtype=np.float64)
        self.data: np.ndarray = arr
        self.requires_grad = bool(requires_grad)
        self._prev = _prev
        self._backward = _backward
        self.grad: np.ndarray | None = None
        self._op = _op

    # ---- graph -----------------------------------------------------------
    def backward(self, grad=None) -> None:
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if grad is None:
            g0 = np.ones_like(self.data)
        else:
            g0 = np.asarray(grad.data if isinstance(grad, Tensor) else grad, dtype=np.float64)
            g0 = np.broadcast_to(g0, self.data.shape).copy()
        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(v: Tensor) -> None:
            if id(v) in visited or not v.requires_grad:
                return
            visited.add(id(v))
            for c in v._prev:
                build(c)
            topo.append(v)

        build(self)
        self.grad = g0.copy() if self.grad is None else self.grad + g0
        for v in reversed(topo):
            if v.grad is None:
                continue
            g = v.grad
            if v._backward is not None:
                v._backward(g)
            if v is not self and v._backward is not None:
                # Free intermediate gradients to keep memory bounded; leaves
                # (parameters) keep theirs for the optimiser.
                v.grad = None

    def zero_grad(self) -> None:
        self.grad = None

    def detach(self) -> "Tensor":
        return Tensor(self.data.copy(), requires_grad=False)

    # ---- shape helpers ---------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def T(self) -> "Tensor":
        return transpose(self)

    def item(self) -> float:
        return float(self.data.reshape(-1)[0]) if self.data.size == 1 else float(self.data.item())

    def numpy(self) -> np.ndarray:
        return self.data.copy()

    def reshape(self, *shape) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return reshape(self, shape)

    def sum(self, axis=None, keepdims: bool = False) -> "Tensor":
        return sum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims: bool = False) -> "Tensor":
        return mean(self, axis=axis, keepdims=keepdims)

    def __getitem__(self, idx) -> "Tensor":
        out_data = self.data[idx]
        req = self.requires_grad
        out = Tensor(out_data, requires_grad=req, _prev=(self,) if req else (), _op="getitem")

        def _backward(g):
            full_g = np.zeros_like(self.data)
            full_g[idx] += g
            _acc_grad(self, full_g)

        if req:
            out._backward = _backward
        return out

    # ---- arithmetic dunder methods --------------------------------------
    def __add__(self, other):
        return add(self, other)

    def __radd__(self, other):
        return add(other, self)

    def __sub__(self, other):
        return sub(self, other)

    def __rsub__(self, other):
        return sub(other, self)

    def __mul__(self, other):
        return mul(self, other)

    def __rmul__(self, other):
        return mul(other, self)

    def __truediv__(self, other):
        return div(self, other)

    def __rtruediv__(self, other):
        return div(other, self)

    def __neg__(self):
        return neg(self)

    def __pow__(self, other):
        return power(self, other)

    def __matmul__(self, other):
        return matmul(self, other)

    def __rmatmul__(self, other):
        return matmul(other, self)

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad}, op={self._op!r})"


# ---------------------------------------------------------------------------
# Constructors
# ---------------------------------------------------------------------------

def as_tensor(x, requires_grad: bool = False) -> Tensor:
    if isinstance(x, Tensor):
        if requires_grad and not x.requires_grad:
            return Tensor(x.data, requires_grad=True, _op="leaf")
        return x
    return Tensor(x, requires_grad=requires_grad, _op="leaf")


def tensor(data, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad, _op="leaf")


def zeros(shape, requires_grad: bool = False) -> Tensor:
    return Tensor(np.zeros(shape, dtype=np.float64), requires_grad=requires_grad, _op="leaf")


def ones(shape, requires_grad: bool = False) -> Tensor:
    return Tensor(np.ones(shape, dtype=np.float64), requires_grad=requires_grad, _op="leaf")


def full(shape, value: float, requires_grad: bool = False) -> Tensor:
    return Tensor(np.full(shape, value, dtype=np.float64), requires_grad=requires_grad, _op="leaf")


def arange(n: int) -> Tensor:
    return Tensor(np.arange(n, dtype=np.float64), requires_grad=False)


def randn(*shape, requires_grad: bool = False, scale: float = 1.0) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(_RNG.standard_normal(shape) * scale, requires_grad=requires_grad, _op="leaf")


def rand(*shape, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(_RNG.random(shape), requires_grad=requires_grad, _op="leaf")


# ---------------------------------------------------------------------------
# Elementwise binary ops
# ---------------------------------------------------------------------------

def _binary(a, b, op: str):
    ta = as_tensor(a)
    tb = as_tensor(b)
    req = ta.requires_grad or tb.requires_grad
    if op == "add":
        data = ta.data + tb.data
    elif op == "sub":
        data = ta.data - tb.data
    elif op == "mul":
        data = ta.data * tb.data
    elif op == "div":
        data = ta.data / tb.data
    else:  # pragma: no cover
        raise ValueError(op)
    out = Tensor(data, requires_grad=req, _prev=(ta, tb) if req else (), _op=op)
    if req:
        if op == "add":
            def _backward(g):
                _acc_grad(ta, g)
                _acc_grad(tb, g)
        elif op == "sub":
            def _backward(g):
                _acc_grad(ta, g)
                _acc_grad(tb, -g)
        elif op == "mul":
            def _backward(g):
                _acc_grad(ta, g * tb.data)
                _acc_grad(tb, g * ta.data)
        else:
            def _backward(g):
                _acc_grad(ta, g / tb.data)
                _acc_grad(tb, -g * ta.data / (tb.data * tb.data))
        out._backward = _backward
    return out


def add(a, b) -> Tensor:
    return _binary(a, b, "add")


def sub(a, b) -> Tensor:
    return _binary(a, b, "sub")


def mul(a, b) -> Tensor:
    return _binary(a, b, "mul")


def div(a, b) -> Tensor:
    return _binary(a, b, "div")


def neg(a) -> Tensor:
    ta = as_tensor(a)
    out = Tensor(-ta.data, requires_grad=ta.requires_grad, _prev=(ta,) if ta.requires_grad else (), _op="neg")
    if ta.requires_grad:
        out._backward = lambda g: _acc_grad(ta, -g)
    return out


def power(a, p) -> Tensor:
    ta = as_tensor(a)
    if isinstance(p, Tensor):
        tp = p
        req = ta.requires_grad or tp.requires_grad
        base = ta.data
        data = np.power(base, tp.data)
        out = Tensor(data, requires_grad=req, _prev=(ta, tp) if req else (), _op="pow")

        def _backward(g):
            _acc_grad(ta, g * tp.data * np.power(base, tp.data - 1.0))
            _acc_grad(tp, g * data * np.log(np.maximum(base, 1e-300)))

        if req:
            out._backward = _backward
        return out
    p = float(p)
    data = np.power(ta.data, p)
    out = Tensor(data, requires_grad=ta.requires_grad, _prev=(ta,) if ta.requires_grad else (), _op="pow")
    if ta.requires_grad:
        out._backward = lambda g: _acc_grad(ta, g * p * np.power(ta.data, p - 1.0))
    return out


def maximum(a, b) -> Tensor:
    ta = as_tensor(a)
    tb = as_tensor(b)
    req = ta.requires_grad or tb.requires_grad
    data = np.maximum(ta.data, tb.data)
    out = Tensor(data, requires_grad=req, _prev=(ta, tb) if req else (), _op="maximum")
    if req:
        mask = (ta.data >= tb.data).astype(np.float64)

        def _backward(g):
            _acc_grad(ta, g * mask)
            _acc_grad(tb, g * (1.0 - mask))

        out._backward = _backward
    return out


def minimum(a, b) -> Tensor:
    ta = as_tensor(a)
    tb = as_tensor(b)
    req = ta.requires_grad or tb.requires_grad
    data = np.minimum(ta.data, tb.data)
    out = Tensor(data, requires_grad=req, _prev=(ta, tb) if req else (), _op="minimum")
    if req:
        mask = (ta.data <= tb.data).astype(np.float64)

        def _backward(g):
            _acc_grad(ta, g * mask)
            _acc_grad(tb, g * (1.0 - mask))

        out._backward = _backward
    return out


# ---------------------------------------------------------------------------
# Unary ops
# ---------------------------------------------------------------------------

def _unary(a, op: str, fn, dfn) -> Tensor:
    ta = as_tensor(a)
    data = fn(ta.data)
    out = Tensor(data, requires_grad=ta.requires_grad, _prev=(ta,) if ta.requires_grad else (), _op=op)
    if ta.requires_grad:
        out._backward = lambda g: _acc_grad(ta, g * dfn(ta.data, data))
    return out


def exp(a) -> Tensor:
    return _unary(a, "exp", np.exp, lambda x, y: y)


def log(a) -> Tensor:
    return _unary(a, "log", np.log, lambda x, y: 1.0 / x)


def sqrt(a) -> Tensor:
    return _unary(a, "sqrt", np.sqrt, lambda x, y: 0.5 / np.maximum(y, 1e-300))


def sin(a) -> Tensor:
    return _unary(a, "sin", np.sin, lambda x, y: np.cos(x))


def cos(a) -> Tensor:
    return _unary(a, "cos", np.cos, lambda x, y: -np.sin(x))


def tanh(a) -> Tensor:
    return _unary(a, "tanh", np.tanh, lambda x, y: 1.0 - y * y)


def sigmoid(a) -> Tensor:
    def _sig(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

    return _unary(a, "sigmoid", _sig, lambda x, y: y * (1.0 - y))


def softplus(a) -> Tensor:
    def _sp(x):
        return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)

    return _unary(a, "softplus", _sp, lambda x, y: 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))))


def relu(a) -> Tensor:
    return _unary(a, "relu", lambda x: np.maximum(x, 0.0), lambda x, y: (x > 0.0).astype(np.float64))


def silu(a) -> Tensor:
    def _fn(x):
        return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

    def _df(x, y):
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
        return s * (1.0 + x * (1.0 - s))

    return _unary(a, "silu", _fn, _df)


def abs_(a) -> Tensor:
    return _unary(a, "abs", np.abs, lambda x, y: np.sign(x))


def square(a) -> Tensor:
    return power(a, 2.0)


def clip(a, lo: float, hi: float) -> Tensor:
    ta = as_tensor(a)
    data = np.clip(ta.data, lo, hi)
    out = Tensor(data, requires_grad=ta.requires_grad, _prev=(ta,) if ta.requires_grad else (), _op="clip")
    if ta.requires_grad:
        mask = ((ta.data >= lo) & (ta.data <= hi)).astype(np.float64)
        out._backward = lambda g: _acc_grad(ta, g * mask)
    return out


def where(cond, a, b) -> Tensor:
    ta = as_tensor(a)
    tb = as_tensor(b)
    c = np.asarray(cond.data if isinstance(cond, Tensor) else cond, dtype=bool)
    req = ta.requires_grad or tb.requires_grad
    data = np.where(c, ta.data, tb.data)
    out = Tensor(data, requires_grad=req, _prev=(ta, tb) if req else (), _op="where")
    if req:
        cm = c.astype(np.float64)

        def _backward(g):
            _acc_grad(ta, g * cm)
            _acc_grad(tb, g * (1.0 - cm))

        out._backward = _backward
    return out


# ---------------------------------------------------------------------------
# Matmul and reductions
# ---------------------------------------------------------------------------

def matmul(a, b) -> Tensor:
    ta = as_tensor(a)
    tb = as_tensor(b)
    req = ta.requires_grad or tb.requires_grad
    data = ta.data @ tb.data
    out = Tensor(data, requires_grad=req, _prev=(ta, tb) if req else (), _op="matmul")
    if req:
        def _backward(g):
            _acc_grad(ta, np.matmul(g, np.swapaxes(tb.data, -1, -2)))
            if ta.data.ndim == 2 and tb.data.ndim == 2:
                _acc_grad(tb, ta.data.T @ g)
            else:
                a2 = ta.data.reshape(-1, ta.data.shape[-1])
                g2 = g.reshape(-1, g.shape[-1])
                _acc_grad(tb, a2.T @ g2)

        out._backward = _backward
    return out


def sum(a, axis=None, keepdims: bool = False) -> Tensor:
    ta = as_tensor(a)
    data = np.sum(ta.data, axis=axis, keepdims=keepdims)
    out = Tensor(data, requires_grad=ta.requires_grad, _prev=(ta,) if ta.requires_grad else (), _op="sum")
    if ta.requires_grad:
        shape = ta.data.shape

        def _backward(g):
            if axis is None:
                _acc_grad(ta, np.broadcast_to(g, shape))
                return
            gg = g
            if not keepdims:
                axes = axis if isinstance(axis, tuple) else (axis,)
                for ax in sorted(a % len(shape) for a in axes):
                    gg = np.expand_dims(gg, ax)
            _acc_grad(ta, np.broadcast_to(gg, shape))

        out._backward = _backward
    return out


def mean(a, axis=None, keepdims: bool = False) -> Tensor:
    ta = as_tensor(a)
    if axis is None:
        n = ta.data.size
    else:
        axes = axis if isinstance(axis, tuple) else (axis,)
        n = 1
        for ax in axes:
            n *= ta.data.shape[ax % ta.data.ndim]
    return sum(ta, axis=axis, keepdims=keepdims) / float(max(n, 1))


# ---------------------------------------------------------------------------
# Shape / indexing ops
# ---------------------------------------------------------------------------

def reshape(a, shape) -> Tensor:
    ta = as_tensor(a)
    shape = tuple(int(s) for s in shape)
    data = ta.data.reshape(shape)
    out = Tensor(data, requires_grad=ta.requires_grad, _prev=(ta,) if ta.requires_grad else (), _op="reshape")
    if ta.requires_grad:
        orig = ta.data.shape
        out._backward = lambda g: _acc_grad(ta, g.reshape(orig))
    return out


def transpose(a, *axes) -> Tensor:
    ta = as_tensor(a)
    if not axes:
        axes = tuple(reversed(range(ta.data.ndim)))
    elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
        axes = tuple(axes[0])
    data = np.transpose(ta.data, axes)
    out = Tensor(data, requires_grad=ta.requires_grad, _prev=(ta,) if ta.requires_grad else (), _op="transpose")
    if ta.requires_grad:
        inv = np.argsort(axes)
        out._backward = lambda g: _acc_grad(ta, np.transpose(g, inv))
    return out


def concat(tensors, axis: int = -1) -> Tensor:
    ts = [as_tensor(t) for t in tensors]
    req = any(t.requires_grad for t in ts)
    data = np.concatenate([t.data for t in ts], axis=axis)
    out = Tensor(data, requires_grad=req, _prev=tuple(ts) if req else (), _op="concat")
    if req:
        sizes = [t.data.shape[axis] for t in ts]
        splits = np.cumsum(sizes)[:-1]

        def _backward(g):
            parts = np.split(g, splits, axis=axis)
            for t, part in zip(ts, parts):
                _acc_grad(t, part)

        out._backward = _backward
    return out


def stack(tensors, axis: int = 0) -> Tensor:
    ts = [as_tensor(t) for t in tensors]
    req = any(t.requires_grad for t in ts)
    data = np.stack([t.data for t in ts], axis=axis)
    out = Tensor(data, requires_grad=req, _prev=tuple(ts) if req else (), _op="stack")
    if req:
        def _backward(g):
            parts = np.moveaxis(g, axis, 0)
            for i, t in enumerate(ts):
                _acc_grad(t, parts[i])

        out._backward = _backward
    return out


def embedding(table: Tensor, indices) -> Tensor:
    """Gather rows of ``table`` (T, F) at integer ``indices`` (any shape).

    Output shape is ``indices.shape + (F,)``.  Gradients scatter-add into the
    table, supporting repeated indices.
    """
    idx = np.asarray(indices.data if isinstance(indices, Tensor) else indices, dtype=np.int64)
    out_data = table.data[idx]
    req = table.requires_grad
    out = Tensor(out_data, requires_grad=req, _prev=(table,) if req else (), _op="embedding")
    if req:
        def _backward(g):
            gt = np.zeros_like(table.data)
            np.add.at(gt, idx.reshape(-1), g.reshape(-1, table.data.shape[-1]))
            _acc_grad(table, gt)

        out._backward = _backward
    return out


def solve_upper_triangular(a: np.ndarray, b: np.ndarray) -> np.ndarray:  # pragma: no cover - utility
    return np.linalg.solve(a, b)
