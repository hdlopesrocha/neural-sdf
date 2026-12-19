"""Reverse-mode automatic differentiation on NumPy arrays.

A compact tensor engine covering exactly the operations needed by the
project's neural fields and symbolic SDF primitives: arithmetic, matmul,
elementwise activations/trigonometry, reductions, shape operations,
concatenation, indexing, ``where`` and embedding-table lookups.  Spatial
gradients for Eikonal / normal losses are computed with forward-mode dual
numbers built from these same differentiable operations (see ``nn.py``), so a
single reverse pass yields exact gradients of the Eikonal loss.

All computation is float64 internally; exported weights are cast to float32.
"""

from .tensor import (  # noqa: F401
    Tensor,
    as_tensor,
    zeros,
    ones,
    full,
    arange,
    randn,
    rand,
    seed_rng,
    rng,
    exp,
    log,
    sqrt,
    sin,
    cos,
    tanh,
    sigmoid,
    relu,
    silu,
    abs_,
    square,
    maximum,
    minimum,
    concat,
    stack,
    embedding,
    where,
    clip,
    matmul,
    sum,
    mean,
    softplus,
)
