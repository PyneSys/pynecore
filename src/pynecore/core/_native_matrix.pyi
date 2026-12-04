"""Type stub of the compiled twins of the numerical routines of ``pynecore.types.matrix``."""
from typing import Any

__all__ = ['lu_inverse', 'wide_pseudo_inverse', 'svd_pseudo_inverse', 'eigen_decomposition',
           'float_product', 'float_vector_product', 'float_kron', 'float_determinant',
           'float_rank']

CONSTANTS: dict[str, float | int]


def lu_inverse(a: list[list[float]]) -> list[list[float]] | None: ...


def wide_pseudo_inverse(a: list[list[float]]) -> list[list[float]] | None: ...


def svd_pseudo_inverse(a: list[list[float]]) -> list[list[float]]: ...


def eigen_decomposition(a: list[list[float]]) -> tuple[list[float], list[list[float]]]: ...


def float_product(a: list[list[Any]], b: list[list[Any]]) -> Any: ...


def float_vector_product(a: list[list[Any]], vector: list[Any]) -> Any: ...


def float_kron(a: list[list[Any]], b: list[list[Any]]) -> Any: ...


def float_determinant(a: list[list[Any]]) -> Any: ...


def float_rank(a: list[list[Any]], cols: int) -> Any: ...
