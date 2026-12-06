"""
The compiled matrix routines return the very values the Python ones do.

``core/_native_matrix`` is a compiled copy of ``_lu_inverse``, ``_wide_pseudo_inverse``,
``_svd_pseudo_inverse`` and ``_eigen_decomposition`` of ``types/matrix.py`` and of the loops
of ``Matrix.mult``, ``kron``, ``det`` and ``rank``, and it only earns its place if it is
bit-identical to them on every matrix: the Python functions are what the TradingView
measurements pin, and they stay the implementation wherever the extension is not built. The
comparison runs both over square, wide and tall matrices, full-rank, rank-deficient, zero,
ill-scaled (a determinant that underflows or overflows), non-finite and overflowing ones,
small and past the 4096-cell switch of the blocked product, and compares every cell, or the
exception. The cell-typed methods are compared through the ``Matrix`` API with the float fast
paths on and off, over float matrices and over ones holding ints, bools and na, where the
fast path must step aside and the type of every result cell must stay what the Python loop
gives.

The wheel build runs this test on every platform it produces a wheel for, with
``PYNE_REQUIRE_NATIVE_MATRIX=1`` so that a wheel whose extension silently failed to build
fails instead of skipping.
"""
import importlib
import math
import os
import random
import struct
import subprocess
import sys

import pytest

from pynecore.lib import matrix
from pynecore.types import matrix as matrix_type
from pynecore.types.na import NA


def __test_helper_native():
    """Return the compiled module, or skip (fail under the wheel gate) when it is not built."""
    try:
        return importlib.import_module('pynecore.core._native_matrix')
    except ImportError:
        if os.environ.get('PYNE_REQUIRE_NATIVE_MATRIX'):
            pytest.fail("the native matrix extension is not installed")
        pytest.skip("native matrix extension not built")


def __test_helper_double(value: float) -> bytes:
    """
    A double as its IEEE-754 bytes, so that the sign of zero compares too. Every NaN is one
    value: its sign bit depends on the operand order the compiler picks and nothing can read it.
    """
    return struct.pack('<d', value) if value == value else b'nan'


def __test_helper_bits(rows: list[list[float]] | None) -> list[list[bytes]] | None:
    """The cells of a float matrix as comparable bytes."""
    if rows is None:
        return None
    return [[__test_helper_double(value) for value in row] for row in rows]


def __test_helper_outcome(function, rows: list[list[float]]):
    """The bits a routine returns, or the type of the exception it raises."""
    before = [row[:] for row in rows]
    try:
        result = __test_helper_bits(function(rows))
    except (ZeroDivisionError, OverflowError) as exc:
        result = type(exc)
    assert __test_helper_bits(rows) == __test_helper_bits(before)
    return result


def __test_helper_eigen_outcome(function, rows: list[list[float]]):
    """The bits of an eigen decomposition, or the type of the exception it raises."""
    before = [row[:] for row in rows]
    # noinspection PyProtectedMember
    signals = (ZeroDivisionError, OverflowError, matrix_type._NotConverged, matrix_type._ZeroNorm)
    try:
        values, vectors = function(rows)
        result = (__test_helper_bits([values]), __test_helper_bits(vectors))
    except signals as exc:
        result = type(exc)
    assert __test_helper_bits(rows) == __test_helper_bits(before)
    return result


def __test_helper_cell(value):
    """A result cell as its type and exact value: the bytes of a float, the repr of the rest."""
    if type(value) is float:
        return 'float', __test_helper_double(value)
    return type(value).__name__, repr(value)


def __test_helper_cells(result):
    """A method result (a matrix, an array or a scalar), or the exception type, cell by cell."""
    if isinstance(result, matrix_type.Matrix):
        return [[__test_helper_cell(value) for value in row] for row in result.data]
    if isinstance(result, list):
        return [__test_helper_cell(value) for value in result]
    return __test_helper_cell(result)


def __test_helper_method_outcome(call: tuple):
    """
    The cells a Matrix method call returns, or the type of the exception it raises.

    :param call: The matrix, the name of its method and the arguments.
    """
    target, name, arguments = call
    try:
        return __test_helper_cells(getattr(target, name)(*arguments))
    except Exception as exc:  # noqa: BLE001 -- the two builds must fail alike, whatever it is
        return type(exc)


def __test_helper_typed(rnd: random.Random, n_rows: int, n_cols: int, kind: str):
    """Build a matrix through the API whose cells are floats, or ints, bools and na among them."""
    m = matrix.new(n_rows, n_cols, 0.0)
    for i in range(n_rows):
        for j in range(n_cols):
            if kind == 'float':
                value = rnd.choice((rnd.uniform(-5.0, 5.0), 0.0, -0.0, 1.0))
            elif kind == 'singular':
                value = float((i + 1) * (j + 1) % 3)
            elif kind == 'int':
                value = rnd.randint(-4, 4)
            elif kind == 'mixed':
                value = rnd.choice((rnd.uniform(-5.0, 5.0), rnd.randint(-4, 4), True, 0))
            elif kind == 'na':
                value = rnd.choice((rnd.uniform(-5.0, 5.0), NA(float), math.nan, math.inf))
            else:
                value = rnd.uniform(-1e200, 1e200)
            m.data[i][j] = value
    return m


def __test_helper_random(rnd: random.Random, n_rows: int, n_cols: int,
                         kind: str) -> list[list[float]]:
    """Build one matrix of the given shape and kind."""
    rows = [[rnd.uniform(-10.0, 10.0) for _ in range(n_cols)] for _ in range(n_rows)]
    if kind == 'dominant':
        for i in range(min(n_rows, n_cols)):
            rows[i][i] += 10.0 * max(n_rows, n_cols)
    elif kind == 'rank_deficient':
        rows[-1] = rows[0][:]
        if n_cols > 1:
            for row in rows:
                row[-1] = row[0] * 2.0
    elif kind == 'zero':
        rows = [[0.0] * n_cols for _ in range(n_rows)]
    elif kind == 'sparse':
        rows = [[value if rnd.random() < 0.3 else 0.0 for value in row] for row in rows]
    elif kind == 'near_singular':
        rows[-1] = [value * (1.0 + 1e-13) for value in rows[0]]
    elif kind in ('tiny', 'huge'):
        scale = 2.0 ** (-40 if kind == 'tiny' else 40)
        rows = [[value * scale for value in row] for row in rows]
        for i in range(min(n_rows, n_cols)):
            rows[i][i] += 50.0 * scale
    elif kind == 'non_finite':
        rows[rnd.randrange(n_rows)][rnd.randrange(n_cols)] = rnd.choice(
            (math.nan, math.inf, -math.inf))
    elif kind == 'extreme':
        rows = [[value * 1e300 for value in row] for row in rows]
    elif kind == 'overflow':
        # The column norm overflows: math.ldexp raises in the original, and so must the twin
        rows = [[rnd.choice((1.7e308, -1.7e308, 1.2e308, 1.0, 0.0)) for _ in range(n_cols)]
                for _ in range(n_rows)]
    elif kind == 'integers':
        rows = [[float(rnd.randint(-3, 3)) for _ in range(n_cols)] for _ in range(n_rows)]
    return rows


__test_helper_kinds = ('plain', 'dominant', 'rank_deficient', 'zero', 'sparse', 'near_singular',
                       'tiny', 'huge', 'non_finite', 'extreme', 'overflow', 'integers')


def __test_helper_matrices() -> list[list[list[float]]]:
    """Small matrices of every kind and shape, and a few past the blocked-product switch."""
    rnd = random.Random(20261204)
    out = []
    for kind in __test_helper_kinds:
        for _ in range(60):
            out.append(__test_helper_random(rnd, rnd.randint(1, 9), rnd.randint(1, 9), kind))
        for _ in range(30):
            size = rnd.randint(1, 9)
            out.append(__test_helper_random(rnd, size, size, kind))
    for n_rows, n_cols in ((64, 64), (65, 65), (70, 70), (100, 60), (60, 100), (40, 120)):
        for kind in ('dominant', 'rank_deficient', 'tiny', 'huge', 'integers'):
            out.append(__test_helper_random(rnd, n_rows, n_cols, kind))
    return out


def __test_native_matrix_constants_match_python__():
    """The compiled thresholds are the Python module's."""
    native = __test_helper_native()
    for name, value in native.CONSTANTS.items():
        assert value == getattr(matrix_type, name), name


def __test_native_matrix_routines_match_python__():
    """Every compiled routine agrees with its Python original bit for bit, exceptions included."""
    native = __test_helper_native()
    if os.environ.get('PYNE_REQUIRE_NATIVE_MATRIX'):
        # noinspection PyProtectedMember
        assert matrix_type._inverse is native.lu_inverse
    # noinspection PyProtectedMember
    pairs = {
        'lu': (native.lu_inverse, matrix_type._lu_inverse),
        'wide': (native.wide_pseudo_inverse, matrix_type._wide_pseudo_inverse),
        'svd': (native.svd_pseudo_inverse, matrix_type._svd_pseudo_inverse),
    }
    counts = {name: 0 for name in pairs}
    for rows in __test_helper_matrices():
        names = ['svd']
        if len(rows) == len(rows[0]):
            names.append('lu')
        elif len(rows) < len(rows[0]):
            names.append('wide')
        for name in names:
            compiled, python = pairs[name]
            shape = (name, len(rows), len(rows[0]))
            assert (__test_helper_outcome(compiled, rows)
                    == __test_helper_outcome(python, rows)), shape
            counts[name] += 1
    assert min(counts.values()) > 100


def __test_native_eigen_decomposition_matches_python__():
    """The compiled eigen decomposition agrees with the Python one bit for bit."""
    native = __test_helper_native()
    if os.environ.get('PYNE_REQUIRE_NATIVE_MATRIX'):
        # noinspection PyProtectedMember
        assert matrix_type._decompose_eigen is native.eigen_decomposition
    rnd = random.Random(20261205)
    count = 0
    for kind in __test_helper_kinds:
        if kind == 'non_finite':
            # Matrix.eigenvalues rejects na before the decomposition; an infinity is tried below
            continue
        for _ in range(80):
            size = rnd.randint(1, 10)
            rows = __test_helper_random(rnd, size, size, kind)
            # The symmetric branch, and a rotation-like matrix with complex eigenvalue pairs
            symmetric = [[rows[min(i, j)][max(i, j)] for j in range(size)] for i in range(size)]
            skewed = [[rows[i][j] if i <= j else -rows[j][i] for j in range(size)]
                      for i in range(size)]
            for variant in (rows, symmetric, skewed):
                # noinspection PyProtectedMember
                assert (__test_helper_eigen_outcome(native.eigen_decomposition, variant)
                        == __test_helper_eigen_outcome(matrix_type._eigen_decomposition,
                                                       variant)), (kind, size)
                count += 1
    for size in (30, 60):
        for kind in ('plain', 'dominant', 'integers'):
            rows = __test_helper_random(rnd, size, size, kind)
            symmetric = [[rows[min(i, j)][max(i, j)] for j in range(size)] for i in range(size)]
            for variant in (rows, symmetric):
                # noinspection PyProtectedMember
                assert (__test_helper_eigen_outcome(native.eigen_decomposition, variant)
                        == __test_helper_eigen_outcome(matrix_type._eigen_decomposition,
                                                       variant)), (kind, size)
                count += 1
    infinite = [[1.0, math.inf], [2.0, 3.0]]
    # noinspection PyProtectedMember
    assert (__test_helper_eigen_outcome(native.eigen_decomposition, infinite)
            == __test_helper_eigen_outcome(matrix_type._eigen_decomposition, infinite))
    assert count > 2000


def __test_float_fast_paths_match_the_python_loops__(monkeypatch):
    """
    The compiled float fast paths of matrix operations match the Python loops.

    mult(), kron(), det(), rank() and pow() return the same cells, of the same types, with the
    compiled float fast paths as with the Python loops alone.
    """
    native = __test_helper_native()
    if os.environ.get('PYNE_REQUIRE_NATIVE_MATRIX'):
        # noinspection PyProtectedMember
        assert matrix_type._float_product is native.float_product
    rnd = random.Random(20261206)
    calls = []
    for kind in ('float', 'singular', 'int', 'mixed', 'na', 'huge'):
        for _ in range(60):
            n_rows, n_sum, n_cols = rnd.randint(0, 7), rnd.randint(0, 7), rnd.randint(0, 7)
            left = __test_helper_typed(rnd, n_rows, n_sum, kind)
            right = __test_helper_typed(rnd, n_sum, n_cols, rnd.choice((kind, 'float')))
            square = __test_helper_typed(rnd, n_sum, n_sum, kind)
            vector = list(right.data[0]) if n_sum and n_cols == n_sum else [1.5] * n_sum
            calls += [
                (left, 'mult', (right,)),
                (left, 'mult', (vector,)),
                (left, 'mult', (2.5,)),
                (left, 'kron', (right,)),
                (left, 'rank', ()),
                (square, 'det', ()),
                (square, 'pow', (3,)),
                (square, 'pow', (0,)),
            ]
    for size in (40, 70):
        big = __test_helper_typed(rnd, size, size, 'float')
        calls += [(big, 'mult', (big,)), (big, 'det', ()), (big, 'rank', ())]
    compiled = [__test_helper_method_outcome(call) for call in calls]
    for name in ('_float_product', '_float_vector_product', '_float_kron',
                 '_float_determinant', '_float_rank'):
        # noinspection PyProtectedMember
        monkeypatch.setattr(matrix_type, name, matrix_type._no_float_path)
    python = [__test_helper_method_outcome(call) for call in calls]
    assert compiled == python
    assert sum(1 for outcome in python if isinstance(outcome, type)) < len(python) // 4


def __test_native_matrix_keeps_the_measured_laws__():
    """The zero-determinant rule and the blocked product hold in the compiled routines."""
    native = __test_helper_native()
    scale = 2.0 ** -20
    underflowing = [[4.0 * scale if i == j else scale if abs(i - j) == 1 else 0.0
                     for j in range(60)] for i in range(60)]
    assert native.lu_inverse(underflowing) is None
    blocked = [[((i * i * 3 + j * 7 + i * j) % 17) / 8.0 + (3.0 if i == j else 0.0)
                for j in range(65)] for i in range(64)] + [
        [(j * 7 % 17) / 8.0 + (3.0 if j == 0 else 0.0) for j in range(65)]]
    assert native.svd_pseudo_inverse(blocked)[0][4] == 0.0708066995788232


@pytest.mark.parametrize('mode', ('disabled', 'unavailable'))
def __test_matrix_falls_back_to_python__(mode):
    """A disabled or unavailable native extension keeps inv() and pinv() operational."""
    env = os.environ.copy()
    env.pop('PYNE_NO_NATIVE_MATRIX', None)
    if mode == 'disabled':
        env['PYNE_NO_NATIVE_MATRIX'] = '1'
    setup = "import sys; sys.modules['pynecore.core._native_matrix'] = None\n" \
        if mode == 'unavailable' else ''
    subprocess.run([sys.executable, '-B', '-c', setup + (
        "from pynecore.lib import matrix\n"
        "from pynecore.types import matrix as matrix_type\n"
        "assert matrix_type._inverse is matrix_type._lu_inverse\n"
        "assert matrix_type._pseudo_inverse_svd is matrix_type._svd_pseudo_inverse\n"
        "assert matrix_type._decompose_eigen is matrix_type._eigen_decomposition\n"
        "assert matrix_type._float_product is matrix_type._no_float_path\n"
        "m = matrix.new(2, 2, 0.0)\n"
        "for i, value in enumerate((1.0, 2.0, 2.0, 4.0)):\n"
        "    matrix.set(m, i // 2, i % 2, value)\n"
        "assert matrix.pinv(m).data == [[0.04, 0.08], [0.08, 0.16]]\n"
    )], env=env, check=True, capture_output=True, text=True)


def __test_matrix_api_runs_the_bound_routines__():
    """inv() and pinv() return what the bound routines compute, whichever build is active."""
    m = matrix.new(3, 3, 0.0)
    values = (2.5, -1.3, 0.7, 3.1, 4.2, -2.2, 0.6, 1.8, 5.4)
    for i, value in enumerate(values):
        matrix.set(m, i // 3, i % 3, value)
    # noinspection PyProtectedMember
    expected = matrix_type._lu_inverse([list(values[0:3]), list(values[3:6]), list(values[6:9])])
    assert matrix.inv(m).data == expected
    assert matrix.pinv(m).data == expected
