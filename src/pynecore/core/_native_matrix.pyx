# cython: language_level=3, boundscheck=False, wraparound=False
# cython: infer_types=False, initializedcheck=False
"""Compiled twins of the numerical routines of ``pynecore.types.matrix``.

The SAME routines as the pure-Python originals (``_lu_inverse``, ``_wide_pseudo_inverse``,
``_svd``, ``_svd_pseudo_inverse``, ``_eigen_decomposition`` and everything under it, and
the loops of ``Matrix.mult``, ``kron``, ``det`` and ``rank``), loop for loop and operation
for operation, only compiled: the Python functions stay the reference implementation and
the fallback wherever this extension is not built. The measured TradingView laws behind
every step are documented on the originals; the comments here only mark what the compiled
form does differently to keep the results identical.

Bit-identity rests on the C compiler evaluating every expression exactly as written: no
fused multiply-add contraction and no reassociation (the build passes
``-ffp-contract=off``, ``/fp:precise`` on MSVC, and never ``-ffast-math``). Every sum
below is accumulated in the order of the original's loop.

Division keeps Python's semantics (``cdivision`` stays off), so a zero divisor raises
``ZeroDivisionError`` here exactly where the original does, and an overflowing ``ldexp``
raises ``OverflowError`` as ``math.ldexp`` does. The one bit left free is the sign of a NaN,
which follows the operand order the C compiler picks and which nothing can read.

A matrix lives in one flat row-major buffer; the rows of the result are built as fresh
lists of floats.
"""
from cpython.float cimport PyFloat_FromDouble
from cpython.list cimport PyList_GET_ITEM, PyList_GET_SIZE, PyList_New, PyList_SET_ITEM
from cpython.mem cimport PyMem_Free, PyMem_Malloc
from cpython.ref cimport Py_INCREF
from libc.math cimport fabs, frexp, isinf, isnan, ldexp, sqrt, INFINITY, NAN

__all__ = ['lu_inverse', 'wide_pseudo_inverse', 'svd_pseudo_inverse', 'eigen_decomposition',
           'float_product', 'float_vector_product', 'float_kron', 'float_determinant',
           'float_rank']

# The thresholds of ``types/matrix.py``; ``test_008_native_matrix_matches_python`` holds
# the two sets against each other
cdef double _LU_SINGULARITY_THRESHOLD = 1e-11
cdef double _SVD_EPS = ldexp(1.0, -52)
cdef double _SVD_TINY = ldexp(1.0, -966)
cdef double _SVD_MIN_TOLERANCE = ldexp(1.0, -511)
cdef Py_ssize_t _SVD_BLOCK_MIN_CELLS = 4096
cdef Py_ssize_t _SVD_BLOCK_SIZE = 52
cdef double _EIGEN_EPS = ldexp(1.0, -53)
cdef double _EIGEN_SPLIT_TOLERANCE = 1e-12
cdef double _EIGEN_MIN_DOUBLE = 5e-324

#: The thresholds this build was compiled with, for the test that compares them
CONSTANTS = {
    '_LU_SINGULARITY_THRESHOLD': _LU_SINGULARITY_THRESHOLD,
    '_SVD_EPS': _SVD_EPS,
    '_SVD_TINY': _SVD_TINY,
    '_SVD_MIN_TOLERANCE': _SVD_MIN_TOLERANCE,
    '_SVD_BLOCK_MIN_CELLS': _SVD_BLOCK_MIN_CELLS,
    '_SVD_BLOCK_SIZE': _SVD_BLOCK_SIZE,
    '_EIGEN_EPS': _EIGEN_EPS,
    '_EIGEN_SPLIT_TOLERANCE': _EIGEN_SPLIT_TOLERANCE,
    '_EIGEN_MIN_DOUBLE': _EIGEN_MIN_DOUBLE,
}


cdef double * _alloc(Py_ssize_t cells) except NULL:
    """Allocate a zero-filled buffer of at least one cell."""
    cdef double * data = <double *> PyMem_Malloc((cells if cells > 0 else 1) * sizeof(double))
    cdef Py_ssize_t i
    if data == NULL:
        raise MemoryError()
    for i in range(cells):
        data[i] = 0.0
    return data


cdef double * _load(list a, Py_ssize_t rows, Py_ssize_t cols) except NULL:
    """Copy rows of Python floats into a fresh row-major buffer."""
    cdef double * data = _alloc(rows * cols)
    cdef Py_ssize_t i, j
    cdef list row
    try:
        for i in range(rows):
            row = <list> a[i]
            if PyList_GET_SIZE(row) != cols:
                raise ValueError('matrix rows of unequal length')
            for j in range(cols):
                data[i * cols + j] = <double> (<object> PyList_GET_ITEM(row, j))
    except:
        PyMem_Free(data)
        raise
    return data


cdef list _store(const double * data, Py_ssize_t rows, Py_ssize_t cols):
    """Build fresh rows of Python floats from a row-major buffer."""
    cdef list out = PyList_New(rows)
    cdef list row
    cdef object value
    cdef Py_ssize_t i, j
    for i in range(rows):
        row = PyList_New(cols)
        for j in range(cols):
            value = PyFloat_FromDouble(data[i * cols + j])
            Py_INCREF(value)
            PyList_SET_ITEM(row, j, value)
        Py_INCREF(row)
        PyList_SET_ITEM(out, i, row)
    return out


cdef inline double _pymax(double x, double y) noexcept:
    """Python's ``max(x, y)``: the second argument only when it compares greater."""
    return y if y > x else x


cdef void _multiply(const double * a, const double * b, double * out,
                    Py_ssize_t n_rows, Py_ssize_t n_sum, Py_ssize_t n_cols) noexcept:
    """``_multiply``: each cell a sum from ``0.0`` in column order."""
    cdef Py_ssize_t row, col, i
    cdef double total
    for col in range(n_cols):
        for row in range(n_rows):
            total = 0.0
            for i in range(n_sum):
                total += a[row * n_sum + i] * b[i * n_cols + col]
            out[row * n_cols + col] = total


cdef void _multiply_blocked(const double * a, const double * b, double * out,
                            Py_ssize_t n_rows, Py_ssize_t n_sum,
                            Py_ssize_t n_cols) noexcept:
    """``_multiply_blocked``: block sums of 52 terms, added up in order."""
    cdef Py_ssize_t row, col, i, start, end
    cdef double total, block
    for col in range(n_cols):
        for row in range(n_rows):
            total = 0.0
            start = 0
            while start < n_sum:
                end = start + _SVD_BLOCK_SIZE
                if end > n_sum:
                    end = n_sum
                block = 0.0
                for i in range(start, end):
                    block += a[row * n_sum + i] * b[i * n_cols + col]
                total += block
                start = end
            out[row * n_cols + col] = total


cdef int _lu_inverse(const double * a, Py_ssize_t m, double * bp) except -1:
    """
    ``_lu_inverse`` of an ``m x m`` buffer into ``bp``.

    :return: 1 when ``bp`` holds the inverse, 0 when the matrix is singular.
    """
    cdef double * lu = _alloc(m * m)
    cdef Py_ssize_t * pivot = <Py_ssize_t *> PyMem_Malloc((m if m > 0 else 1) * sizeof(Py_ssize_t))
    cdef Py_ssize_t col, row, i, j, max_row, swap_index
    cdef double total, largest, lu_diag, lu_i_col, swap_value
    cdef double determinant = 1.0
    if pivot == NULL:
        PyMem_Free(lu)
        raise MemoryError()
    try:
        for i in range(m * m):
            lu[i] = a[i]
        for i in range(m):
            pivot[i] = i
        for col in range(m):
            # Upper
            for row in range(col):
                total = lu[row * m + col]
                for i in range(row):
                    total -= lu[row * m + i] * lu[i * m + col]
                lu[row * m + col] = total
            # Lower, keeping the best pivot
            max_row = col
            largest = -INFINITY
            for row in range(col, m):
                total = lu[row * m + col]
                for i in range(col):
                    total -= lu[row * m + i] * lu[i * m + col]
                lu[row * m + col] = total
                if fabs(total) > largest:
                    largest = fabs(total)
                    max_row = row
            if fabs(lu[max_row * m + col]) < _LU_SINGULARITY_THRESHOLD:
                return 0
            if max_row != col:
                # The original swaps the row lists; the cells are swapped here
                for j in range(m):
                    swap_value = lu[max_row * m + j]
                    lu[max_row * m + j] = lu[col * m + j]
                    lu[col * m + j] = swap_value
                swap_index = pivot[max_row]
                pivot[max_row] = pivot[col]
                pivot[col] = swap_index
            lu_diag = lu[col * m + col]
            determinant *= lu_diag
            for row in range(col + 1, m):
                lu[row * m + col] /= lu_diag
        if determinant == 0.0:
            return 0

        # Solve L U X = P I: the identity with its rows permuted
        for row in range(m):
            for col in range(m):
                bp[row * m + col] = 1.0 if pivot[row] == col else 0.0
        for col in range(m):
            for i in range(col + 1, m):
                lu_i_col = lu[i * m + col]
                for j in range(m):
                    bp[i * m + j] -= bp[col * m + j] * lu_i_col
        for col in range(m - 1, -1, -1):
            lu_diag = lu[col * m + col]
            for j in range(m):
                bp[col * m + j] /= lu_diag
            for i in range(col):
                lu_i_col = lu[i * m + col]
                for j in range(m):
                    bp[i * m + j] -= bp[col * m + j] * lu_i_col
        return 1
    finally:
        PyMem_Free(lu)
        PyMem_Free(pivot)


cdef inline int _exponent(double x) noexcept:
    """``_exponent``: the unbiased binary exponent, -1023 for zero and subnormals."""
    cdef int exponent
    if x == 0.0:
        return -1023
    frexp(x, &exponent)
    exponent -= 1
    return exponent if exponent >= -1022 else -1023


cdef double _hypot(double x, double y) except? -1.0:
    """``_hypot``: ``sqrt(x^2 + y^2)`` scaled through an intermediate exponent."""
    cdef int exp_x, exp_y, middle_exp
    cdef double scaled_x, scaled_y, root, result
    if isinf(x) or isinf(y):
        return INFINITY
    if isnan(x) or isnan(y):
        return NAN
    exp_x = _exponent(x)
    exp_y = _exponent(y)
    if exp_x > exp_y + 27:
        return fabs(x)
    if exp_y > exp_x + 27:
        return fabs(y)
    # Truncated toward zero, as the original's int() of a true division
    middle_exp = <int> ((exp_x + exp_y) / 2.0)
    scaled_x = ldexp(x, -middle_exp)
    scaled_y = ldexp(y, -middle_exp)
    root = sqrt(scaled_x * scaled_x + scaled_y * scaled_y)
    result = ldexp(root, middle_exp)
    if isinf(result) and not isinf(root):
        # math.ldexp raises where the C function returns infinity
        raise OverflowError('math range error')
    return result


cdef int _svd(double * a, Py_ssize_t m, Py_ssize_t n,
              double * s, double * u, double * v) except -1:
    """
    ``_svd`` of an ``m x n`` buffer with ``m >= n``, which it overwrites.

    The caller transposes a matrix with fewer rows than columns first and swaps U and V
    afterwards. ``s`` has n cells, ``u`` is ``m x n`` and ``v`` is ``n x n``, all zeroed.
    """
    cdef double * e = _alloc(n)
    cdef double * work
    cdef Py_ssize_t nct, nrt, k, i, j, p, pp, ks, kase, row
    cdef double t, f, g, cs, sn, threshold, scale, sp, spm1, epm1, sk, ek, b, c, shift
    cdef double max_pm1_pm2, swap_value
    try:
        work = _alloc(m)
    except:
        PyMem_Free(e)
        raise
    try:
        # Reduce A to bidiagonal form, storing the diagonal elements in s and the
        # super-diagonal elements in e
        nct = m - 1 if m - 1 < n else n
        nrt = n - 2 if n - 2 > 0 else 0
        for k in range(nct if nct > nrt else nrt):
            if k < nct:
                s[k] = 0.0
                for i in range(k, m):
                    s[k] = _hypot(s[k], a[i * n + k])
                if s[k] != 0.0:
                    if a[k * n + k] < 0.0:
                        s[k] = -s[k]
                    for i in range(k, m):
                        a[i * n + k] /= s[k]
                    a[k * n + k] += 1.0
                s[k] = -s[k]
            for j in range(k + 1, n):
                if k < nct and s[k] != 0.0:
                    # Apply the transformation
                    t = 0.0
                    for i in range(k, m):
                        t += a[i * n + k] * a[i * n + j]
                    t = -t / a[k * n + k]
                    for i in range(k, m):
                        a[i * n + j] += t * a[i * n + k]
                # Place the k-th row of A into e for the row transformation
                e[j] = a[k * n + j]
            if k < nct:
                # Place the transformation in U for the back multiplication
                for i in range(k, m):
                    u[i * n + k] = a[i * n + k]
            if k < nrt:
                # Compute the k-th row transformation and place the k-th super-diagonal
                # in e[k]
                e[k] = 0.0
                for i in range(k + 1, n):
                    e[k] = _hypot(e[k], e[i])
                if e[k] != 0.0:
                    if e[k + 1] < 0.0:
                        e[k] = -e[k]
                    for i in range(k + 1, n):
                        e[i] /= e[k]
                    e[k + 1] += 1.0
                e[k] = -e[k]
                if k + 1 < m and e[k] != 0.0:
                    # Apply the transformation
                    for i in range(k + 1, m):
                        work[i] = 0.0
                    for j in range(k + 1, n):
                        for i in range(k + 1, m):
                            work[i] += e[j] * a[i * n + j]
                    for j in range(k + 1, n):
                        t = -e[j] / e[k + 1]
                        for i in range(k + 1, m):
                            a[i * n + j] += t * work[i]
                # Place the transformation in V for the back multiplication
                for i in range(k + 1, n):
                    v[i * n + k] = e[i]

        # Set up the final bidiagonal matrix of order p
        p = n
        if nct < n:
            s[nct] = a[nct * n + nct]
        if m < p:
            s[p - 1] = 0.0
        if nrt + 1 < p:
            e[nrt] = a[nrt * n + p - 1]
        e[p - 1] = 0.0

        # Generate U
        for j in range(nct, n):
            for i in range(m):
                u[i * n + j] = 0.0
            u[j * n + j] = 1.0
        for k in range(nct - 1, -1, -1):
            if s[k] != 0.0:
                for j in range(k + 1, n):
                    t = 0.0
                    for i in range(k, m):
                        t += u[i * n + k] * u[i * n + j]
                    t = -t / u[k * n + k]
                    for i in range(k, m):
                        u[i * n + j] += t * u[i * n + k]
                for i in range(k, m):
                    u[i * n + k] = -u[i * n + k]
                u[k * n + k] = 1.0 + u[k * n + k]
                # Clears the rows above k - 1 only, as the reference routine does
                for i in range(k - 1):
                    u[i * n + k] = 0.0
            else:
                for i in range(m):
                    u[i * n + k] = 0.0
                u[k * n + k] = 1.0

        # Generate V
        for k in range(n - 1, -1, -1):
            if k < nrt and e[k] != 0.0:
                for j in range(k + 1, n):
                    t = 0.0
                    for i in range(k + 1, n):
                        t += v[i * n + k] * v[i * n + j]
                    t = -t / v[(k + 1) * n + k]
                    for i in range(k + 1, n):
                        v[i * n + j] += t * v[i * n + k]
            for i in range(n):
                v[i * n + k] = 0.0
            v[k * n + k] = 1.0

        # Main iteration loop for the singular values
        pp = p - 1
        while p > 0:
            k = p - 2
            while k >= 0:
                threshold = _SVD_TINY + _SVD_EPS * (fabs(s[k]) + fabs(s[k + 1]))
                # Written as a negation so that a NaN breaks out of the loop too
                if not (fabs(e[k]) > threshold):
                    e[k] = 0.0
                    break
                k -= 1
            if k == p - 2:
                kase = 4
            else:
                ks = p - 1
                while ks >= k:
                    if ks == k:
                        break
                    t = ((fabs(e[ks]) if ks != p else 0.0)
                         + (fabs(e[ks - 1]) if ks != k + 1 else 0.0))
                    if fabs(s[ks]) <= _SVD_TINY + _SVD_EPS * t:
                        s[ks] = 0.0
                        break
                    ks -= 1
                if ks == k:
                    kase = 3
                elif ks == p - 1:
                    kase = 1
                else:
                    kase = 2
                    k = ks
            k += 1

            if kase == 1:
                # Deflate negligible s[p]
                f = e[p - 2]
                e[p - 2] = 0.0
                for j in range(p - 2, k - 1, -1):
                    t = _hypot(s[j], f)
                    cs = s[j] / t
                    sn = f / t
                    s[j] = t
                    if j != k:
                        f = -sn * e[j - 1]
                        e[j - 1] = cs * e[j - 1]
                    for row in range(n):
                        t = cs * v[row * n + j] + sn * v[row * n + p - 1]
                        v[row * n + p - 1] = -sn * v[row * n + j] + cs * v[row * n + p - 1]
                        v[row * n + j] = t
            elif kase == 2:
                # Split at negligible s[k]
                f = e[k - 1]
                e[k - 1] = 0.0
                for j in range(k, p):
                    t = _hypot(s[j], f)
                    cs = s[j] / t
                    sn = f / t
                    s[j] = t
                    f = -sn * e[j]
                    e[j] = cs * e[j]
                    for row in range(m):
                        t = cs * u[row * n + j] + sn * u[row * n + k - 1]
                        u[row * n + k - 1] = -sn * u[row * n + j] + cs * u[row * n + k - 1]
                        u[row * n + j] = t
            elif kase == 3:
                # Calculate the shift
                max_pm1_pm2 = _pymax(fabs(s[p - 1]), fabs(s[p - 2]))
                scale = _pymax(_pymax(_pymax(max_pm1_pm2, fabs(e[p - 2])), fabs(s[k])),
                               fabs(e[k]))
                sp = s[p - 1] / scale
                spm1 = s[p - 2] / scale
                epm1 = e[p - 2] / scale
                sk = s[k] / scale
                ek = e[k] / scale
                b = ((spm1 + sp) * (spm1 - sp) + epm1 * epm1) / 2.0
                c = (sp * epm1) * (sp * epm1)
                shift = 0.0
                if b != 0.0 or c != 0.0:
                    shift = sqrt(b * b + c)
                    if b < 0.0:
                        shift = -shift
                    shift = c / (b + shift)
                f = (sk + sp) * (sk - sp) + shift
                g = sk * ek
                # Chase zeros
                for j in range(k, p - 1):
                    t = _hypot(f, g)
                    cs = f / t
                    sn = g / t
                    if j != k:
                        e[j - 1] = t
                    f = cs * s[j] + sn * e[j]
                    e[j] = cs * e[j] - sn * s[j]
                    g = sn * s[j + 1]
                    s[j + 1] = cs * s[j + 1]
                    for row in range(n):
                        t = cs * v[row * n + j] + sn * v[row * n + j + 1]
                        v[row * n + j + 1] = -sn * v[row * n + j] + cs * v[row * n + j + 1]
                        v[row * n + j] = t
                    t = _hypot(f, g)
                    cs = f / t
                    sn = g / t
                    s[j] = t
                    f = cs * e[j] + sn * s[j + 1]
                    s[j + 1] = -sn * e[j] + cs * s[j + 1]
                    g = sn * e[j + 1]
                    e[j + 1] = cs * e[j + 1]
                    if j < m - 1:
                        for row in range(m):
                            t = cs * u[row * n + j] + sn * u[row * n + j + 1]
                            u[row * n + j + 1] = -sn * u[row * n + j] + cs * u[row * n + j + 1]
                            u[row * n + j] = t
                e[p - 2] = f
            else:
                # Convergence: make the singular value positive
                if s[k] <= 0.0:
                    s[k] = -s[k] if s[k] < 0.0 else 0.0
                    for i in range(pp + 1):
                        v[i * n + k] = -v[i * n + k]
                # Order the singular values
                while k < pp:
                    if s[k] >= s[k + 1]:
                        break
                    swap_value = s[k]
                    s[k] = s[k + 1]
                    s[k + 1] = swap_value
                    if k < n - 1:
                        for row in range(n):
                            swap_value = v[row * n + k]
                            v[row * n + k] = v[row * n + k + 1]
                            v[row * n + k + 1] = swap_value
                    if k < m - 1:
                        for row in range(m):
                            swap_value = u[row * n + k]
                            u[row * n + k] = u[row * n + k + 1]
                            u[row * n + k + 1] = swap_value
                    k += 1
                p -= 1
        return 0
    finally:
        PyMem_Free(e)
        PyMem_Free(work)


def lu_inverse(list a):
    """
    Invert a square matrix through its LU decomposition with partial pivoting.

    :param a: The rows of the matrix; they are not modified.
    :return: The rows of the inverse, or None if a pivot is under the singularity threshold
             or the determinant is zero.
    """
    cdef Py_ssize_t m = PyList_GET_SIZE(a)
    cdef double * data = _load(a, m, m)
    cdef double * bp = NULL
    try:
        bp = _alloc(m * m)
        if not _lu_inverse(data, m, bp):
            return None
        return _store(bp, m, m)
    finally:
        PyMem_Free(data)
        PyMem_Free(bp)


def wide_pseudo_inverse(list a):
    """
    Compute the pseudoinverse ``A^T (A A^T)^-1`` of a non-empty matrix with fewer rows than
    columns.

    :param a: The rows of the matrix; they are not modified.
    :return: The rows of the pseudoinverse, or None if ``A A^T`` cannot be inverted.
    """
    cdef Py_ssize_t rows = PyList_GET_SIZE(a)
    cdef Py_ssize_t cols = PyList_GET_SIZE(<list> a[0])
    cdef double * data = _load(a, rows, cols)
    cdef double * at = NULL
    cdef double * aat = NULL
    cdef double * inverse = NULL
    cdef double * out = NULL
    cdef Py_ssize_t i, j
    try:
        at = _alloc(cols * rows)
        aat = _alloc(rows * rows)
        inverse = _alloc(rows * rows)
        for i in range(rows):
            for j in range(cols):
                at[j * rows + i] = data[i * cols + j]
        _multiply(data, at, aat, rows, cols, rows)
        if not _lu_inverse(aat, rows, inverse):
            return None
        out = _alloc(cols * rows)
        _multiply(at, inverse, out, cols, rows, rows)
        return _store(out, cols, rows)
    finally:
        PyMem_Free(data)
        PyMem_Free(at)
        PyMem_Free(aat)
        PyMem_Free(inverse)
        PyMem_Free(out)


def svd_pseudo_inverse(list a):
    """
    Compute the pseudoinverse ``V S^+ U^T`` of a non-empty matrix from its singular value
    decomposition.

    :param a: The rows of the matrix; they are not modified.
    :return: The rows of the pseudoinverse.
    """
    cdef Py_ssize_t rows = PyList_GET_SIZE(a)
    cdef Py_ssize_t cols = PyList_GET_SIZE(<list> a[0])
    cdef bint transposed = rows < cols
    # m is always the larger dimension
    cdef Py_ssize_t m = cols if transposed else rows
    cdef Py_ssize_t n = rows if transposed else cols
    cdef double * data = _load(a, rows, cols)
    cdef double * work = NULL
    cdef double * s = NULL
    cdef double * u = NULL
    cdef double * v = NULL
    cdef double * s_ut = NULL
    cdef double * out = NULL
    cdef double * final_u
    cdef double * final_v
    cdef Py_ssize_t u_rows, v_rows, i, j
    cdef double tolerance, reciprocal
    try:
        work = _alloc(m * n)
        s = _alloc(n)
        u = _alloc(m * n)
        v = _alloc(n * n)
        if transposed:
            for i in range(rows):
                for j in range(cols):
                    work[j * n + i] = data[i * cols + j]
        else:
            for i in range(m * n):
                work[i] = data[i]
        _svd(work, m, n, s, u, v)
        # The decomposition of a transposed matrix hands its U and V back swapped; both
        # have n columns
        if transposed:
            final_u = v
            u_rows = n
            final_v = u
            v_rows = m
        else:
            final_u = u
            u_rows = m
            final_v = v
            v_rows = n
        # A singular value up to the tolerance counts as zero: its reciprocal is replaced
        # by 0
        tolerance = _pymax(m * s[0] * _SVD_EPS, _SVD_MIN_TOLERANCE)
        s_ut = _alloc(n * u_rows)
        for i in range(n):
            reciprocal = 1 / s[i] if s[i] > tolerance else 0.0
            for j in range(u_rows):
                s_ut[i * u_rows + j] = final_u[j * n + i] * reciprocal
        out = _alloc(v_rows * u_rows)
        if v_rows * n > _SVD_BLOCK_MIN_CELLS:
            _multiply_blocked(final_v, s_ut, out, v_rows, n, u_rows)
        else:
            _multiply(final_v, s_ut, out, v_rows, n, u_rows)
        return _store(out, v_rows, u_rows)
    finally:
        PyMem_Free(data)
        PyMem_Free(work)
        PyMem_Free(s)
        PyMem_Free(u)
        PyMem_Free(v)
        PyMem_Free(s_ut)
        PyMem_Free(out)


# Eigen decomposition: the twins of ``_eigen_decomposition`` and the routines under it

cdef int _raise_signal(str name) except -1:
    """
    Raise one of the private signal exceptions of ``types/matrix.py``.

    The module is imported here, not at the top: it imports this one at the end of its own
    import, and a signal is raised long after both are complete.
    """
    from ..types import matrix as _matrix
    raise getattr(_matrix, name)


cdef int _tridiagonalize(const double * a, Py_ssize_t m, double * main, double * secondary,
                         double * z_out) except -1:
    """``_tridiagonalize``: ``main`` has m cells, ``secondary`` m - 1, ``z_out`` is Q."""
    cdef double * hv = _alloc(m * m)
    cdef double * z = NULL
    cdef double * qt = NULL
    cdef Py_ssize_t k, i, j
    cdef double x_norm_sqr, c, alpha, beta, hki, zi, hij, gamma, inv
    try:
        z = _alloc(m)
        qt = _alloc(m * m)
        for i in range(m * m):
            hv[i] = a[i]
        for k in range(m - 1):
            # Zero out a row and a column simultaneously
            main[k] = hv[k * m + k]
            x_norm_sqr = 0.0
            for j in range(k + 1, m):
                c = hv[k * m + j]
                x_norm_sqr += c * c
            alpha = -sqrt(x_norm_sqr) if hv[k * m + k + 1] > 0 else sqrt(x_norm_sqr)
            secondary[k] = alpha
            if alpha != 0.0:
                hv[k * m + k + 1] -= alpha
                beta = -1 / (alpha * hv[k * m + k + 1])
                for i in range(k + 1, m):
                    z[i] = 0.0
                for i in range(k + 1, m):
                    hki = hv[k * m + i]
                    zi = hv[i * m + i] * hki
                    for j in range(i + 1, m):
                        hij = hv[i * m + j]
                        zi += hij * hv[k * m + j]
                        z[j] += hij * hki
                    z[i] = beta * (z[i] + zi)
                gamma = 0.0
                for i in range(k + 1, m):
                    gamma += z[i] * hv[k * m + i]
                gamma *= beta / 2
                for i in range(k + 1, m):
                    z[i] -= gamma * hv[k * m + i]
                for i in range(k + 1, m):
                    for j in range(i, m):
                        hv[i * m + j] -= hv[k * m + i] * z[j] + z[i] * hv[k * m + j]
        main[m - 1] = hv[(m - 1) * m + m - 1]

        # Build Q^T from the Householder vectors, then transpose it
        for k in range(m - 1, 0, -1):
            qt[k * m + k] = 1.0
            if hv[(k - 1) * m + k] != 0.0:
                inv = 1.0 / (secondary[k - 1] * hv[(k - 1) * m + k])
                beta = 1.0 / secondary[k - 1]
                qt[k * m + k] = 1 + beta * hv[(k - 1) * m + k]
                for i in range(k + 1, m):
                    qt[k * m + i] = beta * hv[(k - 1) * m + i]
                for j in range(k + 1, m):
                    beta = 0.0
                    for i in range(k + 1, m):
                        beta += qt[j * m + i] * hv[(k - 1) * m + i]
                    beta *= inv
                    qt[j * m + k] = beta * hv[(k - 1) * m + k]
                    for i in range(k + 1, m):
                        qt[j * m + i] += beta * hv[(k - 1) * m + i]
        qt[0] = 1.0
        for i in range(m):
            for j in range(m):
                z_out[i * m + j] = qt[j * m + i]
        return 0
    finally:
        PyMem_Free(hv)
        PyMem_Free(z)
        PyMem_Free(qt)


cdef int _eigen_symmetric(const double * a, Py_ssize_t n, double * d, double * z) except -1:
    """``_eigen_symmetric``: the eigenvalues into ``d``, the vector columns into ``z``."""
    cdef double * e = _alloc(n)
    cdef Py_ssize_t i, j, k, m, iterations, row
    cdef double max_abs, delta, q, t, u, s, c, p, h
    try:
        # The secondary diagonal fills the first n - 1 cells of e; the last stays 0.0
        _tridiagonalize(a, n, d, e, z)
        e[n - 1] = 0.0

        # Make null any main and secondary value too small to be significant
        max_abs = 0.0
        for i in range(n):
            if fabs(d[i]) > max_abs:
                max_abs = fabs(d[i])
            if fabs(e[i]) > max_abs:
                max_abs = fabs(e[i])
        if max_abs != 0:
            for i in range(n):
                if fabs(d[i]) <= _EIGEN_EPS * max_abs:
                    d[i] = 0.0
                if fabs(e[i]) <= _EIGEN_EPS * max_abs:
                    e[i] = 0.0

        for j in range(n):
            iterations = 0
            while True:
                m = j
                while m < n - 1:
                    delta = fabs(d[m]) + fabs(d[m + 1])
                    if fabs(e[m]) + delta == delta:
                        break
                    m += 1
                if m == j:
                    break
                if iterations == 30:
                    _raise_signal('_NotConverged')
                iterations += 1
                q = (d[j + 1] - d[j]) / (2 * e[j])
                t = sqrt(1 + q * q)
                if q < 0.0:
                    q = d[m] - d[j] + e[j] / (q - t)
                else:
                    q = d[m] - d[j] + e[j] / (q + t)
                u = 0.0
                s = 1.0
                c = 1.0
                i = m - 1
                while i >= j:
                    p = s * e[i]
                    h = c * e[i]
                    if fabs(p) >= fabs(q):
                        c = q / p
                        t = sqrt(c * c + 1.0)
                        e[i + 1] = p * t
                        s = 1.0 / t
                        c *= s
                    else:
                        s = p / q
                        t = sqrt(s * s + 1.0)
                        e[i + 1] = q * t
                        c = 1.0 / t
                        s *= c
                    if e[i + 1] == 0.0:
                        d[i + 1] -= u
                        e[m] = 0.0
                        break
                    q = d[i + 1] - u
                    t = (d[i] - q) * s + 2.0 * c * h
                    u = s * t
                    d[i + 1] = q + u
                    q = c * t - h
                    for row in range(n):
                        p = z[row * n + i + 1]
                        z[row * n + i + 1] = s * z[row * n + i] + c * p
                        z[row * n + i] = c * z[row * n + i] - s * p
                    i -= 1
                if t == 0.0 and i >= j:
                    continue
                d[j] -= u
                e[j] = q
                e[m] = 0.0

        # Sort the eigenvalues, with their vectors, in descending order
        for i in range(n):
            k = i
            p = d[i]
            for j in range(i + 1, n):
                if d[j] > p:
                    k = j
                    p = d[j]
            if k != i:
                d[k] = d[i]
                d[i] = p
                for row in range(n):
                    p = z[row * n + i]
                    z[row * n + i] = z[row * n + k]
                    z[row * n + k] = p

        # Make null any eigenvalue too small to be significant
        max_abs = 0.0
        for i in range(n):
            if fabs(d[i]) > max_abs:
                max_abs = fabs(d[i])
        if max_abs != 0.0:
            for i in range(n):
                if fabs(d[i]) < _EIGEN_EPS * max_abs:
                    d[i] = 0.0
        return 0
    finally:
        PyMem_Free(e)


cdef int _hessenberg(const double * a, Py_ssize_t n, double * h_out, double * p) except -1:
    """``_hessenberg``: H into ``h_out`` and P into ``p``, both zeroed ``n x n`` buffers."""
    cdef double * hv = _alloc(n * n)
    cdef double * ort = NULL
    cdef Py_ssize_t high = n - 1
    cdef Py_ssize_t m, i, j
    cdef double scale, h, g, f
    try:
        ort = _alloc(n)
        for i in range(n * n):
            hv[i] = a[i]
        for m in range(1, high):
            scale = 0.0
            for i in range(m, high + 1):
                scale += fabs(hv[i * n + m - 1])
            if scale > _EIGEN_MIN_DOUBLE:
                h = 0.0
                for i in range(high, m - 1, -1):
                    ort[i] = hv[i * n + m - 1] / scale
                    h += ort[i] * ort[i]
                g = -sqrt(h) if ort[m] > 0 else sqrt(h)
                h -= ort[m] * g
                ort[m] -= g
                # H = (I - u u^T / h) H (I - u u^T / h)
                for j in range(m, n):
                    f = 0.0
                    for i in range(high, m - 1, -1):
                        f += ort[i] * hv[i * n + j]
                    f /= h
                    for i in range(m, high + 1):
                        hv[i * n + j] -= f * ort[i]
                for i in range(high + 1):
                    f = 0.0
                    for j in range(high, m - 1, -1):
                        f += ort[j] * hv[i * n + j]
                    f /= h
                    for j in range(m, high + 1):
                        hv[i * n + j] -= f * ort[j]
                ort[m] = scale * ort[m]
                hv[m * n + m - 1] = scale * g

        for i in range(n):
            for j in range(n):
                p[i * n + j] = 1.0 if i == j else 0.0
        for m in range(high - 1, 0, -1):
            if hv[m * n + m - 1] != 0.0:
                for i in range(m + 1, high + 1):
                    ort[i] = hv[i * n + m - 1]
                for j in range(m, high + 1):
                    g = 0.0
                    for i in range(m, high + 1):
                        g += ort[i] * p[i * n + j]
                    # Double division avoids possible underflow
                    g = (g / ort[m]) / hv[m * n + m - 1]
                    for i in range(m, high + 1):
                        p[i * n + j] += g * ort[i]

        for i in range(n):
            if i > 0:
                h_out[i * n + i - 1] = hv[i * n + i - 1]
            for j in range(i, n):
                h_out[i * n + j] = hv[i * n + j]
        return 0
    finally:
        PyMem_Free(hv)
        PyMem_Free(ort)


cdef double _hessenberg_norm(const double * t, Py_ssize_t n) noexcept:
    """``_hessenberg_norm``: the sum of the absolute values of the upper Hessenberg part."""
    cdef Py_ssize_t i, j
    cdef double norm = 0.0
    for i in range(n):
        for j in range(i - 1 if i - 1 > 0 else 0, n):
            norm += fabs(t[i * n + j])
    return norm


cdef int _double_qr_step(double * t, double * p, Py_ssize_t n, Py_ssize_t il, Py_ssize_t im,
                         Py_ssize_t iu, double h0, double h1, double h2) except -1:
    """``_double_qr_step`` on rows ``il..iu`` and columns ``im..iu``, in place."""
    cdef double pp = h0
    cdef double q = h1
    cdef double r = h2
    cdef double x = 0.0
    cdef double s, y, z
    cdef Py_ssize_t k, i, j, last
    cdef bint notlast
    for k in range(im, iu):
        notlast = k != iu - 1
        if k != im:
            pp = t[k * n + k - 1]
            q = t[(k + 1) * n + k - 1]
            r = t[(k + 2) * n + k - 1] if notlast else 0.0
            x = fabs(pp) + fabs(q) + fabs(r)
            if x <= _EIGEN_EPS:
                continue
            pp /= x
            q /= x
            r /= x
        s = sqrt(pp * pp + q * q + r * r)
        if pp < 0.0:
            s = -s
        if s != 0.0:
            if k != im:
                t[k * n + k - 1] = -s * x
            elif il != im:
                t[k * n + k - 1] = -t[k * n + k - 1]
            pp += s
            x = pp / s
            y = q / s
            z = r / s
            q /= pp
            r /= pp

            # Row modification
            for j in range(k, n):
                pp = t[k * n + j] + q * t[(k + 1) * n + j]
                if notlast:
                    pp += r * t[(k + 2) * n + j]
                    t[(k + 2) * n + j] -= pp * z
                t[k * n + j] -= pp * x
                t[(k + 1) * n + j] -= pp * y

            # Column modification
            last = iu if iu < k + 3 else k + 3
            for i in range(last + 1):
                pp = x * t[i * n + k] + y * t[i * n + k + 1]
                if notlast:
                    pp += z * t[i * n + k + 2]
                    t[i * n + k + 2] -= pp * r
                t[i * n + k] -= pp
                t[i * n + k + 1] -= pp * q

            # Accumulate transformations
            for i in range(n):
                pp = x * p[i * n + k] + y * p[i * n + k + 1]
                if notlast:
                    pp += z * p[i * n + k + 2]
                    p[i * n + k + 2] -= pp * r
                p[i * n + k] -= pp
                p[i * n + k + 1] -= pp * q

    # Clean up the pivot elements
    for i in range(im + 2, iu + 1):
        t[i * n + i - 2] = 0.0
        if i > im + 2:
            t[i * n + i - 3] = 0.0
    return 0


cdef int _real_schur(const double * a, Py_ssize_t n, double * t, double * p) except -1:
    """``_real_schur``: T into ``t`` and P into ``p``, both zeroed ``n x n`` buffers."""
    cdef double norm, exshift, s, pp, q, z, x, y, w, r, h0, h1, h2, lhs, rhs
    cdef Py_ssize_t iteration, iu, il, im, i, j
    _hessenberg(a, n, t, p)
    norm = _hessenberg_norm(t, n)
    exshift = 0.0
    iteration = 0
    iu = n - 1
    while iu >= 0:
        # Look for a single small sub-diagonal element
        il = iu
        while il > 0:
            s = fabs(t[(il - 1) * n + il - 1]) + fabs(t[il * n + il])
            if s == 0.0:
                s = norm
            if fabs(t[il * n + il - 1]) < _EIGEN_EPS * s:
                break
            il -= 1

        if il == iu:
            # One root found
            t[iu * n + iu] += exshift
            iu -= 1
            iteration = 0
        elif il == iu - 1:
            # Two roots found: split a real pair into an upper triangular block
            pp = (t[(iu - 1) * n + iu - 1] - t[iu * n + iu]) / 2.0
            q = pp * pp + t[iu * n + iu - 1] * t[(iu - 1) * n + iu]
            t[iu * n + iu] += exshift
            t[(iu - 1) * n + iu - 1] += exshift
            if q >= 0:
                z = sqrt(fabs(q))
                if pp >= 0:
                    z = pp + z
                else:
                    z = pp - z
                x = t[iu * n + iu - 1]
                s = fabs(x) + fabs(z)
                pp = x / s
                q = z / s
                r = sqrt(pp * pp + q * q)
                pp /= r
                q /= r
                for j in range(iu - 1, n):
                    z = t[(iu - 1) * n + j]
                    t[(iu - 1) * n + j] = q * z + pp * t[iu * n + j]
                    t[iu * n + j] = q * t[iu * n + j] - pp * z
                for i in range(iu + 1):
                    z = t[i * n + iu - 1]
                    t[i * n + iu - 1] = q * z + pp * t[i * n + iu]
                    t[i * n + iu] = q * t[i * n + iu] - pp * z
                for i in range(n):
                    z = p[i * n + iu - 1]
                    p[i * n + iu - 1] = q * z + pp * p[i * n + iu]
                    p[i * n + iu] = q * p[i * n + iu] - pp * z
            iu -= 2
            iteration = 0
        else:
            # No convergence yet: form the shift
            x = t[iu * n + iu]
            y = 0.0
            w = 0.0
            if il < iu:
                y = t[(iu - 1) * n + iu - 1]
                w = t[iu * n + iu - 1] * t[(iu - 1) * n + iu]
            if iteration == 10:
                # Wilkinson's original ad hoc shift
                exshift += x
                for i in range(iu + 1):
                    t[i * n + i] -= x
                s = fabs(t[iu * n + iu - 1]) + fabs(t[(iu - 1) * n + iu - 2])
                x = 0.75 * s
                y = 0.75 * s
                w = -0.4375 * s * s
            if iteration == 30:
                # MATLAB's new ad hoc shift
                s = (y - x) / 2.0
                s = s * s + w
                if s > 0.0:
                    s = sqrt(s)
                    if y < x:
                        s = -s
                    s = x - w / ((y - x) / 2.0 + s)
                    for i in range(iu + 1):
                        t[i * n + i] -= s
                    exshift += s
                    x = 0.964
                    y = 0.964
                    w = 0.964
            iteration += 1
            if iteration > 100:
                _raise_signal('_NotConverged')

            # Look for two consecutive small sub-diagonal elements
            im = iu - 2
            h0 = 0.0
            h1 = 0.0
            h2 = 0.0
            while im >= il:
                z = t[im * n + im]
                r = x - z
                s = y - z
                h0 = (r * s - w) / t[(im + 1) * n + im] + t[im * n + im + 1]
                h1 = t[(im + 1) * n + im + 1] - z - r - s
                h2 = t[(im + 2) * n + im + 1]
                if im == il:
                    break
                lhs = fabs(t[im * n + im - 1]) * (fabs(h1) + fabs(h2))
                rhs = fabs(h0) * (fabs(t[(im - 1) * n + im - 1]) + fabs(z)
                                  + fabs(t[(im + 1) * n + im + 1]))
                if lhs < _EIGEN_EPS * rhs:
                    break
                im -= 1

            _double_qr_step(t, p, n, il, im, iu, h0, h1, h2)
    return 0


cdef int _complex_div(double xr, double xi, double yr, double yi,
                      double * out_r, double * out_i) except -1:
    """``_complex_div``: Smith's algorithm. Both results are computed before either is stored."""
    cdef double q, denominator, real, imaginary
    if fabs(yr) < fabs(yi):
        q = yr / yi
        denominator = yr * q + yi
        real = (xr * q + xi) / denominator
        imaginary = (xi * q - xr) / denominator
    else:
        q = yi / yr
        denominator = yi * q + yr
        real = (xi * q + xr) / denominator
        imaginary = (xi - xr * q) / denominator
    out_r[0] = real
    out_i[0] = imaginary
    return 0


cdef int _eigen_general(const double * a, Py_ssize_t n, double * re, double * v) except -1:
    """``_eigen_general``: the real parts into ``re``, the vector columns into ``v``."""
    cdef double * t = _alloc(n * n)
    cdef double * im = NULL
    cdef Py_ssize_t i, j, k, idx, ll
    cdef double x, y, pp, z, norm, r, s, q, w, tt, ra, sa, vr, vi
    try:
        im = _alloc(n)
        _real_schur(a, n, t, v)

        # Read the eigenvalues off the 1x1 and 2x2 diagonal blocks
        i = 0
        while i < n:
            if i == n - 1 or fabs(t[(i + 1) * n + i]) <= _EIGEN_SPLIT_TOLERANCE:
                re[i] = t[i * n + i]
            else:
                x = t[(i + 1) * n + i + 1]
                pp = 0.5 * (t[i * n + i] - x)
                z = sqrt(fabs(pp * pp + t[(i + 1) * n + i] * t[i * n + i + 1]))
                re[i] = x + pp
                im[i] = z
                re[i + 1] = x + pp
                im[i + 1] = -z
                i += 1
            i += 1

        norm = _hessenberg_norm(t, n)
        if norm <= _EIGEN_SPLIT_TOLERANCE:
            _raise_signal('_ZeroNorm')

        # Back-substitute to find the vectors of the upper triangular form
        r = 0.0
        s = 0.0
        z = 0.0
        for idx in range(n - 1, -1, -1):
            pp = re[idx]
            q = im[idx]
            if fabs(q) <= _EIGEN_MIN_DOUBLE:
                # Real vector
                ll = idx
                t[idx * n + idx] = 1.0
                for i in range(idx - 1, -1, -1):
                    w = t[i * n + i] - pp
                    r = 0.0
                    for j in range(ll, idx + 1):
                        r += t[i * n + j] * t[j * n + idx]
                    if im[i] < -_EIGEN_SPLIT_TOLERANCE:
                        z = w
                        s = r
                    else:
                        ll = i
                        if fabs(im[i]) <= _EIGEN_MIN_DOUBLE:
                            if w != 0.0:
                                t[i * n + idx] = -r / w
                            else:
                                t[i * n + idx] = -r / (_EIGEN_EPS * norm)
                        else:
                            # Solve the real equations
                            x = t[i * n + i + 1]
                            y = t[(i + 1) * n + i]
                            q = (re[i] - pp) * (re[i] - pp) + im[i] * im[i]
                            tt = (x * s - z * r) / q
                            t[i * n + idx] = tt
                            if fabs(x) > fabs(z):
                                t[(i + 1) * n + idx] = (-r - w * tt) / x
                            else:
                                t[(i + 1) * n + idx] = (-s - y * tt) / z
                        # Overflow control
                        tt = fabs(t[i * n + idx])
                        if (_EIGEN_EPS * tt) * tt > 1:
                            for j in range(i, idx + 1):
                                t[j * n + idx] /= tt
            elif q < 0.0:
                # Complex vector: the last vector component is imaginary, so the matrix is
                # triangular
                ll = idx - 1
                if fabs(t[idx * n + idx - 1]) > fabs(t[(idx - 1) * n + idx]):
                    t[(idx - 1) * n + idx - 1] = q / t[idx * n + idx - 1]
                    t[(idx - 1) * n + idx] = -(t[idx * n + idx] - pp) / t[idx * n + idx - 1]
                else:
                    _complex_div(0.0, -t[(idx - 1) * n + idx], t[(idx - 1) * n + idx - 1] - pp, q,
                                 &t[(idx - 1) * n + idx - 1], &t[(idx - 1) * n + idx])
                t[idx * n + idx - 1] = 0.0
                t[idx * n + idx] = 1.0
                for i in range(idx - 2, -1, -1):
                    ra = 0.0
                    sa = 0.0
                    for j in range(ll, idx + 1):
                        ra += t[i * n + j] * t[j * n + idx - 1]
                        sa += t[i * n + j] * t[j * n + idx]
                    w = t[i * n + i] - pp
                    if im[i] < -_EIGEN_SPLIT_TOLERANCE:
                        z = w
                        r = ra
                        s = sa
                    else:
                        ll = i
                        if fabs(im[i]) <= _EIGEN_MIN_DOUBLE:
                            _complex_div(-ra, -sa, w, q, &t[i * n + idx - 1], &t[i * n + idx])
                        else:
                            # Solve the complex equations
                            x = t[i * n + i + 1]
                            y = t[(i + 1) * n + i]
                            vr = (re[i] - pp) * (re[i] - pp) + im[i] * im[i] - q * q
                            vi = (re[i] - pp) * 2.0 * q
                            if fabs(vr) <= _EIGEN_MIN_DOUBLE and fabs(vi) <= _EIGEN_MIN_DOUBLE:
                                vr = (_EIGEN_EPS * norm
                                      * (fabs(w) + fabs(q) + fabs(x) + fabs(y) + fabs(z)))
                            _complex_div(x * r - z * ra + q * sa, x * s - z * sa - q * ra, vr, vi,
                                         &t[i * n + idx - 1], &t[i * n + idx])
                            if fabs(x) > (fabs(z) + fabs(q)):
                                t[(i + 1) * n + idx - 1] = (
                                    (-ra - w * t[i * n + idx - 1] + q * t[i * n + idx]) / x)
                                t[(i + 1) * n + idx] = (
                                    (-sa - w * t[i * n + idx] - q * t[i * n + idx - 1]) / x)
                            else:
                                _complex_div(-r - y * t[i * n + idx - 1], -s - y * t[i * n + idx],
                                             z, q, &t[(i + 1) * n + idx - 1],
                                             &t[(i + 1) * n + idx])
                        # Overflow control
                        tt = _pymax(fabs(t[i * n + idx - 1]), fabs(t[i * n + idx]))
                        if (_EIGEN_EPS * tt) * tt > 1:
                            for j in range(i, idx + 1):
                                t[j * n + idx - 1] /= tt
                                t[j * n + idx] /= tt

        # Back transformation to the eigenvectors of the original matrix
        for j in range(n - 1, -1, -1):
            for i in range(n):
                z = 0.0
                for k in range(j + 1):
                    z += v[i * n + k] * t[k * n + j]
                v[i * n + j] = z
        return 0
    finally:
        PyMem_Free(t)
        PyMem_Free(im)


def eigen_decomposition(list a):
    """
    Compute the real eigenvalues and the eigenvectors of a square float matrix.

    :param a: The rows of the matrix; they are not modified.
    :return: The eigenvalues and the rows of the matrix whose columns are the eigenvectors.
    :raises _NotConverged: If the iteration does not converge.
    :raises _ZeroNorm: If a non-symmetric matrix has a zero norm.
    """
    cdef Py_ssize_t n = PyList_GET_SIZE(a)
    cdef double * data = _load(a, n, n)
    cdef double * values = NULL
    cdef double * vectors = NULL
    cdef double tolerance = <double> (10 * n * n) * _EIGEN_EPS
    cdef double aij, aji
    cdef bint symmetric = True
    cdef Py_ssize_t i, j
    cdef list out_values
    try:
        values = _alloc(n)
        vectors = _alloc(n * n)
        for i in range(n):
            for j in range(i + 1, n):
                aij = data[i * n + j]
                aji = data[j * n + i]
                if fabs(aij - aji) > _pymax(fabs(aij), fabs(aji)) * tolerance:
                    symmetric = False
                    break
            if not symmetric:
                break
        if symmetric:
            _eigen_symmetric(data, n, values, vectors)
        else:
            _eigen_general(data, n, values, vectors)
        out_values = <list> _store(values, 1, n)[0]
        return out_values, _store(vectors, n, n)
    finally:
        PyMem_Free(data)
        PyMem_Free(values)
        PyMem_Free(vectors)


# Float fast paths of the cell-typed methods
#
# A matrix cell is any Python object: an int, a float, a bool, an na. These routines run only
# when every cell involved is exactly a ``float``, where the generic loops of the Python
# methods reduce to the double arithmetic below; they return ``NotImplemented`` for anything
# else, and the method runs its own loop.

cdef double * _load_floats(list a, Py_ssize_t rows, Py_ssize_t cols, bint * exact) except NULL:
    """
    Copy rows whose cells are all exactly ``float`` into a fresh row-major buffer.

    ``exact`` is cleared, and the buffer left unfinished, at the first other cell or row
    of another length.
    """
    cdef double * data = _alloc(rows * cols)
    cdef Py_ssize_t i, j
    cdef list row
    cdef object cell
    exact[0] = True
    try:
        for i in range(rows):
            row = <list?> a[i]
            if PyList_GET_SIZE(row) != cols:
                exact[0] = False
                return data
            for j in range(cols):
                cell = <object> PyList_GET_ITEM(row, j)
                if type(cell) is not float:
                    exact[0] = False
                    return data
                data[i * cols + j] = <double> cell
    except:
        PyMem_Free(data)
        raise
    return data


def float_product(list a, list b):
    """
    The matrix product of ``Matrix.mult`` for two matrices of floats.

    :param a: The rows of the left matrix.
    :param b: The rows of the right matrix; it has as many rows as ``a`` has columns.
    :return: The rows of the product, or NotImplemented unless every cell is a float and no
             dimension is zero.
    """
    cdef Py_ssize_t n_rows = PyList_GET_SIZE(a)
    cdef Py_ssize_t n_sum = PyList_GET_SIZE(b)
    cdef Py_ssize_t n_cols
    cdef double * left = NULL
    cdef double * right = NULL
    cdef double * out = NULL
    cdef bint exact
    if n_rows == 0 or n_sum == 0:
        return NotImplemented
    n_cols = PyList_GET_SIZE(<list?> b[0])
    if n_cols == 0:
        return NotImplemented
    try:
        left = _load_floats(a, n_rows, n_sum, &exact)
        if not exact:
            return NotImplemented
        right = _load_floats(b, n_sum, n_cols, &exact)
        if not exact:
            return NotImplemented
        out = _alloc(n_rows * n_cols)
        # The method sums each cell from the int 0 in column order: 0 + x is x for a float
        _multiply(left, right, out, n_rows, n_sum, n_cols)
        return _store(out, n_rows, n_cols)
    finally:
        PyMem_Free(left)
        PyMem_Free(right)
        PyMem_Free(out)


def float_vector_product(list a, list vector):
    """
    The matrix-vector product of ``Matrix.mult`` for a matrix and an array of floats.

    :param a: The rows of the matrix.
    :param vector: The array; it has as many elements as ``a`` has columns.
    :return: The product array, or NotImplemented unless every cell is a float and no
             dimension is zero.
    """
    cdef Py_ssize_t n_rows = PyList_GET_SIZE(a)
    cdef Py_ssize_t n_cols = PyList_GET_SIZE(vector)
    cdef double * left = NULL
    cdef double * right = NULL
    cdef double * out = NULL
    cdef bint exact
    cdef Py_ssize_t i, j
    cdef double total
    cdef list wrapped
    if n_rows == 0 or n_cols == 0:
        return NotImplemented
    try:
        left = _load_floats(a, n_rows, n_cols, &exact)
        if not exact:
            return NotImplemented
        wrapped = [vector]
        right = _load_floats(wrapped, 1, n_cols, &exact)
        if not exact:
            return NotImplemented
        out = _alloc(n_rows)
        for i in range(n_rows):
            total = 0.0
            for j in range(n_cols):
                total += left[i * n_cols + j] * right[j]
            out[i] = total
        return <list> _store(out, 1, n_rows)[0]
    finally:
        PyMem_Free(left)
        PyMem_Free(right)
        PyMem_Free(out)


def float_kron(list a, list b):
    """
    The Kronecker product of ``Matrix.kron`` for two matrices of floats.

    :param a: The rows of the left matrix.
    :param b: The rows of the right matrix.
    :return: The rows of the product, or NotImplemented unless every cell is a float and no
             dimension is zero.
    """
    cdef Py_ssize_t a_rows = PyList_GET_SIZE(a)
    cdef Py_ssize_t b_rows = PyList_GET_SIZE(b)
    cdef Py_ssize_t a_cols, b_cols, i, j, k, l, out_cols
    cdef double * left = NULL
    cdef double * right = NULL
    cdef double * out = NULL
    cdef bint exact
    if a_rows == 0 or b_rows == 0:
        return NotImplemented
    a_cols = PyList_GET_SIZE(<list?> a[0])
    b_cols = PyList_GET_SIZE(<list?> b[0])
    if a_cols == 0 or b_cols == 0:
        return NotImplemented
    out_cols = a_cols * b_cols
    try:
        left = _load_floats(a, a_rows, a_cols, &exact)
        if not exact:
            return NotImplemented
        right = _load_floats(b, b_rows, b_cols, &exact)
        if not exact:
            return NotImplemented
        out = _alloc(a_rows * b_rows * out_cols)
        for i in range(a_rows):
            for j in range(a_cols):
                for k in range(b_rows):
                    for l in range(b_cols):
                        out[(i * b_rows + k) * out_cols + j * b_cols + l] = (
                            left[i * a_cols + j] * right[k * b_cols + l])
        return _store(out, a_rows * b_rows, out_cols)
    finally:
        PyMem_Free(left)
        PyMem_Free(right)
        PyMem_Free(out)


def float_determinant(list a):
    """
    The LU determinant of ``Matrix._lu_determinant`` for a square matrix of floats.

    :param a: The rows of the matrix; they are not modified.
    :return: The determinant (the int 0 at a zero pivot, as the method returns it), or
             NotImplemented unless every cell is a float.
    """
    cdef Py_ssize_t n = PyList_GET_SIZE(a)
    cdef double * lu = NULL
    cdef bint exact
    cdef Py_ssize_t i, j, k, max_row
    cdef double det, factor, swap_value
    if n == 0:
        return NotImplemented
    try:
        lu = _load_floats(a, n, n, &exact)
        if not exact:
            return NotImplemented
        # The method starts from the int 1: 1 * x and -1 * x are x and -x for a float
        det = 1.0
        for i in range(n):
            # Find pivot
            max_row = i
            for k in range(i + 1, n):
                if fabs(lu[k * n + i]) > fabs(lu[max_row * n + i]):
                    max_row = k
            # Swap rows if needed
            if max_row != i:
                for j in range(n):
                    swap_value = lu[i * n + j]
                    lu[i * n + j] = lu[max_row * n + j]
                    lu[max_row * n + j] = swap_value
                det *= -1.0
            # Check for zero pivot
            if lu[i * n + i] == 0:
                return 0
            det *= lu[i * n + i]
            # Eliminate column
            for k in range(i + 1, n):
                factor = lu[k * n + i] / lu[i * n + i]
                for j in range(i + 1, n):
                    lu[k * n + j] -= factor * lu[i * n + j]
        return det
    finally:
        PyMem_Free(lu)


def float_rank(list a, Py_ssize_t cols):
    """
    The row echelon rank of ``Matrix.rank`` for a matrix of floats.

    :param a: The rows of the matrix; they are not modified.
    :param cols: The number of columns.
    :return: The rank, or NotImplemented unless every cell is a float.
    """
    cdef Py_ssize_t rows = PyList_GET_SIZE(a)
    cdef double * m = NULL
    cdef bint exact
    cdef Py_ssize_t col, row, j, pivot_row
    cdef Py_ssize_t rank = 0
    cdef double factor, swap_value
    if rows == 0 or cols == 0:
        return NotImplemented
    try:
        m = _load_floats(a, rows, cols, &exact)
        if not exact:
            return NotImplemented
        for col in range(cols):
            # Find pivot
            pivot_row = -1
            for row in range(rank, rows):
                if m[row * cols + col] != 0:
                    pivot_row = row
                    break
            if pivot_row < 0:
                continue
            # Swap rows
            if pivot_row != rank:
                for j in range(cols):
                    swap_value = m[rank * cols + j]
                    m[rank * cols + j] = m[pivot_row * cols + j]
                    m[pivot_row * cols + j] = swap_value
            # Eliminate column
            for row in range(rank + 1, rows):
                if m[row * cols + col] != 0:
                    factor = m[row * cols + col] / m[rank * cols + col]
                    for j in range(col, cols):
                        m[row * cols + j] -= factor * m[rank * cols + j]
            rank += 1
        return rank
    finally:
        PyMem_Free(m)
