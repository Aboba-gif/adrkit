"""Проверки вещественных числовых входов для операций обратной задачи."""

import numpy as np

from .._numeric import real_array, real_scalar


def scaled_product_parts(*factors, divisor=1.0):
    """Представить произведение, делённое на divisor, мантиссой и двоичным порядком."""
    mantissa, exponent = np.frexp(factors[0])
    for factor in factors[1:]:
        m, e = np.frexp(factor)
        mantissa = mantissa * m
        exponent = exponent + e
    m, e = np.frexp(divisor)
    return mantissa / m, exponent - e


def sum_parts(mantissa, exponent):
    """Сложить компоненты с двоичными порядками, сохраняя порядок результата отдельно."""
    present = mantissa != 0
    if not np.any(present):
        return 0.0, 0
    common = np.max(exponent, where=present, initial=np.iinfo(np.int32).min)
    return np.sum(np.ldexp(mantissa, exponent - common)), common


def half_inner(left, right, *, factor=1.0, divisor=1.0, right_exponent=0):
    """Вычислить масштабированную полуформу без переполнения отдельных произведений."""
    mantissa, exponent = scaled_product_parts(left, right, factor, divisor=divisor)
    total, order = sum_parts(mantissa, exponent + right_exponent)
    return float(np.ldexp(total, order - 1))


def symmetric_psd_matrix(value, size, *, name, copy=False):
    """Проверить конечную симметричную положительно полуопределённую матрицу.

    Parameters
    ----------
    value : array_like, shape (size, size)
        Вещественная матрица; размер size должен быть положительным.
    size : int
        Число строк и столбцов.
    name : str
        Имя матрицы в сообщении об ошибке.
    copy : bool, optional
        Создать независимую копию.

    Returns
    -------
    matrix : ndarray
        Матрица, прошедшая проверку с численными допусками.
        Исходная матрица не заменяется её симметричной частью;
        проекция собственных значений не выполняется.
    tolerance : float
        Абсолютный допуск отрицательной части собственных значений.

    Notes
    -----
    Собственные значения проверяются у симметричной части матрицы,
    поскольку она определяет квадратичную форму. Допуск симметрии
    допускает малое различие между верхним и нижним треугольниками.
    """
    matrix = real_array(value, name=name, copy=copy)
    if matrix.shape != (size, size) or size == 0:
        raise ValueError(f"{name} must have nonempty shape ({size}, {size})")
    if np.any(matrix.diagonal() < 0):
        raise ValueError(f"{name} must be positive semidefinite (negative diagonal)")
    scale = np.abs(matrix).max()
    if scale == 0:
        return matrix, 0.0
    scaled = matrix / scale
    if not np.allclose(scaled, scaled.T, rtol=1e-12, atol=1e-14):
        raise ValueError(f"{name} must be symmetric")
    # Допуск учитывает округление собственных значений; исходная матрица сохраняется.
    eigenvalues = np.linalg.eigvalsh(0.5 * (scaled + scaled.T))
    tolerance = 100 * np.finfo(float).eps * np.max(np.abs(eigenvalues))
    if eigenvalues.min() < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite")
    return matrix, float(tolerance * scale)
