"""Gaussian transport kernel and time-quadrature panels shared by P0 and P1 observations."""

import numpy as np

from ._numeric import real_array


def _spatial_point(value, name):
    """Проверить конечные вещественные координаты точки на плоскости."""
    point = real_array(value, name=name)
    if point.shape != (2,):
        raise ValueError(f"{name} must be a finite two-component point")
    return point


def gaussian_kernel(lag, receiver, source, model):
    r"""Вычислить ядро ADR с гауссовым пространственным усреднением.

    Parameters
    ----------
    lag : array_like
        Конечное вещественное неотрицательное запаздывание в единицах времени
        model.
    receiver, source : array_like, shape (2,)
        Конечные вещественные координаты приёмника и точечного источника в единицах длины
        model.
    model : Transport
        Постоянные коэффициенты уравнения и ширина усреднения.

    Returns
    -------
    kernel : ndarray or numpy.floating
        Ядро формы lag в обратных единицах площади.

    Notes
    -----
    Для :math:`\sigma^2=w^2+2D\ell`:

    .. math::

        K(\ell,r,x_0)=\frac{1}{2\pi\sigma^2}
        \exp\!\left(-\kappa\ell
        -\frac{\|r-x_0-v\ell\|^2}{2\sigma^2}\right).

    Здесь :math:`\ell` — `lag`, :math:`r` — `receiver`,
    :math:`x_0` — `source`, :math:`w` — `model.footprint`.
    Коэффициенты :math:`D,v,\kappa` соответствуют `model.diffusion`,
    `model.velocity` и `model.reaction`.
    """
    lag = real_array(lag, name="Lag")
    if np.any(lag < 0):
        raise ValueError("Lag must be finite and nonnegative")
    receiver = _spatial_point(receiver, "receiver")
    source = _spatial_point(source, "source")
    r = receiver - source
    variance = model.footprint**2 + 2 * model.diffusion * lag
    dx = r[0] - model.velocity[0] * lag
    dy = r[1] - model.velocity[1] * lag
    return np.exp(-model.reaction * lag - (dx * dx + dy * dy) / (2 * variance)) / (
        2 * np.pi * variance
    )


def _kernel_breakpoints(receiver, source, model, max_lag):
    """Разбить ось запаздывания около максимума ядра ADR."""
    offset = np.subtract(receiver, source)
    velocity = np.asarray(model.velocity)
    if max_lag <= 0:
        return np.empty(0)

    # Для V = w² + 2Dt логарифмическая производная K равна
    # (c - b*t - a*t²) / V². Числитель монотонно убывает на t >= 0.
    d = model.diffusion
    variance0 = model.footprint**2
    speed2 = velocity @ velocity + 4 * model.reaction * d
    a = d * speed2
    b = variance0 * speed2 + (2 * d) ** 2
    c = d * (offset @ offset) + variance0 * (
        offset @ velocity - 2 * d - model.reaction * variance0
    )
    peak = 0.0
    if c > 0:
        peak = 2 * c / (b + np.hypot(b, 2 * np.sqrt(a) * np.sqrt(c)))
    mode = min(peak, max_lag)
    variance = variance0 + 2 * d * mode
    # Внутри интервала это 1/sqrt(-log(K)''); у граничного максимума
    # учитывается также расстояние, за которое log(K) меняется на единицу.
    width = variance / np.sqrt(b + 2 * a * mode)
    if mode == 0 or mode < peak:
        slope_numerator = abs(c - mode * (b + a * mode))
        if slope_numerator > 0:
            width = min(width, variance / slope_numerator * variance)

    distance = max(mode, max_lag - mode)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Kernel time scale is not representable")
    levels = max(0, int(np.ceil(np.log2(distance) - np.log2(width))))
    offsets = np.ldexp(width, np.arange(levels))
    cuts = np.r_[mode - offsets, mode, mode + offsets]
    return np.unique(cuts[(cuts > 0) & (cuts < max_lag)])


def _kernel_panels(lower, upper, origin, receiver, source, model, nodes, weights, cuts):
    """Integrate K(origin + z) on each local interval, splitting at kernel lag scales."""
    lower = lower.copy()
    for cut in (*cuts, np.inf):
        local_cut = cut - origin
        selected = (lower < upper) & (lower < local_cut)
        if selected.any():
            end = np.minimum(upper[selected], local_cut[selected])
            span = (end - lower[selected])[:, None]
            z = lower[selected, None] + 0.5 * span * (nodes + 1)
            kernel = gaussian_kernel(origin[selected, None] + z, receiver, source, model)
            yield selected, z, 0.5 * span * weights * kernel
            lower[selected] = end
