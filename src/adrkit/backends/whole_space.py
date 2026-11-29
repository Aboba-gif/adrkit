"""Наблюдения линейной ADR на плоскости по гауссову ядру."""

from dataclasses import dataclass, replace
import numpy as np
from numpy.polynomial.legendre import leggauss
from adrkit._gaussian import _kernel_breakpoints, _kernel_panels, _spatial_point, gaussian_kernel
from adrkit._numeric import real_array, real_scalar
from adrkit.spaces import MatrixMap


@dataclass(frozen=True)
class Transport:
    """Постоянные коэффициенты ADR и гауссового наблюдения.

    Parameters
    ----------
    diffusion : float
        Положительная диффузия в единицах длина²/время.
    velocity : array_like, shape (2,)
        Конечная скорость в единицах длина/время.
    reaction : float
        Неотрицательные линейные потери в обратных единицах времени.
    footprint : float
        Положительное стандартное отклонение пространственного
        усреднения по каждой координате в единицах длины.
    """

    diffusion: float
    velocity: tuple[float, float]
    reaction: float
    footprint: float

    def __post_init__(self):
        for name in ("diffusion", "reaction", "footprint"):
            object.__setattr__(self, name, real_scalar(getattr(self, name), name=name))
        try:
            velocity = tuple(self.velocity)
        except TypeError as error:
            raise ValueError("A finite real two-component velocity is required") from error
        if len(velocity) != 2:
            raise ValueError("A finite real two-component velocity is required")
        object.__setattr__(
            self, "velocity", tuple(real_scalar(value, name="velocity") for value in velocity)
        )
        if self.diffusion <= 0 or self.footprint <= 0:
            raise ValueError("Finite positive diffusion and footprint are required")
        if self.reaction < 0:
            raise ValueError("Nonnegative reaction and a 2D velocity are required")

    def normalized(self, a, time_scale):
        r"""Пересчитать коэффициенты при смене координат и времени.

        Parameters
        ----------
        a : float
            Положительный множитель пространственных координат.
        time_scale : float
            Положительный делитель временной координаты.

        Returns
        -------
        transport : Transport
            Коэффициенты в координатах, заданных новыми масштабами.

        Notes
        -----
        Для исходных координат :math:`x,t` новые координаты равны

        .. math::

            x' = a x,\qquad t' = t / T,

        где :math:`T` — `time_scale`.
        """
        a = real_scalar(a, name="a")
        time_scale = real_scalar(time_scale, name="time_scale")
        if a <= 0 or time_scale <= 0:
            raise ValueError("Positive coordinate/time scales are required")
        return replace(
            self,
            diffusion=time_scale * a * a * self.diffusion,
            velocity=tuple(time_scale * a * np.asarray(self.velocity)),
            reaction=time_scale * self.reaction,
            footprint=a * self.footprint,
        )


def observation_matrix(times, receivers, source, edges, model, order=24):
    """Построить наблюдения кусочно-постоянного источника.

    Parameters
    ----------
    times : array_like, shape (m,)
        Конечные времена наблюдений.
    receivers : array_like, shape (m, 2)
        Координаты приёмника для каждой строки наблюдения.
    source : array_like, shape (2,)
        Положение точечного источника.
    edges : array_like, shape (n+1,)
        Конечные строго возрастающие границы интервалов
        интенсивности.
    model : Transport
        Коэффициенты в согласованных единицах времени и длины.
    order : int, optional
        Порядок квадратуры Гаусса — Лежандра, не меньше двух.

    Returns
    -------
    matrix : ndarray, shape (m, n)
        Столбцы соответствуют интервалам edges, строки — парам
        времени и приёмника; единицы время/площадь.

    Notes
    -----
    Временные интегралы ядра приближённо вычисляются квадратурой.
    Интервалы после времени наблюдения дают нулевой вклад. Интеграл
    разбивается в максимуме ядра по запаздыванию
    и с обеих сторон от него на расстояниях в одну, две, четыре и далее
    локальных временных ширины. Порядок задаёт число узлов на каждой части.
    У источника ядро быстро меняется при малых запаздываниях порядка
    ``footprint**2 / (2 * diffusion)``. Если интервал длиннее этого масштаба,
    проверяйте элементы матрицы с последовательным удвоением ``order``
    до требуемой точности наблюдений. Разность двух приближений служит
    эмпирической оценкой сходимости.

    Для приёмника в точке источника, нулевой скорости и реакции, единичной
    интенсивности на интервале [0, T] и наблюдения в момент T точный отклик
    равен ``log1p(2 * D * T / footprint**2) / (4 * pi * D)``.
    При D = 1 м²/с, footprint = 1 м и T = 3600 с это 0,706805 с/м².
    Для этого примера при порядке 24 составная квадратура даёт 0,706805 с/м².
    """
    times = real_array(times, name="times")
    receivers = real_array(receivers, name="receivers")
    source = _spatial_point(source, "source")
    edges = real_array(edges, name="edges")
    if times.ndim != 1 or receivers.shape != (len(times), 2):
        raise ValueError("Incompatible observation arrays")
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("Strictly increasing bin edges are required")
    if (
        isinstance(order, (bool, np.bool_))
        or not isinstance(order, (int, np.integer))
        or order < 2
    ):
        raise ValueError("Quadrature order must be an integer >= 2")
    nodes, weights = leggauss(order)
    A = np.zeros((len(times), len(edges) - 1))
    for receiver in np.unique(receivers, axis=0):
        sel = np.all(receivers == receiver, axis=1)
        t = times[sel, None]
        origin = np.maximum(0, t - edges[1:])
        covered = np.clip(t - edges[:-1], 0.0, np.diff(edges))
        cuts = _kernel_breakpoints(receiver, source, model, (t - edges[0]).max())
        totals = np.zeros_like(covered)
        for active, _, values in _kernel_panels(
            np.zeros_like(covered), covered, origin, receiver, source, model, nodes, weights, cuts
        ):
            totals[active] += values.sum(axis=1)
        A[sel] = totals
    return A


class WholeSpacePredictor(MatrixMap):
    """Линейный прогноз концентрации на плоскости.

    Parameters
    ----------
    times : array_like, shape (m,)
        Конечные времена наблюдений в единицах времени `model`.
    receivers : array_like, shape (m, 2)
        Координаты приёмника каждой строки в единицах длины `model`.
    source : array_like, shape (2,)
        Положение источника в тех же единицах длины.
    edges : array_like, shape (n+1,)
        Конечные строго возрастающие границы интервалов интенсивности
        в тех же единицах времени.
    model : Transport
        Постоянные коэффициенты переноса и усреднения.
    domain : ArraySpace
        Вектор коэффициентов формы (len(edges)−1,) в единицах
        интенсивности.
    codomain : ArraySpace
        Вектор наблюдений формы (len(times),) в единицах
        концентрации.
    order : int, optional
        Порядок квадратуры, не меньше двух.

    See Also
    --------
    observation_matrix : Порядок строк, столбцов и единицы матрицы.
    """

    def __init__(self, times, receivers, source, edges, model, *, domain, codomain, order=24):
        matrix = observation_matrix(times, receivers, source, edges, model, order)
        if domain.shape != (matrix.shape[1],) or codomain.shape != (matrix.shape[0],):
            raise ValueError("P0 predictor requires coefficient and observation vectors")
        super().__init__(matrix, domain, codomain)
