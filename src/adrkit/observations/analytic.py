"""Линейные наблюдения источника P1 по ядру ADR на плоскости."""

from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss

from adrkit._numeric import real_array, real_scalar
from adrkit._gaussian import _kernel_breakpoints, _kernel_panels
from adrkit.backends.whole_space import Transport
from adrkit.sources import P1Basis
from adrkit.spaces import matrix_map


@dataclass(frozen=True, init=False)
class SensorSpec:
    """Времена, приёмники и окна наблюдения.

    Parameters
    ----------
    times : array_like, shape (m,)
        Непустой вектор конечных времён в time_unit.
    receivers : array_like, shape (m, 2)
        Конечные координаты приёмника каждой строки в length_unit.
    windows : array_like, shape (m,), or None, optional
        Положительные ширины предшествующих окон в time_unit; None
        задаёт мгновенные наблюдения.
    time_unit, length_unit : str, optional
        Обозначения согласованных единиц времени и длины.

    Notes
    -----
    Порядок строк сохраняется. Каждое временное окно заканчивается
    в момент соответствующего наблюдения; среднее делится на полную ширину.
    """

    times: tuple
    receivers: tuple
    windows: tuple | None
    time_unit: str
    length_unit: str

    def __init__(self, times, receivers, *, windows=None, time_unit="s", length_unit="m"):
        times = real_array(times, name="sensor times")
        receivers = real_array(receivers, name="sensor receivers")
        if times.ndim != 1 or not len(times) or receivers.shape != (len(times), 2):
            raise ValueError("Finite times and paired 2D receivers required")
        if not time_unit or not length_unit:
            raise ValueError("Explicit time and length units required")
        if windows is not None:
            windows = real_array(windows, name="sensor windows")
            if windows.shape != times.shape or np.any(windows <= 0):
                raise ValueError("One positive backward window width per row required")
            windows = tuple(windows.tolist())
        object.__setattr__(self, "times", tuple(times.tolist()))
        object.__setattr__(self, "receivers", tuple(map(tuple, receivers.tolist())))
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "time_unit", time_unit)
        object.__setattr__(self, "length_unit", length_unit)


@dataclass(frozen=True)
class SpatialSource:
    """Фиксированное положение точечного источника на плоскости.

    Parameters
    ----------
    position : array_like, shape (2,)
        Конечные координаты источника.
    length_unit : str, optional
        Единица координат position.
    """

    position: tuple
    length_unit: str = "m"

    def __post_init__(self):
        position = real_array(self.position, name="source position")
        if position.shape != (2,) or not self.length_unit:
            raise ValueError("A finite fixed spatial delta position and length unit required")
        object.__setattr__(self, "position", tuple(position.tolist()))


@dataclass(frozen=True)
class Quadrature:
    """Порядок временной квадратуры Гаусса — Лежандра.

    Parameters
    ----------
    order : int, optional
        Число узлов на подынтервале; не меньше двух.
    """

    order: int = 24

    def __post_init__(self):
        if (
            isinstance(self.order, bool)
            or not isinstance(self.order, (int, np.integer))
            or self.order < 2
        ):
            raise ValueError("Gauss order must be an integer >= 2")


def _p1_observation_row(time, knots, durations, width, receiver, source, model, nodes, weights):
    """Отклик линейных функций ячеек в координатах запаздывания."""
    origin = np.maximum(0.0, time - knots[1:])
    covered = np.clip(time - knots[:-1], 0.0, durations)
    cuts = _kernel_breakpoints(receiver, source, model, time - knots[0])
    row = np.zeros(len(knots))
    zero = np.zeros_like(covered)

    def panels(anchor, bounds):
        for left, right in zip(bounds[:-1], bounds[1:]):
            yield from _kernel_panels(
                left, right, anchor, receiver, source, model, nodes, weights, cuts
            )

    def add(active, kernel, age):
        # age is measured back from the youngest visible emission in each cell.
        duration = durations[active, None]
        left_hat = (duration - covered[active, None] + age) / duration
        right_hat = (covered[active, None] - age) / duration
        row[:-1][active] += np.sum(kernel * left_hat, axis=1)
        row[1:][active] += np.sum(kernel * right_hat, axis=1)

    if width is None:
        for active, z, kernel in panels(origin, (zero, covered)):
            add(active, kernel, z)
        return row

    # For lag < origin, the overlap grows from the youngest end of the
    # source cell. Start at the observation window's left edge or lag zero.
    start = np.where(
        abs(time - width) < origin, (time - width) - np.minimum(knots[1:], time), origin - width
    )
    initial_overlap = np.maximum(0.0, -start)
    length = np.minimum(width, origin)
    ramp = np.clip(covered - initial_overlap, 0.0, length)
    for active, z, kernel in panels(np.maximum(0.0, start), (zero, ramp, length)):
        overlap = np.minimum(covered[active, None], initial_overlap[active, None] + z)
        add(active, kernel * (overlap / width), overlap / 2)

    # For lag >= origin, the overlap starts at local age z and ends at
    # min(z + width, covered). A linear hat averages to its midpoint value.
    for active, z, kernel in panels(origin, (zero, np.maximum(0.0, covered - width), covered)):
        overlap = np.minimum(width, covered[active, None] - z)
        add(active, kernel * (overlap / width), z + overlap / 2)
    return row


def p1_response(
    basis, sensors, transport, spatial_source, *, quadrature, coefficient_scale, domain, codomain
):
    r"""Создать линейный отклик кусочно-линейного источника.

    Parameters
    ----------
    basis : P1Basis
        Временной базис с коэффициентами в порядке узлов.
    sensors : SensorSpec
        Пары времени и приёмника с необязательными окнами.
    transport : Transport
        Постоянные коэффициенты ADR и положительная ширина
        пространственного усреднения.
    spatial_source : SpatialSource
        Положение точечного источника на плоскости.
    quadrature : Quadrature
        Порядок приближённого временного интегрирования.
    coefficient_scale : float
        Конечный положительный масштаб интенсивности источника.
    domain : ArraySpace
        Вектор формы (basis.size,) с координатами узлов базиса.
    codomain : ArraySpace
        Вектор формы (len(sensors.times),) в порядке строк
        наблюдений.

    Returns
    -------
    response : MapCapabilities
        Прогноз и JVP применяют матрицу отклика; VJP — её
        транспонирование.

    Notes
    -----
    Для мгновенного наблюдения матрица приближает интеграл

    .. math::

        A_{ij} \approx s\int_{t_0}^{\min(t_i,t_N)}
            K(t_i-u,r_i,x_0)\phi_j(u)\,du,\qquad t_i>t_0.

    Здесь :math:`s` — `coefficient_scale`, :math:`\phi_j` —
    функция `basis`, :math:`K` — `gaussian_kernel`,
    :math:`t_0,t_N` — крайние узлы `basis.knots`.
    Время :math:`t_i` и положение :math:`r_i` задаёт строка `sensors`,
    :math:`x_0` — `spatial_source.position`; :math:`u` — время источника.
    До начала интервала базиса отклик нулевой. Оконные наблюдения
    дополнительно усредняются по времени с делением на полную ширину.
    После смены порядка интегрирования линейная функция источника интегрируется
    точно по её пересечению с окном. Квадратура остаётся только по запаздыванию.
    Численные единицы времени, длины и интенсивности согласует вызывающий код.
    """
    if not isinstance(basis, P1Basis) or not isinstance(sensors, SensorSpec):
        raise TypeError("P1Basis and SensorSpec required")
    if not isinstance(transport, Transport) or not isinstance(spatial_source, SpatialSource):
        raise TypeError("Transport and fixed SpatialSource required")
    if not isinstance(quadrature, Quadrature):
        raise TypeError("Explicit Quadrature required")
    if basis.time_unit != sensors.time_unit or sensors.length_unit != spatial_source.length_unit:
        raise ValueError("Source and sensors must use matching time/length units")
    coefficient_scale = real_scalar(coefficient_scale, name="coefficient_scale")
    if coefficient_scale <= 0:
        raise ValueError("Positive finite coefficient scale required")
    if (
        domain.shape != (basis.size,)
        or codomain.shape != (len(sensors.times),)
        or domain.coordinates != (tuple(basis.knots),)
    ):
        raise ValueError("Spaces must match ordered P1 knots and observation rows")
    nodes, weights = leggauss(quadrature.order)
    knots = basis.knots
    durations = np.diff(knots)
    matrix = np.zeros((len(sensors.times), basis.size))
    for row, (time, receiver) in enumerate(zip(sensors.times, sensors.receivers)):
        if time > knots[0]:
            width = None if sensors.windows is None else sensors.windows[row]
            matrix[row] = _p1_observation_row(
                time,
                knots,
                durations,
                width,
                receiver,
                spatial_source.position,
                transport,
                nodes,
                weights,
            )
    return matrix_map(coefficient_scale * matrix, domain=domain, codomain=codomain)
