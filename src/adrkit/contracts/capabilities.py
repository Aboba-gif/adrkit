"""Прогнозы, производные и скалярные операции компонентов."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from adrkit.errors import CapabilityError

if TYPE_CHECKING:
    from adrkit.spaces import ArraySpace


class Predict(Protocol):
    """Прогноз по аргументу отображения."""

    def predict(self, x: Any) -> Any:
        """Вычислить прогноз по аргументу.

        Parameters
        ----------
        x : object
            Аргумент в пространстве отображения.

        Returns
        -------
        prediction : object
            Результат в пространстве значений отображения;
            форму и единицы задаёт реализация.
        """
        ...


class JVP(Protocol):
    """Действие производной в точке на направление."""

    def jvp(self, at: Any, direction: Any) -> Any:
        """Применить производную к направлению.

        Parameters
        ----------
        at, direction : object
            Точка и направление в пространстве аргументов.

        Returns
        -------
        tangent : object
            Направление в пространстве результата.
        """
        ...


class VJP(Protocol):
    """Перенос ковектора транспонированной производной."""

    def vjp(self, at: Any, cotangent: Any) -> Any:
        """Перенести ковектор в пространство аргументов.

        Parameters
        ----------
        at : object
            Точка в пространстве аргументов.
        cotangent : object
            Ковектор в пространстве результатов.

        Returns
        -------
        covector : object
            Координатный ковектор аргумента; метрический градиент
            строится отдельно.
        """
        ...


class Jacobian(Protocol):
    """Полная матрица производной в координатном порядке C."""

    def jacobian(self, at: Any) -> Any:
        """Вычислить матрицу формы (codomain.size, domain.size).

        Parameters
        ----------
        at : object
            Точка пространства аргументов.

        Returns
        -------
        matrix : array_like
            Конечная вещественная матрица: строки следуют выходным,
            столбцы входным координатам в порядке C.
        """
        ...


class ScalarValue(Protocol):
    """Значение скалярного функционала."""

    def value(self, x: Any) -> float:
        """Вычислить значение функционала.

        Parameters
        ----------
        x : object
            Точка области определения.

        Returns
        -------
        value : float
            Скалярное значение; единицы задаёт функционал.
        """
        ...


class ScalarCotangent(Protocol):
    """Координатная производная скалярного функционала."""

    def cotangent(self, x: Any) -> Any:
        """Вычислить координатный ковектор функционала.

        Parameters
        ----------
        x : object
            Точка области определения.

        Returns
        -------
        covector : object
            Координаты производной в пространстве аргумента;
            преобразование Рисса не выполняется.
        """
        ...


class ScalarValueAndCotangent(Protocol):
    """Совместное вычисление значения функционала и ковектора."""

    def value_and_cotangent(self, x: Any) -> tuple[float, Any]:
        """Вычислить значение и ковектор одним вызовом.

        Parameters
        ----------
        x : object
            Точка области определения.

        Returns
        -------
        value : float
            Значение функционала.
        covector : object
            Координатная производная в той же точке.
        """
        ...


class Prox(Protocol):
    """Проксимальная операция функционала с заданным шагом."""

    def prox(self, x: Any, step: float) -> Any:
        """Применить проксимальную операцию с заданным шагом.

        Parameters
        ----------
        x : object
            Точка области определения.
        step : float
            Положительный параметр шага.

        Returns
        -------
        point : object
            Результат в области определения; скалярное произведение
            задаёт реализация.
        """
        ...


class TruthSource(Protocol):
    """Значения заданного профиля источника."""

    def value(self, times: Any) -> Any:
        """Вычислить заданный профиль источника в моменты времени.

        Parameters
        ----------
        times : array_like
            Моменты в единицах времени профиля.

        Returns
        -------
        values : array_like
            Значения профиля в порядке times, в единицах интенсивности
            источника.
        """
        ...


class TruthDerivative(Protocol):
    """Производная заданного профиля источника по времени."""

    def derivative(self, times: Any) -> Any:
        """Вычислить производную заданного профиля по времени.

        Parameters
        ----------
        times : array_like
            Моменты, в которых производная профиля определена.

        Returns
        -------
        values : array_like
            Производная в порядке times, в единицах интенсивности за
            время.
        """
        ...


@dataclass(frozen=True)
class MapCapabilities:
    """Операции отображения между пространствами массивов.

    Parameters
    ----------
    predict : Predict
        Прогноз в пространстве codomain по аргументу из domain.
    domain, codomain : ArraySpace
        Пространства аргумента и результата.
    jvp : JVP or None, optional
        Действие производной на направление.
    vjp : VJP or None, optional
        Действие транспонированной производной на ковектор.
    jacobian : Jacobian or None, optional
        Явно предоставленная полная матрица производной в порядке C.
        Наличие одноимённого метода само по себе способность не объявляет.

    Notes
    -----
    Вызовы ``mapping(x)``, ``mapping.apply_jvp(at, h)`` и
    ``mapping.apply_vjp(at, z)`` делегируют операции указанным поставщикам.
    Объекты поставщиков доступны в ``predict``, ``jvp`` и ``vjp``.
    """

    predict: Predict
    domain: ArraySpace
    codomain: ArraySpace
    jvp: JVP | None = None
    vjp: VJP | None = None
    jacobian: Jacobian | None = None

    def __post_init__(self) -> None:
        require_capability(self.predict, operation="predict", consumer="map")

    def __call__(self, x: Any) -> Any:
        """Вычислить прогноз из domain в codomain через объявленного поставщика."""
        return self.predict.predict(x)

    def apply_jvp(self, at: Any, direction: Any) -> Any:
        """Применить производную в точке at к направлению из domain."""
        operation = require_capability(self.jvp, operation="JVP", consumer="map")
        return operation.jvp(at, direction)

    def apply_vjp(self, at: Any, cotangent: Any) -> Any:
        """Перенести координатный ковектор из codomain в domain в точке at."""
        operation = require_capability(self.vjp, operation="VJP", consumer="map")
        return operation.vjp(at, cotangent)


@dataclass(frozen=True)
class ScalarCapabilities:
    """Операции скалярного функционала на пространстве массивов.

    Parameters
    ----------
    value : ScalarValue
        Значение функционала.
    domain : ArraySpace
        Пространство аргумента.
    cotangent : ScalarCotangent or None, optional
        Координатная производная.
    prox : Prox or None, optional
        Проксимальная операция.
    prox_pairing : str or None, optional
        Непустое описание скалярного произведения для prox; задаётся
        только вместе с prox.
    value_and_cotangent : ScalarValueAndCotangent or None, optional
        Совместная операция; требует также явно заданный cotangent.
    """

    value: ScalarValue
    domain: ArraySpace
    cotangent: ScalarCotangent | None = None
    prox: Prox | None = None
    prox_pairing: str | None = None
    value_and_cotangent: ScalarValueAndCotangent | None = None

    def __post_init__(self) -> None:
        require_capability(self.value, operation="value", consumer="scalar")
        if self.value_and_cotangent is not None and self.cotangent is None:
            raise ValueError("joint evaluation requires an explicitly declared cotangent")
        if self.prox is None and self.prox_pairing is not None:
            raise ValueError("prox_pairing requires an explicit prox")
        if self.prox is not None and (
            not isinstance(self.prox_pairing, str) or not self.prox_pairing.strip()
        ):
            raise ValueError("prox requires an explicit pairing")


_Capability = TypeVar("_Capability")


def require_capability(
    capability: _Capability | None, *, operation: str, consumer: str
) -> _Capability:
    """Получить явно предоставленную операцию компонента.

    Parameters
    ----------
    capability : object or None
        Операция компонента; None означает её отсутствие.
    operation, consumer : str
        Название операции и её потребителя для сообщения об ошибке.

    Returns
    -------
    capability : object
        Переданный объект без вызова.

    Notes
    -----
    При отсутствии операции вызывается CapabilityError.
    """
    if capability is None:
        raise CapabilityError(f"{consumer} requires {operation}")
    return capability


def validate_map_capabilities(mapping: MapCapabilities, *, name: str = "mapping") -> None:
    """Проверить пространства и объявленные операции отображения.

    Parameters
    ----------
    mapping : MapCapabilities
        Запись отображения; необязательные JVP, VJP и Jacobian могут отсутствовать.
    name : str, optional
        Имя компонента в сообщениях об ошибках.

    Raises
    ------
    TypeError
        Пространство или объявленная операция не соответствует контракту.

    Notes
    -----
    Операции компонента не вызываются; отсутствующие операции не создаются.
    """
    # spaces использует MapCapabilities, поэтому импорт выполняется при проверке.
    from adrkit.spaces import ArraySpace

    if not isinstance(mapping, MapCapabilities):
        raise TypeError(f"{name} must declare MapCapabilities")
    if not isinstance(mapping.domain, ArraySpace) or not isinstance(mapping.codomain, ArraySpace):
        raise TypeError(f"{name} domain and codomain must be ArraySpace records")
    for method in ("predict", "jvp", "vjp", "jacobian"):
        operation = getattr(mapping, method)
        if method == "predict" or operation is not None:
            if not callable(getattr(operation, method, None)):
                label = "prediction" if method == "predict" else method.upper()
                raise TypeError(f"{name} {label} must provide callable {method}()")


def validate_scalar_capabilities(
    functional: ScalarCapabilities, *, name: str = "functional"
) -> None:
    """Проверить пространство и объявленные операции скалярного функционала.

    Parameters
    ----------
    functional : ScalarCapabilities
        Запись функционала с необязательными производной, prox и совместной
        операцией значения и производной.
    name : str, optional
        Имя компонента в сообщениях об ошибках.

    Raises
    ------
    TypeError
        Пространство или объявленная операция не соответствует контракту.

    Notes
    -----
    Операции компонента не вызываются; отсутствующие операции не создаются.
    """
    from adrkit.spaces import ArraySpace

    if not isinstance(functional, ScalarCapabilities):
        raise TypeError(
            f"{name} must declare ScalarCapabilities; use .capabilities() for built-ins"
        )
    if not isinstance(functional.domain, ArraySpace):
        raise TypeError(f"{name} domain must be an ArraySpace record")
    for method in ("value", "cotangent", "prox", "value_and_cotangent"):
        operation = getattr(functional, method)
        if method == "value" or operation is not None:
            if not callable(getattr(operation, method, None)):
                raise TypeError(f"{name} {method} must provide callable {method}()")
