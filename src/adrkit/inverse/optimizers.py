"""Гладкая оптимизация функционалов и нелинейных наименьших квадратов."""

from fractions import Fraction
from inspect import signature
from operator import index

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, lsq_linear, minimize
from scipy.sparse import csr_array, vstack

from adrkit.contracts import (
    MapCapabilities,
    ScalarCapabilities,
    require_capability,
    validate_scalar_capabilities,
)
from adrkit.maps import _jacobian_matrix
from adrkit.spaces import ArraySpace
from .constraints import box_bounds
from ._numeric import real_scalar


def solve_lbfgsb(objective, initial, *, bounds=None, options=None, callback=None):
    """Минимизировать гладкий функционал методом L-BFGS-B.

    Parameters
    ----------
    objective : ScalarCapabilities
        Функционал с координатным cotangent; совместная операция
        используется при наличии.
    initial : array_like
        Конечная начальная точка формы objective.domain.shape.
    bounds : sequence of pairs or None, optional
        Покомпонентные границы в порядке C; None означает отсутствие
        границ.
    options : Mapping or None, optional
        Параметры scipy.optimize.minimize для L-BFGS-B.
    callback : callable or None, optional
        Передаётся без изменения в scipy.optimize.minimize.

    Returns
    -------
    result : scipy.optimize.OptimizeResult
        Оценка x и координатный градиент jac представлены плоскими
        массивами в порядке C.

    Notes
    -----
    Ковектор используется как евклидов градиент координат.
    Единицы аргумента и функционала задаются objective.
    """
    if not isinstance(objective, ScalarCapabilities):
        raise TypeError("objective must declare ScalarCapabilities")
    if not isinstance(objective.domain, ArraySpace):
        raise TypeError("objective domain must be an ArraySpace record")
    derivative = require_capability(
        objective.cotangent, operation="smooth cotangent", consumer="L-BFGS-B"
    )
    for operation, method in (
        (objective.value, "value"),
        (derivative, "cotangent"),
        (objective.value_and_cotangent, "value_and_cotangent"),
    ):
        if operation is not None and not callable(getattr(operation, method, None)):
            raise TypeError(f"L-BFGS-B {method} operation must provide callable {method}()")
    x = objective.domain.array(initial, copy=True)
    checked_bounds = box_bounds(bounds, x.size)

    def function(flat):
        point = objective.domain.array(flat.reshape(objective.domain.shape), copy=True)
        if objective.value_and_cotangent is not None:
            value, gradient = objective.value_and_cotangent.value_and_cotangent(point.copy())
            value = real_scalar(value, name="Smooth optimizer objective")
        else:
            value = real_scalar(
                objective.value.value(point.copy()), name="Smooth optimizer objective"
            )
            gradient = derivative.cotangent(point.copy())
        return value, objective.domain.array(gradient, name="covector", copy=True).ravel()

    return minimize(
        function,
        x.ravel(),
        method="L-BFGS-B",
        jac=True,
        bounds=checked_bounds,
        options=dict(options or {}),
        **({} if callback is None else {"callback": callback}),
    )


def solve_trust_constr(
    objective, initial, *, bounds=None, constraints=(), options=None, callback=None
):
    """Минимизировать гладкий функционал с линейными ограничениями.

    Parameters
    ----------
    objective : ScalarCapabilities
        Функционал с координатным cotangent; совместная операция
        значения и ковектора используется при наличии.
    initial : array_like
        Конечная точка формы objective.domain.shape, допустимая по bounds
        и сохраняемым неравенствам constraints.
    bounds : sequence of pairs or None, optional
        Покомпонентные границы в порядке C; None означает отсутствие
        границ. Они передаются с keep_feasible=True.
    constraints : scipy.optimize.LinearConstraint or sequence, optional
        Одно линейное ограничение или их последовательность. Столбцы
        матриц соответствуют координатам аргумента в порядке C.
        Флаги keep_feasible сохраняются без изменения.
    options : Mapping or None, optional
        Настройки trust-constr для scipy.optimize.minimize.
    callback : callable or None, optional
        Передаётся без изменения в scipy.optimize.minimize.

    Returns
    -------
    result : scipy.optimize.OptimizeResult
        Результат SciPy с плоскими x и grad в порядке C;
        jac содержит матрицы производных ограничений. kkt_tolerance —
        использованный допуск; complementarity — максимум модулей произведений
        множителей на зазоры. При неверном знаке одностороннего множителя
        соответствующее произведение считается бесконечным.

    Notes
    -----
    Используются аналитический координатный ковектор и аппроксимация
    гессиана BFGS. Аргументы функционала не проецируются и не обрезаются.
    keep_feasible сохраняет неравенства; допустимость равенств на всех
    промежуточных пробах SciPy не гарантирует. Проверяется ККТ исходной
    задачи: невязка стационарности, нарушение ограничений и произведения
    множителей на зазоры не превышают gtol. Последний допуск выражен в
    единицах функционала. Параметр барьера не входит в этот критерий.
    """
    validate_scalar_capabilities(objective, name="trust-constr objective")
    derivative = require_capability(
        objective.cotangent, operation="smooth cotangent", consumer="trust-constr"
    )
    x = objective.domain.array(initial, copy=True)
    flat = x.ravel()
    checked_bounds = None
    if bounds is not None:
        lower, upper = np.asarray(box_bounds(bounds, x.size), dtype=float).T
        if np.any(flat < lower) or np.any(flat > upper):
            raise ValueError("Initial point violates bounds")
        checked_bounds = Bounds(lower, upper, keep_feasible=True)
    if isinstance(constraints, LinearConstraint):
        constraints = (constraints,)
    elif isinstance(constraints, (tuple, list)):
        constraints = tuple(constraints)
    else:
        raise TypeError("constraints must contain LinearConstraint objects")
    for constraint in constraints:
        if not isinstance(constraint, LinearConstraint):
            raise TypeError("constraints must contain LinearConstraint objects")
        if constraint.A.shape[1] != flat.size:
            raise ValueError("Linear constraint columns must match the domain size")
        if (
            np.isnan(constraint.lb).any()
            or np.isnan(constraint.ub).any()
            or np.isposinf(constraint.lb).any()
            or np.isneginf(constraint.ub).any()
            or np.any(constraint.lb > constraint.ub)
        ):
            raise ValueError("Invalid linear constraint bounds")
        values = np.asarray(constraint.A @ flat).ravel()
        if not np.isfinite(values).all():
            raise ValueError("Linear constraint values must be finite at the initial point")
        required = constraint.keep_feasible & (constraint.lb != constraint.ub)
        if np.any(required & ((values < constraint.lb) | (values > constraint.ub))):
            raise ValueError("Initial point violates a keep_feasible linear constraint")

    def function(values):
        point = objective.domain.array(values.reshape(objective.domain.shape), copy=True)
        if objective.value_and_cotangent is not None:
            value, gradient = objective.value_and_cotangent.value_and_cotangent(point.copy())
        else:
            value = objective.value.value(point.copy())
            gradient = derivative.cotangent(point.copy())
        return (
            real_scalar(value, name="Smooth optimizer objective"),
            objective.domain.array(gradient, name="covector", copy=True).ravel(),
        )

    restrictions = (*constraints, checked_bounds) if checked_bounds is not None else constraints
    settings = dict(options or {})
    gtol = settings.get("gtol", 1e-8)
    accepted = boundary_stall = False
    progress = callback
    if restrictions:
        # Внутренний критерий SciPy может сработать в минимуме барьерной
        # подзадачи. Сохраняем последовательность итераций до ККТ исходной
        # задачи, штатного лимита, xtol или остановки внешним callback.
        settings["gtol"] = 0.0
        settings.setdefault("initial_barrier_parameter", min(0.1, gtol))
        settings.setdefault("initial_barrier_tolerance", settings["initial_barrier_parameter"])
        keyword_callback = callback is not None and set(signature(callback).parameters) == {
            "intermediate_result"
        }

        def progress(intermediate_result):
            nonlocal accepted, boundary_stall
            state = intermediate_result
            if callback is not None:
                stop = (
                    callback(intermediate_result=state)
                    if keyword_callback
                    else callback(state.x.copy(), state)
                )
                if stop:
                    return True
            accepted = _active_duals_certified(state, restrictions, gtol)
            if not accepted and state.optimality <= gtol and state.constr_violation <= gtol:
                boundary_stall = any(
                    np.any(
                        ((value == r.lb) & (v > 0) | (value == r.ub) & (v < 0)) & (r.lb != r.ub)
                    )
                    for r, value, v in zip(restrictions, state.constr, state.v)
                )
            return accepted or boundary_stall

    result = minimize(
        function,
        flat,
        method="trust-constr",
        jac=True,
        bounds=checked_bounds,
        constraints=constraints,
        options=settings,
        callback=progress,
    )
    if accepted:
        result.success, result.status = True, 1
        result.message = "Original-problem KKT conditions satisfy gtol"
    elif boundary_stall or (
        result.success and not _active_duals_certified(result, restrictions, gtol)
    ):
        result.success, result.status = False, -1
        result.message = (
            "Original-problem feasibility, KKT stationarity or complementarity exceeds gtol"
        )
    result.kkt_tolerance = gtol
    result.complementarity = max(
        (
            np.max(_complementarity(r, c, v), initial=0.0)
            for r, c, v in zip(restrictions, result.constr, result.v)
        ),
        default=0.0,
    )
    return result


def _complementarity(restriction, values, dual):
    # SciPy хранит v_upper-v_lower. Минимальные неотрицательные множители
    # равны положительной и отрицательной частям v, а множитель равенства свободен.
    with np.errstate(over="ignore", invalid="ignore"):
        products = np.where(
            dual > 0,
            dual * (restriction.ub - values),
            np.where(dual < 0, -dual * (values - restriction.lb), 0.0),
        )
    return np.where(restriction.lb == restriction.ub, 0.0, np.abs(products))


def _active_duals_certified(result, restrictions, tolerance):
    """Проверить двойственную допустимость в единицах градиента исходной задачи."""
    if (
        not np.isfinite(result.optimality)
        or result.optimality > tolerance
        or not np.isfinite(result.constr_violation)
        or result.constr_violation > tolerance
    ):
        return False
    limits = []
    for restriction, values, dual in zip(restrictions, result.constr, result.v, strict=True):
        if not np.isfinite(dual).all() or not np.isfinite(values).all():
            return False
        lb, ub = restriction.lb, restriction.ub
        equality = lb == ub
        exceeds = _complementarity(restriction, values, dual) > tolerance
        lower = ~equality & ((values == lb) | np.isposinf(ub) | ((dual > 0) & exceeds))
        upper = ~equality & ((values == ub) | np.isneginf(lb) | ((dual < 0) & exceeds))
        active = equality | (values == lb) | (values == ub)
        limits.append((lower, upper, active))
    if not any(np.any(v[lo] > 0) or np.any(v[up] < 0) for v, (lo, up, _) in zip(result.v, limits)):
        return True

    # Для нижней грани v <= 0, для верхней v >= 0. Сравнивать v с gtol
    # непосредственно нельзя: замена A на s*A меняет v на v/s.
    corrected = [v.copy() for v in result.v]
    for v, (lower, upper, _) in zip(corrected, limits):
        v[lower] = np.minimum(v[lower], 0.0)
        v[upper] = np.maximum(v[upper], 0.0)

    def lagrangian_gradient():
        gradient = result.grad.copy()
        for restriction, v in zip(restrictions, corrected):
            gradient += v if isinstance(restriction, Bounds) else restriction.A.T @ v
        return gradient

    gradient = lagrangian_gradient()
    if np.linalg.norm(gradient, np.inf) > tolerance:
        # У одних покомпонентных границ независимые нормали. При линейных
        # ограничениях сертификат может быть неединственным, в том числе
        # при равенстве и дублирующем его активном неравенстве.
        indices = [np.flatnonzero(active) for _, _, active in limits]
        if all(isinstance(r, Bounds) for r in restrictions) or sum(map(len, indices)) <= 1:
            return False
        blocks, lower_bounds, upper_bounds = [], [], []
        groups = []
        target = -gradient
        for restriction, v, (lo, up, _), rows in zip(restrictions, corrected, limits, indices):
            if not rows.size:
                continue
            if isinstance(restriction, Bounds):
                block = csr_array(
                    (np.ones(rows.size), (np.arange(rows.size), rows)),
                    shape=(rows.size, gradient.size),
                )
            else:
                block = csr_array(restriction.A[rows], dtype=float, copy=True)
            target += block.T @ v[rows]
            scale = abs(block).max(axis=1).toarray().ravel()
            scale[scale == 0] = 1.0
            block.data /= np.repeat(scale, np.diff(block.indptr))
            blocks.append(block)
            groups.append((v, rows, scale))
            lower_bounds.append(np.where(up[rows], 0.0, -np.inf))
            upper_bounds.append(np.where(lo[rows], 0.0, np.inf))
        fit = lsq_linear(
            vstack(blocks).T,
            target,
            bounds=(np.concatenate(lower_bounds), np.concatenate(upper_bounds)),
            lsq_solver="lsmr",
            tol=min(1e-12, tolerance),
        )
        offset = 0
        for v, rows, scale in groups:
            v[rows] = fit.x[offset : offset + rows.size] / scale
            offset += rows.size
        gradient = lagrangian_gradient()
    optimality = np.linalg.norm(gradient, np.inf)
    if not np.isfinite(optimality) or optimality > tolerance:
        return False
    result.v, result.lagrangian_grad, result.optimality = corrected, gradient, optimality
    return True


def _squared_norm_roundoff(values, value):
    """Bound only the outer FP64 evaluation of 0.5*values.T@values.

    The gamma_n model is from Higham (2002), ch. 3,
    doi:10.1137/1.9780898718027. Bounds are rounded outward. No bound on the
    computation of values is supplied. Nonzero subnormal products or a
    subnormal cost disable this relative-error bound.

    For m entries, 2*m counts m products, m-1 additions and the final
    multiplication by 1/2. This total-operation bound is conservative;
    it does not assume a particular BLAS reduction tree or FMA policy.
    """
    limits = np.finfo(float)
    magnitudes = np.abs(values)
    if (
        not np.isfinite(value)
        or value < limits.tiny
        or not np.isfinite(magnitudes).all()
        or np.any((magnitudes > 0) & (magnitudes < np.sqrt(limits.tiny)))
    ):
        return None
    unit_roundoff = limits.eps / 2
    count_error = np.nextafter((2 * values.size) * unit_roundoff, np.inf)
    denominator = np.nextafter(1.0 - count_error, -np.inf)
    if denominator <= 0:
        return None
    gamma = np.nextafter(count_error / denominator, np.inf)
    if gamma >= 1:
        return None
    denominator = np.nextafter(1.0 - gamma, -np.inf)
    relative = np.nextafter(gamma / denominator, np.inf)
    with np.errstate(over="ignore", under="ignore"):
        bound = np.nextafter(relative * value, np.inf)
    return float(bound) if np.isfinite(bound) else None


def _armijo_decrease(values, trial_values, coefficient, step_size, slope):
    """Сравнить точное изменение нормы сохранённых невязок с порогом Армихо.

    В обычном случае применяется разложение разности квадратов и оценка
    округления для суммы со знаками. Рядом с границей или при субнормальных
    операциях сравниваются точные двоичные значения уже вычисленных входов.
    Точность вычисления самих невязок и направленной производной не оценивается.
    """
    limits = np.finfo(float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        differences = trial_values - values
        midpoints = 0.5 * (trial_values + values)
        terms = differences * midpoints
        change = float(terms.sum())
        magnitude = float(np.abs(terms).sum())
        threshold = coefficient * slope * step_size
        # 2*(n+3)*eps bounds both the signed reduction and the two RHS products.
        relative_error = 2 * (terms.size + 3) * limits.eps
        margin = np.nextafter(relative_error * (magnitude + abs(threshold)), np.inf)
        zero_terms = (values == trial_values) | (values == -trial_values)
        normal_terms = (
            (np.abs(differences) >= limits.tiny)
            & (np.abs(midpoints) >= limits.tiny)
            & (np.abs(terms) >= limits.tiny)
        )
        if (
            abs(threshold) >= limits.tiny
            and relative_error < 0.5
            and np.isfinite(margin)
            and np.all(zero_terms | normal_terms)
        ):
            if change <= np.nextafter(threshold - margin, -np.inf):
                return True
            if change > np.nextafter(threshold + margin, np.inf):
                return False

    twice_change = Fraction()
    for before, after in zip(values, trial_values, strict=True):
        if abs(before) != abs(after):
            previous, current = Fraction(float(before)), Fraction(float(after))
            twice_change += (current - previous) * (current + previous)
    return twice_change <= 2 * Fraction(coefficient) * Fraction(step_size) * Fraction(slope)


def _validate_bounded_step(
    step,
    step_lower,
    step_upper,
    *,
    point,
    free,
    matrix,
    augmented,
    target,
    gradient,
    damping,
    qp_tolerance,
):
    """Проверить допустимость и исходные ККТ/убывание одного шага подзадачи.

    Вернуть направление, четыре показателя проверки и признак принятия.
    При недопустимом шаге первые два результата равны None. Метки активных
    ограничений сюда не передаются: проверяется сам численный кандидат.
    """
    if not np.isfinite(step).all() or np.any(step < step_lower) or np.any(step > step_upper):
        return None, None, False
    direction = np.zeros_like(point)
    direction[free] = step
    qp_gradient = augmented.T @ (augmented @ step - target)
    defect = qp_gradient.copy()
    at_lower, at_upper = step == step_lower, step == step_upper
    defect[at_lower] = np.minimum(defect[at_lower], 0.0)
    defect[at_upper] = np.maximum(defect[at_upper], 0.0)
    qp_optimality = float(np.linalg.norm(defect, np.inf))
    rounding_factor = (sum(augmented.shape) + 3) * np.finfo(float).eps
    rounding_factor /= 1.0 - rounding_factor
    product_scale = np.abs(augmented).T @ (np.abs(augmented) @ np.abs(step) + np.abs(target))
    qp_error_bound = qp_tolerance + rounding_factor * np.linalg.norm(product_scale, np.inf)
    directional_derivative = float(gradient @ direction)
    mapped = matrix @ direction
    step_curvature = float(mapped @ mapped + damping * (direction @ direction))
    vi_error = qp_error_bound * np.sum(np.abs(step)) + rounding_factor * (
        np.sum(np.abs(gradient * direction)) + step_curvature
    )
    accepted = not (
        not np.isfinite(
            [qp_optimality, qp_error_bound, directional_derivative, step_curvature, vi_error]
        ).all()
        or qp_optimality > qp_error_bound
        or directional_derivative >= 0
        or directional_derivative + step_curvature > vi_error
    )
    diagnostics = qp_optimality, qp_error_bound, directional_derivative, step_curvature
    return direction, diagnostics, accepted


def _coordinate_blocks(blocks, size):
    """Validate an ordered partition of the flattened domain."""
    groups = []
    try:
        for block in blocks:
            coordinates = []
            for coordinate in block:
                if isinstance(coordinate, (bool, np.bool_)):
                    raise TypeError
                coordinates.append(index(coordinate))
            if not coordinates:
                raise ValueError("Coordinate blocks must be nonempty")
            groups.append(coordinates)
    except TypeError as error:
        raise ValueError("Coordinate blocks must contain integer indices") from error
    if sorted(coordinate for block in groups for coordinate in block) != list(range(size)):
        raise ValueError("Coordinate blocks must partition the residual domain")
    return tuple(np.asarray(block, dtype=np.intp) for block in groups)


def solve_damped_gauss_newton(
    residual, initial, *, bounds=None, options=None, callback=None, blocks=None
):
    r"""Минимизировать половину квадрата нормы невязки с границами.

    Parameters
    ----------
    residual : MapCapabilities
        Отображение невязки с predict и Jacobian либо JVP между ArraySpace.
        Явно объявленный Jacobian используется вместо отдельных JVP.
        Вес и нормировка должны входить в невязку и её производную.
    initial : array_like
        Конечная допустимая точка формы residual.domain.shape.
    bounds : sequence of pairs or None, optional
        Границы координат в порядке C. Равные границы фиксируют координату.
    options : Mapping or None, optional
        gtol (1e-8) — допуск отображения проекционного градиента;
        maxiter (200) — предел принятых шагов; armijo_coefficient (1e-4)
        принадлежит (0, 0.5); backtrack_factor (0.5) принадлежит (0, 1);
        max_backtracks (30) — предел уменьшений длины шага;
        qp_tolerance (1e-12) — абсолютный допуск KKT подзадачи;
        qp_maxiter (None) — предел итераций BVLS, None задаёт выбор SciPy.
        damping_rule ("objective") задаёт сдвиг J; "projected-gradient"
        задаёт min(J, optimality). Функционал J при этом не меняется.
        gtol допускает ноль; неизвестные настройки отклоняются.
    callback : callable or None, optional
        callback(result) вызывается в начальной и каждой принятой точке.
        Получает независимый OptimizeResult; StopIteration останавливает метод.
    blocks : sequence of sequences of int or None, optional
        Упорядоченное разбиение координат в порядке C. При None шаг включает
        все свободные координаты. С разбиением метод циклически делает по одному
        шагу Гаусса — Ньютона на блок, пропуская блоки, уже удовлетворяющие gtol.
        Поиск Армихо использует полную невязку, критерий остановки — полный
        проекционный градиент в текущей точке.

    Returns
    -------
    result : scipy.optimize.OptimizeResult
        x и градиент jac — плоские массивы в порядке C; fun — J,
        residual — вектор невязки, optimality — бесконечная норма
        отображения проекционного градиента. nit считает принятые шаги,
        nfev — прогнозы, njev — сборки якобиана, njvp — отдельные вызовы JVP.
        При объявленном Jacobian отдельные вызовы JVP не выполняются.
        step_size и damping относятся к последней подзадаче;
        damping_rule содержит выбранное правило сдвига.
        step_acceptance — None до первого шага, 'armijo' либо
        'stationary_trial'; step_acceptance_reason поясняет последний переход.
        status: 1 — нулевая невязка; 2 — стационарность; 0 — maxiter;
        -1 — не подтверждён шаг подзадачи; -2 — не выполнено Армихо;
        -3 — численный застой; 99 — остановка callback.
        success истинен только для status 1 или 2.
        При заданных blocks nit и maxiter относятся к принятым блочным шагам,
        а block_optimality содержит нормы по блокам в одной возвращаемой точке.

    Notes
    -----
    При :math:`J=\frac12\|r\|^2>0` матрица :math:`A=Dr(x)` получается
    объявленной операцией Jacobian либо собирается по столбцам JVP.
    Метод BVLS с плотным QR/SVD решает

    .. math::

        \min_{l-x\le p\le u-x}
        \tfrac12\|Ap+r\|^2+\tfrac\mu2\|p\|^2.

    По умолчанию :math:`\mu=J`; при projected-gradient используется
    :math:`\mu=\min(J,\operatorname{optimality})`. До подзадачи обе величины
    положительны. Для её точного ненулевого решения вариационное неравенство
    даёт :math:`\nabla J^Tp\le-\|Ap\|^2-\mu\|p\|^2<0`.
    Затем длина шага выбирается по условию Армихо для J, начиная с единицы.
    Если Армихо не подтверждено, но вычисленные стоимости близки в пределах
    оценки округления внешнего 0.5*r.T@r, допустимая пробная точка отдельно
    проверяется по исходному gtol. Только при выполнении и проекционного,
    и свободного градиентных допусков, а также допустимых знаков активного
    градиента в том же допуске она становится терминальной точкой.
    Нестационарный шаг таким правилом не принимается. Это не подтверждение
    Армихо, глобального минимума или точности всего оператора невязки.
    Зависимость проверки убывания от округления обсуждается у Hager–Zhang
    (2005), §4, doi:10.1137/030601880; здесь используется только дополнительная
    проверка исходной стационарности, а не их approximate-Wolfe line search.
    Допуск проверки KKT равен qp_tolerance плюс оценка округления плотных
    произведений; вариационное неравенство проверяется с соответствующей
    ошибкой. Если исходный шаг отклонён, active_mask метода BVLS может
    предложить второй кандидат с точными значениями активных границ.
    Его допустимость, ККТ, убывание и вариационное неравенство проверяются
    заново с теми же допусками; сама маска не удостоверяет решение.
    Уже допустимый проверенный шаг не изменяется. Проекция конечной точки
    устраняет только округление сложения допустимого шага с текущей точкой.
    Постоянный диагональный сдвиг и априорный штраф не добавляются.
    Стационарность не доказывает нулевую невязку или глобальность минимума.
    """
    if not isinstance(residual, MapCapabilities):
        raise TypeError("residual must declare MapCapabilities")
    if not isinstance(residual.domain, ArraySpace) or not isinstance(
        residual.codomain, ArraySpace
    ):
        raise TypeError("residual spaces must be ArraySpace records")
    derivative, matrix_derivative = residual.jvp, residual.jacobian
    if matrix_derivative is None:
        derivative = require_capability(
            derivative, operation="JVP", consumer="damped Gauss-Newton"
        )
    operations = [(residual.predict, "predict")]
    operations += (
        [(matrix_derivative, "jacobian")]
        if matrix_derivative is not None
        else [(derivative, "jvp")]
    )
    for operation, method in operations:
        if not callable(getattr(operation, method, None)):
            raise TypeError(f"Residual {method} operation must provide callable {method}()")
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable or None")
    settings = dict(
        gtol=1e-8,
        maxiter=200,
        armijo_coefficient=1e-4,
        backtrack_factor=0.5,
        max_backtracks=30,
        qp_tolerance=1e-12,
        qp_maxiter=None,
        damping_rule="objective",
    )
    supplied = dict(options or {})
    if set(supplied) - set(settings):
        raise ValueError(
            f"Unknown damped Gauss-Newton options: {sorted(set(supplied)-set(settings))}"
        )
    settings.update(supplied)
    if settings["damping_rule"] not in ("objective", "projected-gradient"):
        raise ValueError("damping_rule must be 'objective' or 'projected-gradient'")
    for name in ("gtol", "armijo_coefficient", "backtrack_factor", "qp_tolerance"):
        settings[name] = real_scalar(settings[name], name=name)
    if settings["gtol"] < 0 or settings["qp_tolerance"] <= 0:
        raise ValueError("gtol must be nonnegative and qp_tolerance positive")
    if not 0 < settings["armijo_coefficient"] < 0.5 or not 0 < settings["backtrack_factor"] < 1:
        raise ValueError("armijo_coefficient must lie in (0, .5), backtrack_factor in (0, 1)")
    for name in ("maxiter", "max_backtracks", "qp_maxiter"):
        if name == "qp_maxiter" and settings[name] is None:
            continue
        try:
            count = index(settings[name])
        except TypeError as error:
            raise ValueError(f"{name} must be an integer") from error
        if isinstance(settings[name], (bool, np.bool_)) or count < (
            1 if name == "qp_maxiter" else 0
        ):
            raise ValueError(f"Invalid iteration count: {name}")
        settings[name] = count

    domain, codomain = residual.domain, residual.codomain
    x = np.array(domain.array(initial, copy=True), dtype=float).ravel()
    pairs = box_bounds(bounds, x.size)
    lower = np.array([-np.inf if a is None else a for a, _ in pairs])
    upper = np.array([np.inf if b is None else b for _, b in pairs])
    if np.any(x < lower) or np.any(x > upper):
        raise ValueError("initial must satisfy the coefficient bounds")
    movable = lower < upper
    coordinate_blocks = None if blocks is None else _coordinate_blocks(blocks, x.size)
    next_block = 0
    nfev = njev = njvp = 0
    step_size = damping = 0.0
    qp_optimality = qp_error_bound = directional_derivative = step_curvature = None
    step_acceptance = step_acceptance_reason = None
    next_linearization = None

    def evaluate(point):
        nonlocal nfev
        nfev += 1
        values = residual.predict.predict(domain.array(point.reshape(domain.shape), copy=True))
        values = np.asarray(
            codomain.array(values, name="residual", copy=True), dtype=float
        ).ravel()
        value = real_scalar(0.5 * (values @ values), name="Least-squares objective")
        return values, value

    def linearize(point, values):
        nonlocal njev, njvp
        njev += 1
        if matrix_derivative is not None:
            at = domain.array(point.reshape(domain.shape), copy=True)
            matrix = _jacobian_matrix(
                matrix_derivative.jacobian(at), domain, codomain, dtype=float, copy=True
            )
            return matrix, matrix.T @ values
        columns = []
        for j in range(domain.size):
            direction = np.zeros(domain.size)
            direction[j] = 1.0
            value = derivative.jvp(
                domain.array(point.reshape(domain.shape), copy=True),
                domain.array(direction.reshape(domain.shape), copy=True),
            )
            columns.append(
                np.asarray(
                    codomain.array(value, name="residual JVP", copy=True), dtype=float
                ).ravel()
            )
            njvp += 1
        matrix = np.column_stack(columns)
        return matrix, matrix.T @ values

    def result(status, message):
        outcome = OptimizeResult(
            x=x.copy(),
            fun=fun,
            jac=gradient.copy(),
            residual=r.copy(),
            optimality=optimality,
            nit=iteration,
            nfev=nfev,
            njev=njev,
            njvp=njvp,
            success=status in (1, 2),
            status=status,
            message=message,
            step_size=step_size,
            damping=damping,
            damping_rule=settings["damping_rule"],
            qp_optimality=qp_optimality,
            qp_error_bound=qp_error_bound,
            directional_derivative=directional_derivative,
            step_curvature=step_curvature,
            step_acceptance=step_acceptance,
            step_acceptance_reason=step_acceptance_reason,
        )
        if coordinate_blocks is not None:
            outcome.block_optimality = block_optimality
        return outcome

    r, fun = evaluate(x)
    for iteration in range(settings["maxiter"] + 1):
        if np.all(r == 0):
            gradient = np.zeros_like(x)
        elif next_linearization is not None:
            matrix, gradient = next_linearization
            next_linearization = None
        else:
            matrix, gradient = linearize(x, r)
        projected = np.where(
            gradient > 0, np.minimum(gradient, x - lower), np.maximum(gradient, x - upper)
        )
        optimality = float(np.linalg.norm(projected, np.inf))
        if coordinate_blocks is not None:
            block_optimality = tuple(
                float(np.linalg.norm(projected[block], np.inf)) for block in coordinate_blocks
            )
        if callback is not None:
            try:
                callback(result(0, "Current accepted point"))
            except StopIteration:
                return result(99, "Stopped by callback")
        if np.all(r == 0):
            return result(1, "Zero residual")
        if optimality <= settings["gtol"]:
            if step_acceptance == "stationary_trial":
                return result(
                    2,
                    "Trial satisfies original projected/free gradient tolerance; "
                    "Armijo not certified within the outer dot-product roundoff envelope",
                )
            return result(2, "Projected-gradient stationarity; residual may be nonzero")
        if iteration == settings["maxiter"]:
            return result(0, "Maximum number of iterations reached")
        if fun == 0:
            return result(-3, "Positive residual cost underflowed; rescale the residual")

        free = movable
        if coordinate_blocks is not None:
            for _ in coordinate_blocks:
                active_block = next_block
                next_block = (next_block + 1) % len(coordinate_blocks)
                if block_optimality[active_block] > settings["gtol"]:
                    block = coordinate_blocks[active_block]
                    free = np.zeros_like(movable)
                    free[block] = movable[block]
                    break
            else:
                return result(-3, "No coordinate block has a finite descent certificate")

        step_size = 0.0
        qp_optimality = qp_error_bound = directional_derivative = step_curvature = None
        damping = fun if settings["damping_rule"] == "objective" else min(fun, optimality)
        augmented = np.vstack((matrix[:, free], np.sqrt(damping) * np.eye(np.count_nonzero(free))))
        target = np.r_[-r, np.zeros(np.count_nonzero(free))]
        step_lower, step_upper = lower[free] - x[free], upper[free] - x[free]
        qp = lsq_linear(
            augmented,
            target,
            bounds=(step_lower, step_upper),
            method="bvls",
            lsq_solver="exact",
            tol=settings["qp_tolerance"],
            max_iter=settings["qp_maxiter"],
        )
        step = qp.x
        if not qp.success:
            return result(
                -1,
                "The bounded least-squares subproblem did not produce a feasible converged step",
            )
        checks = dict(
            point=x,
            free=free,
            matrix=matrix,
            augmented=augmented,
            target=target,
            gradient=gradient,
            damping=damping,
            qp_tolerance=settings["qp_tolerance"],
        )
        direction, diagnostics, accepted = _validate_bounded_step(
            step, step_lower, step_upper, **checks
        )
        if not accepted and np.isfinite(step).all():
            active = np.asarray(qp.get("active_mask", ()))
            if (
                active.shape == step.shape
                and active.dtype.kind in "iuf"
                and np.isfinite(active).all()
                and np.isin(active, (-1, 0, 1)).all()
                and np.any(active != 0)
                and np.isfinite(step_lower[active == -1]).all()
                and np.isfinite(step_upper[active == 1]).all()
            ):
                proposal = step.copy()
                proposal[active == -1] = step_lower[active == -1]
                proposal[active == 1] = step_upper[active == 1]
                checked_direction, checked_diagnostics, checked = _validate_bounded_step(
                    proposal, step_lower, step_upper, **checks
                )
                if checked:
                    step = proposal
                    direction, diagnostics, accepted = checked_direction, checked_diagnostics, True
        if direction is None:
            return result(
                -1,
                "The bounded least-squares subproblem did not produce a feasible converged step",
            )
        qp_optimality, qp_error_bound, directional_derivative, step_curvature = diagnostics
        if not accepted:
            return result(
                -1, "The bounded least-squares step failed the optimality or descent check"
            )

        endpoint = x + direction
        if not np.isfinite(endpoint).all():
            return result(
                -3, "The next point is not representable; rescale the parameter coordinates"
            )
        feasibility_error = np.maximum(lower - endpoint, endpoint - upper)
        addition_error = (
            np.spacing(np.abs(x)) + np.spacing(np.abs(direction)) + np.spacing(np.abs(endpoint))
        )
        if np.any(feasibility_error > addition_error):
            return result(-1, "The bounded step did not produce a numerically feasible endpoint")
        # The subproblem is constrained; only addition roundoff is removed here.
        endpoint = np.clip(endpoint, lower, upper)
        step_size = 1.0
        for backtrack in range(settings["max_backtracks"] + 1):
            trial = (
                endpoint if step_size == 1.0 else np.clip(x + step_size * direction, lower, upper)
            )
            if np.array_equal(trial, x):
                return result(
                    -3, "The descent step is no longer representable at the current point"
                )
            if gradient @ (trial - x) < 0:
                trial_r, trial_fun = evaluate(trial)
                if _armijo_decrease(
                    r, trial_r, settings["armijo_coefficient"], step_size, directional_derivative
                ):
                    x, r, fun = trial, trial_r, trial_fun
                    step_acceptance = "armijo"
                    step_acceptance_reason = "Armijo sufficient decrease"
                    break
                current_error = _squared_norm_roundoff(r, fun)
                trial_error = _squared_norm_roundoff(trial_r, trial_fun)
                if current_error is not None and trial_error is not None:
                    with np.errstate(over="ignore"):
                        envelope = np.nextafter(current_error + trial_error, np.inf)
                        upper_cost = np.nextafter(fun + envelope, np.inf)
                    if (
                        np.isfinite(upper_cost)
                        and trial_fun <= upper_cost
                        and np.isfinite(trial).all()
                        and np.all(trial >= lower)
                        and np.all(trial <= upper)
                    ):
                        trial_matrix, trial_gradient = linearize(trial, trial_r)
                        trial_projected = np.where(
                            trial_gradient > 0,
                            np.minimum(trial_gradient, trial - lower),
                            np.maximum(trial_gradient, trial - upper),
                        )
                        interior = (trial > lower) & (trial < upper)
                        trial_lower = (trial == lower) & movable
                        trial_upper = (trial == upper) & movable
                        if (
                            np.isfinite(trial_gradient).all()
                            and np.max(np.abs(trial_projected)) <= settings["gtol"]
                            and np.max(np.abs(trial_gradient[interior]), initial=0.0)
                            <= settings["gtol"]
                            and np.min(trial_gradient[trial_lower], initial=0.0)
                            >= -settings["gtol"]
                            and np.max(trial_gradient[trial_upper], initial=0.0)
                            <= settings["gtol"]
                        ):
                            x, r, fun = trial, trial_r, trial_fun
                            next_linearization = trial_matrix, trial_gradient
                            step_acceptance = "stationary_trial"
                            step_acceptance_reason = (
                                "Original projected/free KKT tolerance at feasible trial; "
                                "Armijo not certified"
                            )
                            break
            if backtrack == settings["max_backtracks"]:
                return result(-2, "Armijo backtracking exhausted")
            step_size *= settings["backtrack_factor"]
