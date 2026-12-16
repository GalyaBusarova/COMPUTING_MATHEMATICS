"""Стационарная теплопроводность: задача 16 и модель комнаты с окном.

Массивы температур имеют индексы [y, x]. Параметр n — число интервалов
по каждой оси; узлов на один больше. Все методы останавливаются при
одном условии: максимальная абсолютная невязка |b - A @ x| не больше tol.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

# Графики сохраняются в файлы; графический интерфейс не нужен.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/heat_equation_mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import scipy
from scipy import sparse
from scipy.signal import lfilter
from scipy.sparse.linalg import spsolve, spsolve_triangular


METHOD_NAMES = {
    "Jacobi": "Якоби",
    "GS": "Гаусс–Зейдель",
    "SOR": "SOR",
    "SD": "Наискорейший спуск",
    "CG": "CG",
    "BiCGStab": "BiCGStab",
}
DEFAULT_SIDES = (1.0, 3.0, 4.0, 2.0)  # Слева, справа, снизу, сверху.
GRID_INTERVALS = (16, 32, 64, 128)
ROBIN_INTERVALS = (8, 16, 32, 64)
ROOM_INTERVALS = 40

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": plt.cycler(color=[
        "#147d92", "#db7437", "#6957a5", "#77923e", "#254969", "#be4c70",
    ]),
})


def validate_grid(n):
    """Для разностной схемы нужны хотя бы два интервала."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer >= 2")


def dirichlet_system(n, sides=DEFAULT_SIDES):
    """Собрать A и b для уравнения −Δu = 0 с заданной температурой сторон."""
    validate_grid(n)
    if np.shape(sides) != (4,) or not np.all(np.isfinite(sides)):
        raise ValueError("sides must contain four finite temperatures in L,R,B,T order")

    interior_size = n - 1
    ones = np.ones(interior_size)
    # Три диагонали: левый сосед, сам узел, правый сосед.
    laplacian_1d = sparse.diags(
        [-ones[:-1], 2 * ones, -ones[:-1]], [-1, 0, 1], format="csr",
    )
    # Сумма операторов по x и y даёт пятиточечную схему с диагональю 4.
    matrix = sparse.kronsum(laplacian_1d, laplacian_1d, format="csr")
    rhs = np.zeros((interior_size, interior_size))
    left, right, bottom, top = sides
    # Известные температуры границы переносим в правую часть.
    rhs[:, 0] += left
    rhs[:, -1] += right
    rhs[0, :] += bottom
    rhs[-1, :] += top
    # Разворачиваем сетку в вектор, строка за строкой.
    return matrix, rhs.ravel()


def full_field(v, n, sides=DEFAULT_SIDES):
    """Дополнить внутренние температуры значениями на границе."""
    left, right, bottom, top = sides
    temperature = np.zeros((n + 1, n + 1))
    temperature[1:-1, 1:-1] = np.asarray(v).reshape(n - 1, n - 1)
    temperature[:, 0] = left
    temperature[:, -1] = right
    temperature[0, :] = bottom
    temperature[-1, :] = top

    # Углы усредняем только для рисунка: в расчёт внутренних узлов они не входят.
    temperature[0, 0] = (left + bottom) / 2
    temperature[0, -1] = (right + bottom) / 2
    temperature[-1, 0] = (left + top) / 2
    temperature[-1, -1] = (right + top) / 2
    return temperature


def _validate_solver_inputs(a, b, method, tol, omega, maxiter, n):
    """Проверить систему и ограничения выбранного метода."""
    if (
        not np.isfinite(tol) or tol <= 0
        or not isinstance(maxiter, (int, np.integer)) or maxiter < 1
    ):
        raise ValueError("tol must be finite and positive; maxiter must be a positive integer")
    if b.ndim != 1 or b.size == 0 or a.shape != (b.size, b.size):
        raise ValueError("a must be square and match a nonempty one-dimensional b")
    if not np.all(np.isfinite(a.data)) or not np.all(np.isfinite(b)):
        raise ValueError("a and b must be finite")
    if method not in METHOD_NAMES:
        raise ValueError(f"Unknown method: {method}")
    if method == "SOR" and not 0 < omega < 2:
        raise ValueError("SOR requires 0 < omega < 2")
    # Ненулевые элементы разности A − Aᵀ означают нарушение симметрии.
    if method in {"SD", "CG"} and (a - a.T).nnz:
        raise ValueError(f"{method} requires a symmetric positive definite matrix")
    if n is not None and method in {"GS", "SOR"}:
        expected, _ = dirichlet_system(n)
        if a.shape != expected.shape or (a - expected).nnz:
            raise ValueError("n enables only the standard square Dirichlet stencil")


def _sor_grid_step(x, b, n, omega):
    """Один проход SOR по квадратной сетке: слева направо, снизу вверх."""
    interior_size = n - 1
    old = x.reshape(interior_size, interior_size)
    new = np.empty_like(old)
    rhs = b.reshape(interior_size, interior_size)

    for row_index in range(interior_size):
        row = (1 - omega) * old[row_index] + omega / 4 * rhs[row_index]
        # Снизу уже есть новые значения, сверху и справа — ещё старые.
        if row_index > 0:
            row += omega / 4 * new[row_index - 1]
        if row_index + 1 < interior_size:
            row += omega / 4 * old[row_index + 1]
        row[:-1] += omega / 4 * old[row_index, 1:]
        # lfilter быстро выполняет проход: new[i] = row[i] + omega/4 * new[i-1].
        new[row_index] = lfilter([1.0], [1.0, -omega / 4], row)
    return new.ravel()


def solve(a, b, method, tol=1e-10, omega=1.0, maxiter=100000, n=None, callback=None):
    """Решить Ax = b; вернуть решение, историю невязки и время в секундах.

    Начальное приближение — ноль. Параметр n включает быстрый проход GS/SOR
    для стандартной квадратной сетки Дирихле. SD и CG требуют симметричную
    положительно определённую матрицу.
    callback(iteration, x, residual) получает копии, включая нулевую итерацию.
    """
    a = sparse.csr_matrix(a, dtype=float)
    b = np.asarray(b, dtype=float)
    _validate_solver_inputs(a, b, method, tol, omega, maxiter, n)
    if method == "GS":
        omega = 1.0

    def residual_norm(residual):
        return float(np.linalg.norm(residual, np.inf))

    def checked_divisor(value, name, positive=False):
        if not np.isfinite(value) or value == 0 or (positive and value < 0):
            raise RuntimeError(f"{method} breakdown: {name}={value}; SPD required for SD/CG")
        return value

    x = np.zeros_like(b)
    history = [residual_norm(b)]
    if callback is not None:
        callback(0, x.copy(), b.copy())
    start = perf_counter()
    if history[0] <= tol:
        return x, np.array(history), perf_counter() - start

    diagonal = a.diagonal()
    if method in {"Jacobi", "GS", "SOR"} and np.any(diagonal == 0):
        raise ValueError("stationary iteration requires a nonzero diagonal")
    if method in {"SOR", "GS"} and n is None:
        # Делим A на диагональ и части строго ниже и выше неё.
        lower = sparse.tril(a, -1, format="csr")
        upper = sparse.triu(a, 1, format="csr")
        # SOR: (D + ωL)x_new = ωb + ((1 − ω)D − ωU)x_old.
        triangular = sparse.diags(diagonal) + omega * lower
        remainder = (1 - omega) * sparse.diags(diagonal) - omega * upper

    # Начальные невязка и направление для CG и BiCGStab.
    residual = b.copy()
    direction = b.copy()
    # В BiCGStab эта опорная невязка остаётся неизменной.
    shadow_residual = residual.copy()
    previous_rho = alpha = stabilization = 1.0
    matrix_direction = np.zeros_like(b)

    for iteration in range(1, maxiter + 1):
        if method == "Jacobi":
            # Все поправки Якоби считаются по одному старому приближению.
            x += (b - a @ x) / diagonal

        elif method in {"SOR", "GS"}:
            if n is None:
                x = spsolve_triangular(
                    triangular, omega * b + remainder @ x, lower=True,
                )
            else:
                x = _sor_grid_step(x, b, n, omega)

        elif method == "SD":
            residual = b - a @ x
            matrix_residual = a @ residual
            # Шаг спуска минимизирует энергию вдоль невязки; @ — скалярное произведение.
            step = (residual @ residual) / checked_divisor(
                residual @ matrix_residual, "r.Ar", positive=True,
            )
            x += step * residual

        elif method == "CG":
            matrix_direction = a @ direction
            residual_squared = residual @ residual
            # В CG выбираем лучший шаг вдоль текущего направления.
            alpha = residual_squared / checked_divisor(
                direction @ matrix_direction, "p.Ap", positive=True,
            )
            x += alpha * direction
            next_residual = residual - alpha * matrix_direction
            beta = (next_residual @ next_residual) / residual_squared
            # Добавляем старое направление, чтобы сохранить A-сопряжённость.
            direction = next_residual + beta * direction
            residual = next_residual

        elif method == "BiCGStab":
            rho = checked_divisor(shadow_residual @ residual, "shadow.r")
            if iteration == 1:
                direction = residual.copy()
            else:
                beta = (rho / previous_rho) * (
                    alpha / checked_divisor(stabilization, "omega")
                )
                direction = residual + beta * (direction - stabilization * matrix_direction)
            matrix_direction = a @ direction
            alpha = rho / checked_divisor(shadow_residual @ matrix_direction, "shadow.v")
            half_residual = residual - alpha * matrix_direction
            half_solution = x + alpha * direction

            # Иногда уже полушаг даёт нужную точность — второй шаг тогда лишний.
            if residual_norm(b - a @ half_solution) <= tol:
                x = half_solution
            else:
                matrix_half_residual = a @ half_residual
                # Второй шаг BiCGStab минимизирует 2-норму невязки после полушага.
                stabilization = checked_divisor(
                    (matrix_half_residual @ half_residual) / checked_divisor(
                        matrix_half_residual @ matrix_half_residual, "t.t",
                    ),
                    "omega",
                )
                x = half_solution + stabilization * half_residual
                residual = half_residual - stabilization * matrix_half_residual
                previous_rho = rho

        # Пересчитываем невязку напрямую: рекуррентная может накопить округления.
        true_residual = b - a @ x
        error_norm = residual_norm(true_residual)
        history.append(error_norm)
        if callback is not None:
            callback(iteration, x.copy(), true_residual.copy())
        if not np.isfinite(error_norm):
            raise RuntimeError(f"{method} produced a nonfinite residual")
        if error_norm <= tol:
            return x, np.array(history), perf_counter() - start

    raise RuntimeError(f"{method} exceeded {maxiter} iterations; r={history[-1]}")


def exact_square(x, y, sides=DEFAULT_SIDES, terms=1200):
    """Точное решение внутри единичного квадрата в виде ряда Фурье."""
    x, y = np.broadcast_arrays(x, y)
    temperature = np.zeros_like(x, dtype=float)
    left, right, bottom, top = sides
    # Для постоянной температуры стороны в ряде остаются только нечётные гармоники.
    for harmonic in range(1, 2 * terms, 2):
        wave_number = np.pi * harmonic

        def sinh_ratio(coordinate):
            # sinh(k*t) / sinh(k) в форме, которая не переполняется при большом k.
            return (
                np.exp(wave_number * (coordinate - 1))
                * (-np.expm1(-2 * wave_number * coordinate))
                / (-np.expm1(-2 * wave_number))
            )

        temperature += 4 / wave_number * (
            np.sin(wave_number * y)
            * (left * sinh_ratio(1 - x) + right * sinh_ratio(x))
            + np.sin(wave_number * x)
            * (bottom * sinh_ratio(1 - y) + top * sinh_ratio(y))
        )
    return temperature


def robin_fv(
    n, source, ambient, alpha=1.0, conductivity=1.0, length=1.0, dirichlet=None,
):
    """Собрать баланс тепла методом конечных объёмов с условием Робина.

    source — мощность источника в Вт/м³; глубина области равна 1 м.
    ambient задаёт температуры среды по сторонам L, R, B, T.
    dirichlet — пара (маска узлов, заданные температуры), например для окна.
    Возвращает A, b для свободных узлов и данные для восстановления поля.
    """
    validate_grid(n)
    coefficients = [alpha, conductivity, length]
    if not np.all(np.isfinite(coefficients)) or min(coefficients) <= 0:
        raise ValueError("n>=2 and positive physical coefficients are required")

    node_count = n + 1
    shape = (node_count, node_count)
    spacing = length / n
    # На стороне объём ячейки вдвое меньше, в углу — вчетверо.
    weights = np.ones(node_count)
    weights[[0, -1]] = 0.5
    # outer перемножает веса по x и y для каждой ячейки.
    volumes = spacing * spacing * np.outer(weights, weights)
    # Источник можно задать одним числом или массивом значений на сетке.
    source_field = np.broadcast_to(source, shape)
    if not np.all(np.isfinite(source_field)):
        raise ValueError("source must be finite")

    count = node_count ** 2
    fixed = np.zeros(count, dtype=bool)
    values = np.zeros(count)
    if dirichlet is not None:
        mask, temperatures = dirichlet
        if np.shape(mask) != shape or np.asarray(mask).dtype != bool:
            raise ValueError("Dirichlet mask must be a boolean grid of shape (n+1,n+1)")
        fixed = np.asarray(mask).ravel().copy()
        values[fixed] = np.broadcast_to(temperatures, shape).ravel()[fixed]
        if not np.all(np.isfinite(values)) or np.all(fixed):
            raise ValueError("Dirichlet values must be finite and at least one node must be free")

    rows, columns, entries = [], [], []
    diagonal = np.zeros(shape)
    rhs = (source_field * volumes).ravel().copy()

    def add_edge(row, column, neighbor_row, neighbor_column, conductance):
        # Переводим пару индексов сетки в номер неизвестной в системе.
        first = row * node_count + column
        second = neighbor_row * node_count + neighbor_column
        # Один поток входит в баланс двух соседних ячеек с разными знаками.
        rows.extend((first, second))
        columns.extend((second, first))
        entries.extend((-conductance, -conductance))
        diagonal[row, column] += conductance
        diagonal[neighbor_row, neighbor_column] += conductance

    for row in range(node_count):
        for column in range(node_count):
            if column < n:
                add_edge(row, column, row, column + 1, conductivity * weights[row])
            if row < n:
                add_edge(row, column, row + 1, column, conductivity * weights[column])

    boundary = {}
    indices = np.arange(count).reshape(shape)
    side_indices = (indices[:, 0], indices[:, -1], indices[0], indices[-1])
    for side, ids in zip("LRBT", side_indices):
        # Теплоотдача через участок границы: коэффициент × площадь.
        conductance = alpha * spacing * weights
        # На окне температура задана; дополнительную теплоотдачу там не считаем.
        conductance = np.where(fixed[ids], 0.0, conductance)
        ambient_temperature = np.broadcast_to(ambient[side], (node_count,)).copy()
        if not np.all(np.isfinite(ambient_temperature)):
            raise ValueError("ambient temperatures must be finite")
        diagonal.ravel()[ids] += conductance
        rhs[ids] += conductance * ambient_temperature
        boundary[side] = (ids, conductance, ambient_temperature)

    rows.extend(range(count))
    columns.extend(range(count))
    entries.extend(diagonal.ravel())
    matrix = sparse.csr_matrix((entries, (rows, columns)), shape=(count, count))

    # Известные температуры переносим вправо; неизвестными остаются свободные узлы.
    free = ~fixed
    reduced_rhs = rhs[free] - (matrix @ values)[free]
    metadata = dict(
        a=matrix, b=rhs, fixed=fixed, free=free, values=values,
        boundary=boundary, volumes=volumes, source=source_field, n=n,
    )
    # Убираем строки и столбцы узлов с уже известной температурой.
    return matrix[free][:, free].tocsr(), reduced_rhs, metadata


def reconstruct(v, meta):
    """Вернуть свободные и заданные температуры на общую сетку."""
    temperature = meta["values"].copy()
    temperature[meta["free"]] = v
    return temperature.reshape(meta["n"] + 1, meta["n"] + 1)


def heat_balance(u, meta):
    """Сравнить мощность источника с оттоком через стены и окно, в ваттах."""
    temperature = u.ravel()
    fluxes = {
        side: float(np.sum(conductance * (temperature[ids] - ambient)))
        for side, (ids, conductance, ambient) in meta["boundary"].items()
    }
    residual = meta["b"] - meta["a"] @ temperature
    # Невязка на узлах с заданной температурой — отток через окно.
    window_flux = float(np.sum(residual[meta["fixed"]]))
    supplied = float(np.sum(meta["source"] * meta["volumes"]))
    outward = sum(fluxes.values()) + window_flux
    return dict(
        source_W=supplied,
        robin_flux_W=fluxes,
        dirichlet_reaction_W=window_flux,
        outward_W=outward,
        imbalance_W=outward - supplied,
        free_residual_sum_W=float(np.sum(residual[meta["free"]])),
    )


def robin_first_order(n, beta=1.0, order=1):
    """Проверочная задача u = exp(x + y/2) с односторонним условием Робина.

    order выбирает первый или второй порядок производной на границе.
    В углах складываются условия двух сторон; матрица несимметрична.
    """
    validate_grid(n)
    if order not in (1, 2) or not np.isfinite(beta) or beta <= 0:
        raise ValueError("order must be 1 or 2 and beta finite and positive")

    spacing = 1 / n
    node_count = n + 1
    # mgrid строит координаты всех узлов единичного квадрата.
    y, x = np.mgrid[0:node_count, 0:node_count] / n
    exact = np.exp(x + 0.5 * y)
    matrix = sparse.lil_matrix((node_count ** 2, node_count ** 2))
    rhs = np.zeros(node_count ** 2)

    for row in range(node_count):
        for column in range(node_count):
            node = row * node_count + column
            # Для каждой стороны: сосед внутри области и коэффициент ∂u/∂n / u.
            faces = []
            if column == 0:
                faces.append((node + 1, -1.0))
            if column == n:
                faces.append((node - 1, 1.0))
            if row == 0:
                faces.append((node + node_count, -0.5))
            if row == n:
                faces.append((node - node_count, 0.5))

            if faces:
                for neighbor, derivative in faces:
                    if order == 1:
                        matrix[node, node] += 1 / spacing + beta
                        matrix[node, neighbor] -= 1 / spacing
                    else:
                        # Производная наружу: (3u₀ − 4u₁ + u₂) / (2h).
                        second_neighbor = node + 2 * (neighbor - node)
                        matrix[node, node] += 1.5 / spacing + beta
                        matrix[node, neighbor] -= 2 / spacing
                        matrix[node, second_neighbor] += 0.5 / spacing
                    rhs[node] += (derivative + beta) * exact[row, column]
            else:
                matrix[node, node] = 4 / spacing ** 2
                neighbors = (node - 1, node + 1, node - node_count, node + node_count)
                for neighbor in neighbors:
                    matrix[node, neighbor] = -1 / spacing ** 2
                # Для exp(x + y/2) имеем −Δu = −(1 + 1/4)u.
                rhs[node] = -1.25 * exact[row, column]
    return matrix.tocsr(), rhs, exact


def manufactured_robin(n, beta=1.0):
    """Та же проверочная задача, но с консервативной схемой конечных объёмов."""
    validate_grid(n)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")

    y, x = np.mgrid[0:n + 1, 0:n + 1] / n
    exact = np.exp(x + 0.5 * y)
    # Подбираем среду так, чтобы exp(x + y/2) точно выполняло условие Робина.
    ambient = dict(
        L=(1 - 1 / beta) * exact[:, 0],
        R=(1 + 1 / beta) * exact[:, -1],
        B=(1 - 0.5 / beta) * exact[0],
        T=(1 + 0.5 / beta) * exact[-1],
    )
    matrix, rhs, metadata = robin_fv(n, -1.25 * exact, ambient, alpha=beta)
    return matrix, rhs, metadata, exact


def write_csv(path, rows):
    """Сохранить список записей в таблицу с заголовком."""
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(fig, folder, name):
    """Сохранить рисунок для просмотра и для отчёта, затем освободить память."""
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{extension}", dpi=170)
    plt.close(fig)


def diagnostic_callback(a, reference, method, rows):
    """Собирать невязки и энергетическую ошибку после каждой итерации."""
    def record(iteration, x, residual):
        error = x - reference
        rows.append(dict(
            method=method,
            iteration=iteration,
            residual_inf=float(np.linalg.norm(residual, np.inf)),
            residual_l2=float(np.linalg.norm(residual)),
            # Норма √(eᵀAe); max убирает возможный минус из-за округления.
            energy_error=float(np.sqrt(max(0.0, error @ (a @ error)))),
            max_residual_node=int(np.argmax(abs(residual))),
        ))
    return record


def peak_summary(rows):
    """Найти самый сильный рост невязки для каждого метода."""
    summaries = []
    for method in dict.fromkeys(row["method"] for row in rows):
        records = [row for row in rows if row["method"] == method]
        residuals = np.array([row["residual_inf"] for row in records])
        # Отношение соседних невязок: больше единицы — был рост.
        growth = residuals[1:] / residuals[:-1]
        # +1 возвращает индекс шага: у массива отношений нет нулевого шага.
        peak_index = int(np.argmax(growth)) + 1
        current = records[peak_index]
        previous = records[peak_index - 1]
        summaries.append(dict(
            method=method,
            increases=int(np.sum(growth > 1 + 1e-12)),
            largest_growth=float(growth[peak_index - 1]),
            iteration=current["iteration"],
            energy_ratio=current["energy_error"] / previous["energy_error"],
            max_node_changed=current["max_residual_node"] != previous["max_residual_node"],
        ))
    return summaries


def compare_methods(out, plots, matrix, rhs, n, tol, omega):
    """Сравнить шесть итерационных методов с прямым решением."""
    start = perf_counter()
    reference = spsolve(matrix, rhs)
    direct_time = perf_counter() - start
    theory = {
        "Jacobi": np.cos(np.pi / n),
        "GS": np.cos(np.pi / n) ** 2,
        "SOR": omega - 1,
    }
    summary, histories = [], []
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for method in METHOD_NAMES:
        solution, history, elapsed = solve(matrix, rhs, method, tol, omega, n=n)
        # Средний множитель убывания невязки на последних 50 шагах.
        tail = history[-min(51, len(history)):]
        tail_factor = float(np.exp(np.mean(np.diff(np.log(tail)))))
        summary.append(dict(
            method=method, N=n, iterations=len(history) - 1, seconds=elapsed,
            residual_inf=history[-1],
            error_vs_direct_inf=float(np.max(abs(solution - reference))),
            rho_theory=theory.get(method, np.nan), tail_residual_factor=tail_factor,
        ))
        histories.extend(
            dict(method=method, iteration=step, residual_inf=residual)
            for step, residual in enumerate(history)
        )
        ax.semilogy(np.arange(len(history)), history, label=METHOD_NAMES[method])
        print(f"{method}: {len(history) - 1} iterations, r={history[-1]:.3e}", flush=True)

    direct_row = dict(
        method="LU", N=n, iterations=0, seconds=direct_time,
        residual_inf=float(np.max(abs(rhs - matrix @ reference))),
        error_vs_direct_inf=0.0, rho_theory=np.nan, tail_residual_factor=np.nan,
    )
    write_csv(out / "direct_reference.csv", [direct_row])
    write_csv(out / "methods.csv", summary)
    write_csv(out / "residuals.csv", histories)
    ax.axhline(tol, ls="--", c="black", label="Порог остановки")
    ax.set(
        xlabel="Итерация (включая завершающий полушаг BiCGStab)",
        ylabel=r"$\|b-Au\|_\infty$",
        title=f"Задача 16: N={n}, нулевое начальное приближение",
    )
    ax.legend(ncol=2)
    ax.grid(alpha=0.25)
    save_plot(fig, plots, "convergence")


def study_sor_parameter(out, plots, matrix, rhs, n, tol, optimal_omega):
    """Проверить, как параметр релаксации влияет на число итераций SOR."""
    candidates = sorted(set(np.r_[
        np.linspace(0.5, 1.95, 21), optimal_omega,
        optimal_omega - 0.015, optimal_omega + 0.015,
    ]))
    records = []
    for omega in candidates:
        _, history, seconds = solve(matrix, rhs, "SOR", tol, float(omega), n=n)
        records.append(dict(
            omega=omega, iterations=len(history) - 1,
            seconds=seconds, residual_inf=history[-1],
        ))
    write_csv(out / "sor_sweep.csv", records)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([row["omega"] for row in records], [row["iterations"] for row in records], "o-")
    ax.axvline(optimal_omega, c="black", ls="--", label=f"Теория: {optimal_omega:.5f}")
    ax.set(
        xlabel=r"$\omega$ (в условии $\tau$)", ylabel="Число итераций",
        title="Выбор параметра релаксации SOR",
    )
    ax.legend()
    ax.grid(alpha=0.25)
    save_plot(fig, plots, "sor_parameter")
    print("SOR sweep complete", flush=True)


def study_grid_convergence(out, plots):
    """Уточнять сетку и сравнивать решение с рядом Фурье."""
    records = []
    for n in GRID_INTERVALS:
        matrix, rhs = dirichlet_system(n)
        solution = spsolve(matrix, rhs).reshape(n - 1, n - 1)
        y, x = np.mgrid[1:n, 1:n] / n
        error = np.abs(solution - exact_square(x, y))
        # В углах граничные значения разрывны; порядок оцениваем вдали от них.
        core = (x >= 0.125) & (x <= 0.875) & (y >= 0.125) & (y <= 0.875)
        row = dict(
            N=n, h_m=0.1 / n, error_all_inf=error.max(),
            error_rms=np.sqrt(np.mean(error ** 2)), error_core_inf=error[core].max(),
            observed_core_order=np.nan,
            residual_inf=np.max(abs(rhs - matrix @ solution.ravel())),
        )
        if records:
            # При делении шага пополам ошибка порядка p уменьшается в 2ᵖ раз.
            row["observed_core_order"] = np.log2(
                records[-1]["error_core_inf"] / row["error_core_inf"]
            )
        records.append(row)

    # Поле на самой мелкой сетке используем для рисунков и профилей.
    field = full_field(solution, n)
    coordinates = np.linspace(0, 0.1, n + 1)
    np.savez_compressed(
        out / "temperature.npz", u=field, T_C=100 * field,
        x_m=coordinates, y_m=coordinates,
    )
    write_csv(out / "grid_convergence.csv", records)
    fig, ax = plt.subplots(figsize=(7, 4))
    spacings = [row["h_m"] for row in records]
    error_labels = (
        ("error_all_inf", "Максимум: все внутренние узлы"),
        ("error_rms", "Среднеквадратичная: все внутренние узлы"),
        ("error_core_inf", "Максимум: фиксированный внутренний квадрат"),
    )
    for key, label in error_labels:
        ax.loglog(spacings, [row[key] for row in records], "o-", label=label)
    ax.set(
        xlabel="h, м", ylabel="Ошибка безразмерной температуры u",
        title="Сравнение с решением в виде ряда Фурье",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    save_plot(fig, plots, "grid_convergence")
    plot_square_temperature(plots, coordinates, field)


def plot_square_temperature(plots, coordinates, field):
    """Показать температуру сечения и профили вдоль выбранных линий."""
    # Возвращаемся от безразмерной температуры к градусам Цельсия.
    temperature = 100 * field
    fig, ax = plt.subplots(figsize=(6, 5))
    contour = ax.contourf(
        coordinates, coordinates, temperature,
        levels=np.linspace(100, 400, 25), cmap="inferno",
    )
    lines = ax.contour(
        coordinates, coordinates, temperature,
        levels=np.arange(125, 400, 25), colors="white", linewidths=0.55,
    )
    ax.clabel(lines, fontsize=7)
    fig.colorbar(contour, ax=ax, label="T, °C", ticks=np.arange(100, 401, 50))
    ax.set(
        xlabel="x, м", ylabel="y, м",
        title="Задача 16: температура и изотермы", aspect="equal",
    )
    save_plot(fig, plots, "temperature")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    n = len(coordinates) - 1
    for fraction in (0.25, 0.5, 0.75):
        index = round(n * fraction)
        axes[0].plot(coordinates, temperature[index, :], label=f"y={0.1 * fraction:.3f} м")
        axes[1].plot(coordinates, temperature[:, index], label=f"x={0.1 * fraction:.3f} м")
    for ax, coordinate in zip(axes, ("x", "y")):
        ax.set(xlabel=f"{coordinate}, м", ylabel="T, °C")
        ax.legend()
        ax.grid(alpha=0.25)
    save_plot(fig, plots, "profiles")


def study_robin_accuracy(out, plots):
    """Сравнить три аппроксимации условия Робина на известном решении."""
    records = []
    for n in ROBIN_INTERVALS:
        matrix, rhs, exact = robin_first_order(n)
        first_error = np.max(abs(spsolve(matrix, rhs).reshape(exact.shape) - exact))
        matrix, rhs, _ = robin_first_order(n, order=2)
        second_error = np.max(abs(spsolve(matrix, rhs).reshape(exact.shape) - exact))
        matrix, rhs, metadata, exact = manufactured_robin(n)
        balance_error = np.max(abs(reconstruct(spsolve(matrix, rhs), metadata) - exact))
        row = dict(
            N=n, error_first_order=first_error, error_second_order=balance_error,
            error_one_sided_second=second_error,
            p_first=np.nan, p_second=np.nan, p_one_sided=np.nan,
        )
        if records:
            previous = records[-1]
            row["p_first"] = np.log2(previous["error_first_order"] / first_error)
            row["p_second"] = np.log2(previous["error_second_order"] / balance_error)
            row["p_one_sided"] = np.log2(previous["error_one_sided_second"] / second_error)
        records.append(row)
    write_csv(out / "robin_accuracy.csv", records)

    fig, ax = plt.subplots(figsize=(7, 4))
    error_labels = (
        ("error_first_order", "Односторонняя, порядок 1"),
        ("error_one_sided_second", "Односторонняя, порядок 2"),
        ("error_second_order", "Фиктивный узел / баланс"),
    )
    for key, label in error_labels:
        ax.loglog(
            [1 / row["N"] for row in records], [row[key] for row in records], "o-", label=label,
        )
    ax.set(
        xlabel="h", ylabel="Максимальная ошибка по всем узлам",
        title="Условие Робина: проверка на точном решении",
    )
    ax.legend()
    ax.grid(alpha=0.25)
    save_plot(fig, plots, "robin_accuracy")


def validate_robin_coefficients(out):
    """Проверить точность при слабой, средней и сильной теплоотдаче."""
    records = []
    for beta in (0.1, 1.0, 10.0):
        previous_error = None
        for n in ROBIN_INTERVALS:
            matrix, rhs, metadata, exact = manufactured_robin(n, beta)
            numerical = reconstruct(spsolve(matrix, rhs), metadata)
            # Подставляем точное решение в схему и делим невязку на объём ячейки.
            defect = (matrix @ exact.ravel() - rhs).reshape(exact.shape) / metadata["volumes"]
            boundary = np.ones_like(exact, dtype=bool)
            boundary[1:-1, 1:-1] = False
            error = np.max(abs(numerical - exact))
            records.append(dict(
                beta=beta, N=n, error_inf=error,
                order=np.nan if previous_error is None else np.log2(previous_error / error),
                boundary_defect_inf=np.max(abs(defect[boundary])),
                interior_defect_inf=np.max(abs(defect[~boundary])),
            ))
            previous_error = error
    write_csv(out / "robin_validation.csv", records)
    print("Grid and Robin accuracy studies complete", flush=True)


def study_room(out, plots):
    """Рассчитать комнату с источником 200 Вт и холодным окном."""
    n = ROOM_INTERVALS
    y, x = np.mgrid[0:n + 1, 0:n + 1] / n
    source_mask = (x >= 0.7) & (x <= 0.9) & (y >= 0.35) & (y <= 0.65)
    weights = np.ones(n + 1)
    weights[[0, -1]] = 0.5
    # Нормируем источник по объёмам ячеек: суммарная мощность ровно 200 Вт.
    source = source_mask * 200 / np.sum(source_mask * np.outer(weights, weights) / n ** 2)
    window = (x == 0) & (y >= 0.4) & (y <= 0.6)
    matrix, rhs, metadata = robin_fv(
        n, source, dict.fromkeys("LRBT", -10.0), dirichlet=(window, -10.0),
    )
    reference = spsolve(matrix, rhs)
    summary, histories, diagnostics = [], [], []
    fig, ax = plt.subplots(figsize=(7, 4))
    for method in ("CG", "BiCGStab", "SOR"):
        solution, history, elapsed = solve(
            matrix, rhs, method, tol=1e-9, omega=1.8,
            callback=diagnostic_callback(matrix, reference, method, diagnostics),
        )
        summary.append(dict(
            method=method, iterations=len(history) - 1, seconds=elapsed,
            residual_inf=history[-1], error_vs_direct_inf=np.max(abs(solution - reference)),
        ))
        histories.extend(
            dict(method=method, iteration=step, residual_inf=residual)
            for step, residual in enumerate(history)
        )
        ax.semilogy(range(len(history)), history, label=method)
    write_csv(out / "room_methods.csv", summary)
    write_csv(out / "room_residuals.csv", histories)
    write_csv(out / "room_diagnostics.csv", diagnostics)
    write_csv(out / "residual_peaks.csv", peak_summary(diagnostics))
    ax.set(
        xlabel="Итерация (включая завершающий полушаг BiCGStab)",
        ylabel="Абсолютная невязка, Вт", title="Модель с окном и источником",
    )
    ax.legend()
    ax.grid(alpha=0.25)
    save_plot(fig, plots, "room_convergence")
    plot_residual_diagnostics(plots, diagnostics)

    temperature = reconstruct(reference, metadata)
    balance = heat_balance(temperature, metadata)
    balance.update(
        min_temperature_C=float(temperature.min()),
        max_temperature_C=float(temperature.max()),
    )
    (out / "heat_balance.json").write_text(json.dumps(balance, indent=2) + "\n")
    np.savez_compressed(out / "room.npz", T_C=temperature, x_m=x, y_m=y, source_W_m3=source)
    plot_room_temperature(plots, x, y, temperature)
    return balance


def plot_residual_diagnostics(plots, diagnostics):
    """Показать, как меняются невязка и энергетическая ошибка CG и BiCGStab."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for method in ("CG", "BiCGStab"):
        records = [row for row in diagnostics if row["method"] == method]
        steps = [row["iteration"] for row in records]
        for key, style in (("residual_inf", "-"), ("residual_l2", "--")):
            label = r"$\|r\|_\infty$" if key == "residual_inf" else r"$\|r\|_2$"
            axes[0].semilogy(
                steps, [row[key] for row in records], style, label=method + ": " + label,
            )
        axes[1].semilogy(steps, [row["energy_error"] for row in records], label=method)
    axes[0].set(xlabel="Итерация", ylabel="Невязка, Вт", title="Две нормы истинной невязки")
    axes[1].set(
        xlabel="Итерация", ylabel=r"$\|T^k-T_{LU}\|_A$", title="Энергетическая норма ошибки",
    )
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    save_plot(fig, plots, "residual_diagnostics")


def plot_room_temperature(plots, x, y, temperature):
    """Показать поле температуры, положение источника и окна."""
    fig, ax = plt.subplots(figsize=(6, 5))
    contour = ax.contourf(
        x, y, temperature,
        levels=np.linspace(temperature.min(), temperature.max(), 25), cmap="inferno",
    )
    fig.colorbar(contour, ax=ax, label="T, °C")
    ax.add_patch(Rectangle(
        (0.7, 0.35), 0.2, 0.3, fill=False, ec="cyan", ls="--", label="Источник 200 Вт",
    ))
    ax.plot([0, 0], [0.4, 0.6], c="cyan", lw=4, label="Окно: −10 °C", clip_on=False)
    ax.set(
        xlabel="x, м", ylabel="y, м",
        title="Температура: теплоотдача, окно и источник", aspect="equal",
    )
    ax.legend(fontsize=8)
    save_plot(fig, plots, "room_temperature")


def save_settings(out, n, tol, omega):
    """Записать параметры опытов и версии библиотек для воспроизводимости."""
    settings = dict(
        N=n, tolerance=tol, omega_optimal=omega, L_m=0.1,
        T_scale_C=100, sides_LRBT=list(DEFAULT_SIDES),
        room_N=ROOM_INTERVALS, room_k_W_mK=1.0, room_alpha_W_m2K=1.0, room_depth_m=1.0,
        room_tolerance_W=1e-9, room_omega=1.8,
        grid_intervals=list(GRID_INTERVALS), robin_intervals=list(ROBIN_INTERVALS),
        numpy_version=np.__version__, scipy_version=scipy.__version__,
        matplotlib_version=matplotlib.__version__,
    )
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


def run(out, n=32, tol=1e-10):
    """Выполнить все опыты и сохранить таблицы, поля и графики."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plots = out / "plots"
    plots.mkdir(exist_ok=True)

    matrix, rhs = dirichlet_system(n)
    optimal_omega = 2 / (1 + np.sin(np.pi / n))
    compare_methods(out, plots, matrix, rhs, n, tol, optimal_omega)
    study_sor_parameter(out, plots, matrix, rhs, n, tol, optimal_omega)
    study_grid_convergence(out, plots)
    study_robin_accuracy(out, plots)
    validate_robin_coefficients(out)
    balance = study_room(out, plots)
    save_settings(out, n, tol, optimal_omega)
    print(json.dumps(balance, indent=2), flush=True)


def main():
    """Прочитать параметры командной строки и запустить расчёты."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "results",
        help="каталог для таблиц и графиков",
    )
    parser.add_argument(
        "--n", type=int, default=32,
        help="число интервалов для сравнения методов (не меньше 8)",
    )
    parser.add_argument("--tol", type=float, default=1e-10, help="порог абсолютной невязки")
    args = parser.parse_args()
    if args.n < 8 or not np.isfinite(args.tol) or args.tol <= 0:
        parser.error("--n must be >= 8 and --tol finite and positive")
    run(args.out, args.n, args.tol)


if __name__ == "__main__":
    main()
