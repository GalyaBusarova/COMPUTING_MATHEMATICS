"""VI.9.29: прогноз населения США на 2010 год."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .newton import NewtonPolynomial
from .spline import NaturalSpline
from .least_squares import LeastSquaresPolynomial

YEARS = np.arange(1910, 2001, 10)
POPULATION = np.array([92228496, 106021537, 123202624, 132164569,
                       151325798, 179323175, 203211926, 226545805,
                       248709873, 281421906])
ACTUAL = 308745538


def models(degree=3):
    t = (YEARS - 1910) / 10
    y = POPULATION / 1e6
    return {
        "Ньютон": NewtonPolynomial(t, y),
        "Кубический сплайн": NaturalSpline(t, y),
        f"МНК (степень {degree})": LeastSquaresPolynomial(t, y, degree),
    }


def run(degree=3, show=False):
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    approximations = models(degree)
    rows = []
    for name, model in approximations.items():
        prediction = float(model(10)) * 1e6
        error = abs(prediction - ACTUAL)
        rmse = np.sqrt(np.mean((model((YEARS - 1910) / 10) * 1e6 - POPULATION)**2))
        rows.append((name, prediction, error, 100 * error / ACTUAL, rmse))
        print(f"{name}: {prediction:,.1f}; ошибка {error:,.1f} ({100*error/ACTUAL:.5f}%)")
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "prediction_2010", "absolute_error", "relative_error_percent", "training_rmse"])
        writer.writerows(rows)

    years = np.linspace(1910, 2010, 1001)
    inside = years <= 2000
    outside = years >= 2000
    colors = ["#2963a3", "#d17b0d", "#16805b"]
    for filename, zoom in (("comparison.svg", False), ("zoom.svg", True)):
        fig, ax = plt.subplots(figsize=(9, 5))
        for (name, model), color in zip(approximations.items(), colors):
            values = model((years - 1910) / 10)
            ax.plot(years[inside], values[inside], color=color, label=name)
            ax.plot(years[outside], values[outside], "--", color=color)
            ax.scatter([2010], [model(10)], color=color, s=35)
        ax.scatter(YEARS, POPULATION / 1e6, color="black", s=22, label="Переписи 1910–2000", zorder=5)
        ax.scatter([2010], [ACTUAL / 1e6], color="#92278f", marker="*", s=120, label="Перепись 2010", zorder=6)
        ax.axvline(2000, color="gray", linestyle=":", linewidth=1)
        ax.set(xlabel="Год", ylabel="Население, млн человек",
               title="Прогноз населения США" if not zoom else "Область экстраполяции (Ньютон выходит за пределы шкалы)")
        if zoom:
            ax.set_xlim(1990, 2011)
            ax.set_ylim(230, 340)
        else:
            ax.set_xlim(1910, 2012)
        ax.legend(fontsize=9)
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(out / filename)
        if not show:
            plt.close(fig)
    if show:
        plt.show()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--degree", type=int, default=3, choices=range(1, 10))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    run(args.degree, args.show)
