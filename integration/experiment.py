import csv
from pathlib import Path
from math import sin, sqrt, pi, fsum, factorial

from integration.methods import (
    rectangles, trapezoids, simpson, gauss, richardson, runge_error,
    tabulated_rectangles, tabulated_trapezoids, tabulated_simpson, monte_carlo,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def sinc(x):
    return sin(x) / x if x != 0 else 1.


def sinc_reference():
    # Integral of the Taylor series for sin(x)/x on [0, 2].
    return fsum((-1)**k * 2**(2*k+1) / ((2*k+1)*factorial(2*k+1))
                for k in range(22))


def singular(x):
    return 1 / ((1 + x) * sqrt(x))


def regularized(t):
    return 2 / (1 + t*t)


def singular_cutoff(delta, points=4, n=2):
    # Integrate on [delta, 1] over geometric panels, without sampling x=0.
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    left = delta
    pieces = []
    while left < 1:
        right = min(2 * left, 1.)
        pieces.append(gauss(singular, left, right, points, n))
        left = right
    return fsum(pieces)


def oscillatory(x):
    return sin(100*x) / (1+x)


def oscillatory_bound(n):
    # Bound on ||f''''||_inf from Leibniz's formula on [0,1].
    m4 = 100**4 + 4*100**3 + 12*100**2 + 24*100 + 24
    return m4 / (180 * n**4)


def write_csv(name, rows, fields):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_table():
    with (ROOT / "data.csv").open(newline="") as file:
        return [float(row["f"]) for row in csv.DictReader(file)]


def row(method, n, value, exact):
    return {"method": method, "n": n, "value": value, "error": abs(value-exact)}


def experiments():
    RESULTS.mkdir(exist_ok=True)
    exact = sinc_reference()
    y = read_table()
    t_h = tabulated_trapezoids(y, .25)
    t_2h = tabulated_trapezoids(y[::2], .5)
    s_h = tabulated_simpson(y, .25)
    r_2h = tabulated_rectangles(y, .25)
    table = [
        row("Midpoint (table, h=0.5)", 4, r_2h, exact),
        row("Trapezoid (table, h=0.25)", 8, t_h, exact),
        row("Trapezoid (table, h=0.5)", 4, t_2h, exact),
        row("Richardson (table, p=2)", 8, richardson(t_h, t_2h, 2), exact),
        row("Simpson (table, h=0.25)", 8, s_h, exact),
    ]
    for p in (2, 3, 4):
        table.append(row(f"Gauss-{p} (analytic)", 1, gauss(sinc, 0, 2, p), exact))
    write_csv("main_task.csv", table, ("method", "n", "value", "error"))
    print("VII.9.5a, reference:", exact)
    for item in table:
        print(item["method"], f'{item["value"]:.12f}', f'error={item["error"]:.3e}')
    print("Runge (trapezoids):", runge_error(t_h, t_2h, 2))

    convergence = []
    for n in (2, 4, 8, 16, 32, 64, 128, 256):
        for name, method in (("Midpoint", rectangles), ("Trapezoid", trapezoids),
                             ("Simpson", simpson)):
            convergence.append(row(name, n, method(sinc, 0, 2, n), exact))
        for p in (2, 3, 4):
            convergence.append(row(f"Gauss-{p}", n, gauss(sinc, 0, 2, p, n), exact))
    write_csv("convergence.csv", convergence, ("method", "n", "value", "error"))

    exact_singular = pi / 2
    singular_rows = []
    for n in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536):
        singular_rows.append(row("Direct midpoint", n, rectangles(singular, 0, 1, n), exact_singular))
        singular_rows.append(row("Substitution + Simpson", n, simpson(regularized, 0, 1, n), exact_singular))
    delta = 1e-10
    cutoff = singular_cutoff(delta)
    cutoff_fine = singular_cutoff(delta, n=4)
    write_csv("singular.csv", singular_rows, ("method", "n", "value", "error"))
    # Two ways to reach the required tolerance, with the omitted tail bounded.
    write_csv("singular_cutoff.csv", [
        {"delta": delta, "value": cutoff, "refined_value": cutoff_fine,
         "step_difference": abs(cutoff_fine-cutoff), "tail_bound": 2*sqrt(delta),
         "absolute_error": abs(exact_singular-cutoff_fine)}],
        ("delta", "value", "refined_value", "step_difference", "tail_bound", "absolute_error"))
    print("\nVII.9.10a:", exact_singular)
    print("Substitution + Simpson, n=16:", simpson(regularized, 0, 1, 16))
    print("Cutoff + Gauss-4, delta=1e-10:", cutoff_fine,
          "tail bound:", 2*sqrt(delta), "difference:", abs(cutoff_fine-cutoff))

    # Independent high-resolution reference: Gauss-4, 8192 panels.
    # Resolve the rapidly oscillating function from n=256 onward for refinement.
    exact_osc = gauss(oscillatory, 0, 1, 4, 8192)
    osc_rows = []
    for n in (8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        for name, method in (("Midpoint", rectangles), ("Trapezoid", trapezoids),
                             ("Simpson", simpson)):
            osc_rows.append(row(name, n, method(oscillatory, 0, 1, n), exact_osc))
        osc_rows.append(row("Gauss-4", n, gauss(oscillatory, 0, 1, 4, n), exact_osc))
    write_csv("oscillatory.csv", osc_rows, ("method", "n", "value", "error"))
    n = 256
    while oscillatory_bound(n) > 1e-6:
        n *= 2
    fine = simpson(oscillatory, 0, 1, n)
    coarse = simpson(oscillatory, 0, 1, n//2)
    print("\nVII.9.12a, reference:", exact_osc)
    print("Simpson:", fine, "n=", n, "bound=", oscillatory_bound(n),
          "Runge=", runge_error(fine, coarse, 4))
    print("Gauss-4, n=64:", gauss(oscillatory, 0, 1, 4, 64))

    mc_rows = []
    for n in (100, 1000, 10000, 100000):
        value, se = monte_carlo(sinc, 0, 2, n)
        mc_rows.append({"n": n, "value": value, "error": abs(value-exact),
                        "standard_error": se, "ci95_low": value-1.96*se,
                        "ci95_high": value+1.96*se})
    write_csv("monte_carlo.csv", mc_rows,
              ("n", "value", "error", "standard_error", "ci95_low", "ci95_high"))
    print("\nMonte Carlo:", mc_rows[-1])
    make_plots(convergence, singular_rows, osc_rows, mc_rows)


def make_plots(convergence, singular_rows, osc_rows, mc_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})

    def curves(ax, data):
        for method in dict.fromkeys(r["method"] for r in data):
            selected = [r for r in data if r["method"] == method]
            # Exact agreement in double precision cannot appear on a log scale.
            ax.loglog([r["n"] for r in selected], [max(r["error"], 1e-16) for r in selected],
                      "o-", markersize=4, label=method)
        ax.set_xlabel("Number of subintervals n")
        ax.set_ylabel("Absolute error")
        ax.grid(True, which="both", alpha=.25)
        ax.legend()

    fig, ax = plt.subplots(figsize=(8.2, 5))
    curves(ax, convergence)
    ax.set_title("VII.9.5(a): integral of sin(x)/x on [0, 2]")
    fig.tight_layout()
    fig.savefig(RESULTS / "convergence.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5))
    curves(ax, singular_rows)
    ax.axhline(1e-4, color="gray", linestyle="--", label="Tolerance 1e-4")
    ax.legend()
    ax.set_title("VII.9.10(a): endpoint singularity")
    fig.tight_layout()
    fig.savefig(RESULTS / "singular.svg")
    plt.close(fig)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8.2, 7.5))
    xs = [i/2000 for i in range(2001)]
    ax0.plot(xs, [oscillatory(x) for x in xs], color="#1f77b4")
    ax0.set(xlabel="x", ylabel="f(x)", title="VII.9.12(a): rapidly oscillating integrand")
    ax0.grid(alpha=.25)
    curves(ax1, osc_rows)
    ax1.axhline(1e-6, color="gray", linestyle="--", label="Tolerance 1e-6")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "oscillatory.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5))
    ns = [r["n"] for r in mc_rows]
    ax.loglog(ns, [r["error"] for r in mc_rows], "o-", label="Absolute error")
    ax.loglog(ns, [r["standard_error"] for r in mc_rows], "s-", label="Estimated standard error")
    scale = mc_rows[0]["standard_error"] * sqrt(ns[0])
    ax.loglog(ns, [scale/sqrt(n) for n in ns], "--", label="N^(-1/2)")
    ax.set(xlabel="Number of samples N", ylabel="Error", title="Monte Carlo: sin(x)/x")
    ax.grid(True, which="both", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "monte_carlo.svg")
    plt.close(fig)


if __name__ == "__main__":
    experiments()
