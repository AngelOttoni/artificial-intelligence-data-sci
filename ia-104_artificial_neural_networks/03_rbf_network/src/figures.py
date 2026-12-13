"""Export the two assignment plots on the same page."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def save_figure(directory, run, points, reference, prediction, contributions):
    """Draw the estimated reference and weighted basis functions."""
    x1 = points[:, 0]
    figure, (fit_axis, basis_axis) = plt.subplots(
        1, 2, figsize=(11.2, 4.5), layout="constrained", sharex=True
    )
    x2 = f"{points[0, 1]:.5f}".replace(".", ",")
    x3 = f"{points[0, 2]:.5f}".replace(".", ",")
    figure.suptitle(f"Rede RBF · {run} · corte em x₂ = {x2} e x₃ = {x3}",
                   fontweight="bold")

    fit_axis.plot(x1, prediction, color="#185b86", linewidth=2, label="Aproximação RBF")
    fit_axis.plot(x1, reference, "--", color="#a04318", linewidth=1.8,
                  label="Referência estimada (IDW)")
    fit_axis.legend(loc="best")
    fit_axis.set(title="Aproximação e referência estimada", ylabel="Saída normalizada")
    for j, contribution in enumerate(contributions.T, 1):
        basis_axis.plot(x1, contribution, linewidth=1.55, label=rf"$w_{j}\phi_{j}$")
    basis_axis.axhline(0, color="#777777", linewidth=0.7)
    basis_axis.set(title="Contribuições das cinco gaussianas", ylabel="Contribuição à saída")
    basis_axis.legend(ncols=2, loc="best")
    formatter = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))
    for axis in (fit_axis, basis_axis):
        axis.set_xlabel("x₁")
        axis.xaxis.set_major_formatter(formatter)
        axis.yaxis.set_major_formatter(formatter)
        axis.grid(alpha=0.24)
    figure.savefig(directory / "rbf_slice.pdf")
    figure.savefig(directory / "rbf_slice.png", dpi=300)
    plt.close(figure)
