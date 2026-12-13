"""Draw publication figures for the selected training run."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .som import COORDINATES, GRID_SIZE, neighbor_distances


def save_figure(figure, directory, name):
    """Export a vector PDF and a 300 dpi PNG."""
    figure.savefig(directory / f"{name}.pdf")
    figure.savefig(directory / f"{name}.png", dpi=300)
    plt.close(figure)


def save_figures(directory, run, weights, winners, history, stabilization):
    """Export the activation map, training curve and interleaved U-matrix."""
    counts = np.bincount(winners, minlength=len(weights))
    figure, (activation_axis, curve_axis) = plt.subplots(
        1, 2, figsize=(10.8, 4.4), layout="constrained", width_ratios=(1, 1.35)
    )
    figure.suptitle(f"Rede de Kohonen · {run}", fontweight="bold")
    activation_axis.imshow(counts.reshape(GRID_SIZE, GRID_SIZE).T, cmap="Blues",
                           vmin=0, vmax=max(1, counts.max()) * 1.4)
    for index, (row, col) in enumerate(COORDINATES):
        sample_ids = np.flatnonzero(winners == index) + 1
        labels = [", ".join(map(str, sample_ids[start:start + 5]))
                  for start in range(0, len(sample_ids), 5)]
        label = "\n".join(labels) or "—"
        color = "white" if counts[index] >= 0.85 * counts.max() else "#16283c"
        activation_axis.text(col, row - 0.24, f"N{index + 1}", ha="center",
                             color=color, fontweight="bold")
        activation_axis.text(col, row + 0.08, label, ha="center", va="center",
                             color=color, fontsize=9)
    activation_axis.set(title="Mapa de ativações", xlabel="Coluna", ylabel="Linha")
    set_grid_ticks(activation_axis, 1)

    curve_axis.plot(np.arange(1, len(history) + 1), history, color="#12558a", lw=1.7)
    if stabilization is not None:
        curve_axis.axvline(stabilization, color="#a33c20", ls="--", lw=1.1,
                           label=f"Estabilização · época {stabilization}")
        curve_axis.legend()
    curve_axis.set(title="Evolução do erro de quantização",
                   xlabel="Época", ylabel="Erro médio de quantização")
    curve_axis.grid(alpha=0.24)
    save_figure(figure, directory, "learning_curves")

    figure, axis = plt.subplots(figsize=(6.7, 5.4), layout="constrained")
    matrix = np.full((2 * GRID_SIZE - 1, 2 * GRID_SIZE - 1), np.nan)
    incident = [[] for _ in weights]
    for first, second, distance in neighbor_distances(weights):
        row, col = COORDINATES[first] + COORDINATES[second]
        matrix[row, col] = distance
        incident[first].append(distance)
        incident[second].append(distance)
    for (row, col), distances in zip(COORDINATES, incident):
        matrix[2 * row, 2 * col] = np.mean(distances)

    colors = plt.get_cmap("viridis").with_extremes(bad="#eeeeee")
    graphic = axis.imshow(matrix, cmap=colors, vmin=0)
    for index, (row, col) in enumerate(COORDINATES, 1):
        axis.text(2 * col, 2 * row, f"N{index}", ha="center", va="center",
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2.5))
    for first, second, distance in neighbor_distances(weights):
        row, col = COORDINATES[first] + COORDINATES[second]
        axis.text(col, row, f"{distance:.3f}".replace(".", ","), ha="center",
                  va="center", color="black" if distance > 0.57 * np.nanmax(matrix) else "white",
                  fontsize=9)
    axis.set(title=f"U-Matrix · {run}", xlabel="Coluna", ylabel="Linha")
    set_grid_ticks(axis, 2)
    figure.colorbar(graphic, ax=axis, label="Distância euclidiana entre protótipos")
    save_figure(figure, directory, "u_matrix")


def set_grid_ticks(axis, step):
    """Label the original SOM coordinates in the plot."""
    locations = np.arange(GRID_SIZE) * step
    labels = np.arange(1, GRID_SIZE + 1)
    axis.set_xticks(locations, labels)
    axis.set_yticks(locations, labels)
