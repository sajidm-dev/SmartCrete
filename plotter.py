import io
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def model(d, A, B, C):
    """Exponential decay:  y = A·exp(−B·d) + C"""
    return A * np.exp(-B * d) + C


def _fit_curve(days: np.ndarray, values: np.ndarray, fallback_C: float):
    """
    Fit model(d, A, B, C) so the curve passes through all three data points.
    Tries a grid of initial guesses and keeps the best (lowest residual) fit.
    """
    best_params = None
    best_residual = np.inf

    amp_guesses = [
        values[0] - values[-1],
        values[0] - fallback_C,
        (values[0] - values[-1]) * 2,
        1.0,
        -1.0,
    ]
    b_guesses = [0.02, 0.05, 0.1, 0.2, 0.5]
    c_guesses = [values[-1], fallback_C, np.min(values), np.mean(values)]

    for a0 in amp_guesses:
        for b0 in b_guesses:
            for c0 in c_guesses:
                try:
                    params, _ = curve_fit(
                        model,
                        days,
                        values,
                        p0=[a0, b0, c0],
                        maxfev=30000,
                        ftol=1e-14,
                        xtol=1e-14,
                    )
                    residual = np.sum((model(days, *params) - values) ** 2)
                    if residual < best_residual:
                        best_residual = residual
                        best_params = params
                except RuntimeError:
                    continue

    if best_params is None:
        best_params = [values[0] - fallback_C, 0.05, fallback_C]

    return best_params


def generate_graph(design: int, location: int, permeability_database: dict) -> bytes:
    """
    Each of the four curves is fitted *independently* so it passes exactly
    through its own three data points (7 / 14 / 28 days).

      Experimental curve  → fitted through the three database means
      User curve 1 (min)  → fitted through the three lower-range bounds
      User curve 2 (max)  → fitted through the three upper-range bounds
      Mean curve          → point-wise average of user curve 1 & 2
    """
    days = np.array([7.0, 14.0, 28.0])

    means = []
    u1_pts = []
    u2_pts = []
    for d in days:
        key = f"A-{design:02d}-{int(d)}"
        if key not in permeability_database:
            raise ValueError(f"No database entry for {key}")
        entry = permeability_database[key]
        means.append(entry["mean"])
        lo, hi = entry["range"]
        if lo > hi:
            lo, hi = hi, lo
        u1_pts.append(lo)
        u2_pts.append(hi)

    means = np.array(means, dtype=float)
    u1_pts = np.array(u1_pts, dtype=float)
    u2_pts = np.array(u2_pts, dtype=float)

    # Independent fits — each curve passes through its own 3 points
    p_exp = _fit_curve(days, means, means[-1])
    p_u1 = _fit_curve(days, u1_pts, u1_pts[-1])
    p_u2 = _fit_curve(days, u2_pts, u2_pts[-1])

    x_curve = np.linspace(6.5, 30, 600)
    y_exp = model(x_curve, *p_exp)
    y_u1 = model(x_curve, *p_u1)
    y_u2 = model(x_curve, *p_u2)
    y_mean = (y_u1 + y_u2) / 2
    mean_pts = (u1_pts + u2_pts) / 2

    # ── Plot ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6.5))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    ax.tick_params(colors="#94a3b8", labelsize=10)
    ax.xaxis.label.set_color("#94a3b8")
    ax.yaxis.label.set_color("#94a3b8")
    ax.title.set_color("#f1f5f9")

    # Experimental curve
    ax.plot(
        x_curve,
        y_exp,
        color="#3b82f6",
        linewidth=2.5,
        label="Experimental curve",
        zorder=3,
    )
    ax.scatter(
        days, means, color="#3b82f6", s=90, zorder=6, edgecolors="white", linewidths=0.6
    )

    # User curve 1 (min)
    ax.plot(
        x_curve,
        y_u1,
        color="#22c55e",
        linewidth=2.0,
        label="User curve 1 (min)",
        zorder=3,
    )
    ax.scatter(
        days,
        u1_pts,
        color="#22c55e",
        s=90,
        zorder=6,
        edgecolors="white",
        linewidths=0.6,
    )

    # User curve 2 (max)
    ax.plot(
        x_curve,
        y_u2,
        color="#f97316",
        linewidth=2.0,
        label="User curve 2 (max)",
        zorder=3,
    )
    ax.scatter(
        days,
        u2_pts,
        color="#f97316",
        s=90,
        zorder=6,
        edgecolors="white",
        linewidths=0.6,
    )

    # Mean curve (dashed white)
    ax.plot(
        x_curve,
        y_mean,
        color="#f8fafc",
        linestyle="--",
        linewidth=2.2,
        label="Mean of user curves",
        zorder=4,
    )
    ax.scatter(
        days,
        mean_pts,
        color="#f8fafc",
        s=70,
        zorder=6,
        marker="D",
        edgecolors="#94a3b8",
        linewidths=0.5,
    )

    # Selected-day vertical line
    ax.axvline(
        x=location,
        color="#64748b",
        linestyle=":",
        linewidth=1.5,
        label=f"Selected day = {location}",
        zorder=2,
    )

    ax.set_xticks([7, 14, 28])
    ax.set_xlim(6, 31)
    ax.set_xlabel("Curing time (days)", fontsize=12)
    ax.set_ylabel("Permeability coefficient", fontsize=12)
    ax.set_title(
        f"Permeability vs Curing Time  —  Design A-{design:02d}",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )
    ax.grid(True, alpha=0.12, color="#475569")
    ax.legend(
        fontsize=10,
        facecolor="#1e293b",
        edgecolor="#334155",
        labelcolor="#cbd5e1",
        framealpha=0.9,
    )

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()
