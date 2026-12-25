"""Visualization tool for Heilbronn triangle point configurations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from verify import KNOWN_RECORDS, get_triples, triangle_areas_float


def plot_configuration(
    points: np.ndarray,
    out_path: Path,
    title_extra: str = "",
    tol_ratio: float = 1.005,
) -> None:
    """Plot points in [0, 1]^2 and highlight all near-minimal triangles."""
    pts = np.clip(np.asarray(points, dtype=np.float64), 0.0, 1.0)
    n = len(pts)
    triples = get_triples(n)
    areas = triangle_areas_float(pts, triples)
    min_area = float(np.min(areas))
    active = triples[areas <= min_area * tol_ratio]

    fig, ax = plt.subplots(figsize=(7, 7), dpi=160)
    ax.set_facecolor("#0f172a")
    fig.patch.set_facecolor("#0f172a")

    # Draw unit square
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="#94a3b8", linewidth=1.6, zorder=1)

    # Highlight active minimal triangles
    for i, j, k in active[:60]:
        tri = pts[[i, j, k, i]]
        ax.fill(tri[:, 0], tri[:, 1], color="#f43f5e", alpha=0.14, zorder=2)
        ax.plot(tri[:, 0], tri[:, 1], color="#fb7185", linewidth=0.9, alpha=0.55, zorder=3)

    # Draw points
    ax.scatter(pts[:, 0], pts[:, 1], s=55, color="#38bdf8", edgecolors="#ffffff", linewidths=0.9, zorder=5)
    for idx, (x, y) in enumerate(pts):
        ax.text(x + 0.012, y + 0.012, str(idx), color="#e2e8f0", fontsize=7.5, zorder=6)

    rec = KNOWN_RECORDS.get(n)
    rec_str = f" | Record: {rec:.9f} ({(min_area / rec - 1) * 100:+.3f}%)" if rec else ""
    ax.set_title(
        f"Heilbronn Square n={n} | min area = {min_area:.10f}{rec_str}\n"
        f"Active tight triangles (<= {tol_ratio:.3f}x min): {len(active)} {title_extra}",
        color="#f8fafc",
        fontsize=9.5,
        pad=10,
    )
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_aspect("equal")
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python visualize.py <solution.json> [out.png]")
        raise SystemExit(1)
    src = Path(sys.argv[1])
    data = json.loads(src.read_text(encoding="utf-8"))
    out = Path(sys.argv[2]) if len(sys.argv) >= 3 else src.with_suffix(".png")
    plot_configuration(np.array(data["points"]), out)
    print(f"Saved plot to {out}")
