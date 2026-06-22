import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_trend_svg(name: str, values: list[float], labels: list[str]) -> str:
    """Generate an SVG trend chart using matplotlib."""
    if not values:
        return ""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(labels, values, marker="o", linewidth=2, markersize=4)
    ax.set_title(name)
    ax.set_ylabel(name)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="svg")
    plt.close(fig)
    return buf.getvalue().decode("utf-8")
