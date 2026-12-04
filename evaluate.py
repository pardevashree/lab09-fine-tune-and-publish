import matplotlib.pyplot as plt
import pandas as pd

plt.switch_backend("Agg")


def summarize(results):
    grouped = results.groupby(["method", "n"])["val_accuracy"]
    return grouped.agg(["mean", "min", "max"]).reset_index()


def plot_learning_curve(results, path):
    table = summarize(results)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, g in table.groupby("method"):
        ax.plot(g["n"], g["mean"], marker="o", label=method)
        ax.fill_between(g["n"], g["min"], g["max"], alpha=0.2)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Learning curve (mean and range over seeds)")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    results = pd.read_csv("reports/results.csv")
    plot_learning_curve(results, "reports/learning_curve.png")
