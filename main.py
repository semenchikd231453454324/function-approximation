from pathlib import Path

import numpy as np

np.seterr(divide="ignore", over="ignore", invalid="ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from approx.methods import CubicSpline, divided_differences, end_slopes, least_squares, newton_eval

HERE = Path(__file__).parent
CENSUS = {1910: 92_228_496, 1920: 106_021_537, 1930: 123_202_624, 1940: 132_164_569, 1950: 151_325_798,
          1960: 179_323_175, 1970: 203_211_926, 1980: 226_545_805, 1990: 248_709_873, 2000: 281_421_906,
          2010: 308_745_538, 2020: 331_449_281}
EXPERIMENTS = [("VI.9.29: переписи 1910–2000, прогноз на 2010", 1910, 2000, 2010),
               ("Актуализация: переписи 1920–2010, прогноз на 2020", 1920, 2010, 2020)]
STYLE = {"Ньютон, степень 9": ("#2a78d6", "-"), "Сплайн, S″ = 0 на концах": ("#eb6834", "-"),
         "Сплайн, S′ на концах из данных": ("#1baf7a", "-"), "МНК, степень 1": ("#9a9a9a", "--"),
         "МНК, степень 2": ("#8e5bd6", "-"), "МНК, степень 3": ("#a0714f", "-")}


def fmt(value):
    return f"{value:,.0f}".replace(",", " ").replace("-", "−")


def ru(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def build(first, last):
    years = np.arange(first, last + 1, 10)
    t = (years - first) / 10
    y = np.array([CENSUS[int(v)] for v in years], dtype=float)
    c = divided_differences(t, y)
    models = {
        "Ньютон, степень 9": lambda s: newton_eval(t, c, s),
        "Сплайн, S″ = 0 на концах": CubicSpline(t, y, "natural"),
        "Сплайн, S′ на концах из данных": CubicSpline(t, y, "clamped", end_slopes(t, y)),
    }
    for degree in (1, 2, 3):
        models[f"МНК, степень {degree}"] = least_squares(t, y, degree)
    return years, y, models


def run():
    experiments = []
    for title, first, last, target in EXPERIMENTS:
        years, y, models = build(first, last)
        exact = CENSUS[target]
        s = (target - first) / 10
        rows = [(name, float(np.atleast_1d(model(np.array([s])))[0])) for name, model in models.items()]
        experiments.append({"title": title, "first": first, "last": last, "target": target, "exact": exact,
                            "years": years, "y": y, "models": models,
                            "rows": [(name, value, value - exact, 100 * (value - exact) / exact) for name, value in rows]})
    return experiments


def markdown(experiments):
    lines = ["# Результаты", ""]
    for e in experiments:
        lines += [f"## {e['title']}", "", f"Точное значение {e['target']} года: {fmt(e['exact'])} человек.", "",
                  "| Метод | Прогноз | Ошибка, человек | Ошибка, % |", "| :--- | ---: | ---: | ---: |"]
        for name, value, error, percent in e["rows"]:
            lines.append(f"| {name} | {fmt(value)} | {fmt(error)} | {ru(percent)} |")
        lines.append("")
    return "\n".join(lines)


def plot_curves(experiments, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=150)
    for ax, e in zip(axes, experiments):
        grid = np.linspace(e["first"] - 5, e["target"] + 5, 600)
        s = (grid - e["first"]) / 10
        for name, model in e["models"].items():
            color, style = STYLE[name]
            ax.plot(grid, np.asarray(model(s)) / 1e6, style, color=color, lw=1.8, label=name)
        ax.plot(e["years"], e["y"] / 1e6, "o", color="#141414", ms=5, label="переписи (узлы)", zorder=5)
        ax.plot(e["target"], e["exact"] / 1e6, "*", color="#d64545", ms=15, label=f"перепись {e['target']}", zorder=6)
        newton = next(v for n, v, _, _ in e["rows"] if n.startswith("Ньютон"))
        edge, text_y = (395, 370) if newton > 0 else (65, 90)
        ax.annotate(f"Ньютон в {e['target']}: {ru(newton / 1e6, 0)} млн", xy=(e["target"] - 1.5, edge),
                    xytext=(e["target"] - 40, text_y), fontsize=9, color="#2a78d6",
                    arrowprops=dict(arrowstyle="->", color="#2a78d6"))
        ax.axvline(e["last"], color="#bbbbbb", lw=1, ls=":")
        ax.set_ylim(60, 400)
        ax.set_xlim(e["first"] - 5, e["target"] + 5)
        ax.set_title(e["title"], fontsize=10.5)
        ax.set_xlabel("год")
        ax.set_ylabel("население, млн человек")
        ax.grid(True, color="#e6e6e6")
    axes[0].legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_errors(experiments, path):
    names = list(STYLE)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    height = 0.38
    positions = np.arange(len(names))
    for k, (e, color) in enumerate(zip(experiments, ("#2a78d6", "#eb6834"))):
        errors = [abs(dict((n, p) for n, _, _, p in e["rows"])[name]) for name in names]
        bars = ax.barh(positions + (k - 0.5) * height, errors, height, color=color,
                       label=f"прогноз на {e['target']}")
        for bar, value in zip(bars, errors):
            ax.text(value * 1.08, bar.get_y() + bar.get_height() / 2, f"{ru(value)} %", va="center", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 1500)
    ax.set_yticks(positions)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("относительная ошибка экстраполяции, % (логарифмическая шкала)")
    ax.grid(True, axis="x", color="#e6e6e6")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    experiments = run()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    text = markdown(experiments)
    (HERE / "results" / "results.md").write_text(text, encoding="utf-8")
    plot_curves(experiments, HERE / "figures" / "extrapolation.png")
    plot_errors(experiments, HERE / "figures" / "errors.png")
    print(text)


if __name__ == "__main__":
    main()
