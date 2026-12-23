"""Лабораторная работа № 3. Основы статистики и визуализации данных.

Зависимости: numpy, pandas, matplotlib, plotly, scikit-learn, openpyxl.
Все результаты сохраняются рядом с программой в папке lab3_results.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.datasets import load_iris

OUT = Path(__file__).resolve().parent / "lab3_results"
SEED = 67
SPECIES = "versicolor"
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
LABELS = ["Длина чашелистика", "Ширина чашелистика", "Длина лепестка", "Ширина лепестка"]
COLORS = ["#1469A0", "#CE5D19", "#108471"]
INK = "#18334D"


def make_samples(rng):
    a = rng.normal(0, 1, 1000)
    b = rng.uniform(-3, 3, 1000)
    c = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
    rng.shuffle(c)
    return pd.DataFrame({"A": a, "B": b, "C": c})


def make_iris():
    dataset = load_iris(as_frame=True)
    iris = dataset.data.copy()
    iris.columns = FEATURES
    iris["species"] = dataset.target_names[dataset.target.to_numpy()]
    return iris



def describe(frame):
    stats = frame.agg(["count", "min", "max", "mean", "median", "std"]).T
    stats["count"] = stats["count"].astype(int)
    stats["Q1"] = frame.quantile(0.25)
    stats["Q3"] = frame.quantile(0.75)
    stats["R"] = stats["max"] - stats["min"]
    stats["IQR"] = stats["Q3"] - stats["Q1"]
    return stats


def strongest_pair(corr):
    upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pair = corr.where(upper).abs().stack().idxmax()
    return pair, corr.loc[pair]


def ecdf(values):
    x, counts = np.unique(values, return_counts=True)
    return x, np.cumsum(counts) / len(values)


def check_threshold(groups):
    threshold = 4
    rows = []
    for name, values in groups.items():
        x, y = ecdf(values)
        i = np.searchsorted(x, threshold, side="right")
        height = y[i - 1] if i else 0
        count = (values <= threshold).sum()
        rows.append([name, len(values), count, height, count / len(values)])
    return pd.DataFrame(rows, columns=["Вид", "n", "Не более 4 см", "F(4)", "Доля"]).set_index(
        "Вид"
    )


def save_png(fig, filename):
    fig.savefig(OUT / (filename + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_html(fig, filename, title, xlabel, ylabel):
    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        template="plotly_white",
        font=dict(size=15, color=INK),
    )
    fig.write_html(OUT / (filename + ".html"), include_plotlyjs=True)



def histograms(samples):
    edges = np.linspace(samples.to_numpy().min(), samples.to_numpy().max(), 21)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    fig.suptitle("Распределения трёх выборок на общей шкале")
    for ax, (name, values), color in zip(axes, samples.items(), COLORS):
        ax.hist(values, bins=edges, color=color, edgecolor="white")
        ax.axvline(values.mean(), color=INK, lw=2, label="Среднее")
        ax.axvline(values.median(), color="#D62258", ls="--", lw=2, label="Медиана")
        ax.set(title=f"Выборка {name}", xlabel="Значение")
        ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("Число наблюдений")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.18)
    save_png(fig, "01_samples")

    c = samples["C"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    fig.suptitle("Как число интервалов влияет на вид гистограммы C")
    for ax, bins in zip(axes, [5, 15, 40]):
        ax.hist(c, bins=bins, range=(c.min(), c.max()), color=COLORS[2], edgecolor="white")
        ax.set(title=f"Интервалов — {bins}", xlabel="Значение", ylabel="Число наблюдений")
    save_png(fig, "02_bins")


def species_plots(groups):
    counts = pd.Series({name: len(v) for name, v in groups.items()})
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    bars = ax.bar(counts.index, counts, width=0.58, color=COLORS)
    ax.bar_label(bars, labels=[f"{n} ({n / counts.sum():.1%})" for n in counts], padding=4)
    ax.set(
        title="Численность видов в Iris",
        xlabel="Вид",
        ylabel="Число растений",
        ylim=(0, counts.max() * 1.2),
    )
    save_png(fig, "03_species")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    boxes = ax.boxplot(
        [v.to_numpy() for v in groups.values()],
        whis=1.5,
        widths=0.45,
        patch_artist=True,
        medianprops=dict(color=INK, linewidth=2),
    )
    for box, color in zip(boxes["boxes"], COLORS):
        box.set_facecolor(color)
        box.set_alpha(0.6)
    ax.set_xticks(range(1, len(groups) + 1), groups.keys())
    ax.set(title="Разброс длины лепестка по видам", xlabel="Вид", ylabel="Длина лепестка, см")
    save_png(fig, "04_boxplot")


def scatter(iris, pair):
    first, second = pair
    xlabel = LABELS[FEATURES.index(first)] + ", см"
    ylabel = LABELS[FEATURES.index(second)] + ", см"
    title = "Связь признаков с наибольшим модулем корреляции"
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    interactive = go.Figure()
    for (name, group), color in zip(iris.groupby("species"), COLORS):
        ax.scatter(group[first], group[second], label=name, color=color, alpha=0.75)
        interactive.add_trace(
            go.Scatter(
                x=group[first],
                y=group[second],
                name=name,
                mode="markers",
                marker=dict(color=color, size=9, opacity=0.75),
            )
        )
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend()
    save_png(fig, "05_scatter")
    save_html(interactive, "05_scatter", title, xlabel, ylabel)


def heatmap(corr):
    title = "Корреляции Пирсона между измерениями Iris"
    fig, ax = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(4), FEATURES)
    ax.set_yticks(range(4), FEATURES)
    ax.set_title(title)
    for (i, j), r in np.ndenumerate(corr.to_numpy()):
        ax.text(
            j,
            i,
            f"{r:.2f}",
            ha="center",
            va="center",
            color="white" if abs(r) > 0.6 else INK,
            fontsize=13,
        )
    fig.colorbar(im, ax=ax, label="Коэффициент r")
    save_png(fig, "06_correlation")

    interactive = go.Figure(
        go.Heatmap(
            x=LABELS,
            y=LABELS,
            z=corr.to_numpy(),
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            texttemplate="%{z:.2f}",
            colorbar_title="r",
            hovertemplate="%{x} × %{y}<br>r = %{z:.4f}<extra></extra>",
        )
    )
    interactive.update_yaxes(autorange="reversed")
    save_html(interactive, "06_correlation", title, "Признак, см", "Признак, см")


def plot_ecdf(groups, iris=False):
    title = (
        "Распределение длины лепестка по видам"
        if iris
        else "Эмпирические функции распределения выборок A, B и C"
    )
    xlabel = "Длина лепестка, см" if iris else "Значение"
    ylabel = "Накопленная доля"
    filename = "08_iris_ecdf" if iris else "07_samples_ecdf"
    left = min(v.min() for v in groups.values()) - 0.2
    right = max(v.max() for v in groups.values()) + 0.2

    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    ax.axhline(0.5, ls="--", color=INK, lw=1)
    if iris:
        ax.axvline(4, ls=":", color=INK, lw=1.5)
        interactive = go.Figure()
        interactive.add_hline(y=0.5, line_dash="dash", line_color=INK)
        interactive.add_vline(x=4, line_dash="dot", line_color=INK)

    for (name, values), color in zip(groups.items(), COLORS):
        x, y = ecdf(values)
        x, y = np.r_[left, x, right], np.r_[0, y, 1]
        median = values.median()
        label = f"{name} · медиана {median:.3f}"
        ax.step(x, y, where="post", label=label, color=color, lw=2)
        ax.scatter(median, 0.5, s=56, color=color, edgecolor="white", zorder=4)
        if iris:
            interactive.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines",
                    name=label,
                    legendgroup=name,
                    line=dict(shape="hv", color=color, simplify=False),
                    hovertemplate="%{x:.2f} см · F = %{y:.2f}<extra>%{fullData.name}</extra>",
                )
            )
            interactive.add_trace(
                go.Scatter(
                    x=[median],
                    y=[0.5],
                    mode="markers",
                    name=label,
                    legendgroup=name,
                    marker=dict(color=color, size=10),
                    showlegend=False,
                    hovertemplate="Медиана %{x:.2f} см<extra></extra>",
                )
            )
    ax.set(
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        xlim=(left, right),
        ylim=(-0.025, 1.025),
        yticks=np.linspace(0, 1, 11),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9)
    save_png(fig, filename)
    if iris:
        interactive.update_yaxes(range=[-0.025, 1.025], dtick=0.1)
        save_html(interactive, filename, title, xlabel, ylabel)



def bootstrap(values, rng, repetitions=1000):
    draws = rng.choice(values.to_numpy(), size=(repetitions, len(values)), replace=True)
    estimates = pd.DataFrame({"Среднее": draws.mean(axis=1), "Медиана": np.median(draws, axis=1)})
    estimates.index = pd.RangeIndex(1, repetitions + 1, name="Повтор")
    summary = pd.DataFrame(
        {
            "Исходное значение": [values.mean(), values.median()],
            "Среднее оценок": estimates.mean(),
            "Стандартное отклонение": estimates.std(ddof=1),
            "Минимум": estimates.min(),
            "Максимум": estimates.max(),
        }
    )
    return estimates, summary


def plot_bootstrap(estimates, summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    fig.suptitle(f"Длина лепестка {SPECIES} — {len(estimates)} повторов бутстрепа")
    edges = (
        np.arange(
            np.floor(estimates.min().min() * 20) - 0.5, np.ceil(estimates.max().max() * 20) + 1, 1
        )
        / 20
    )
    for ax, (name, values), color in zip(axes, estimates.items(), COLORS):
        original = summary.loc[name, "Исходное значение"]
        ax.hist(values, bins=edges, color=color, edgecolor="white")
        ax.axvline(original, color=INK, ls="--", lw=2, label=f"В выборке {original:.2f} см")
        ax.set(title=name, xlabel="Оценка, см")
        ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("Число повторов")
    save_png(fig, "09_bootstrap")


def save_tables(tables):
    with pd.ExcelWriter(OUT / "lab3.xlsx", engine="openpyxl") as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, freeze_panes=(1, 1))
            sheet = writer.sheets[name]
            for column in sheet.columns:
                width = max(len(str(cell.value)) for cell in column)
                sheet.column_dimensions[column[0].column_letter].width = max(width + 3, 12)
                for cell in column[1:]:
                    if isinstance(cell.value, float):
                        cell.number_format = "0.0000"


def main():
    plt.switch_backend("Agg")
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    samples = make_samples(rng)
    iris = make_iris()
    groups = {name: part["petal_length"] for name, part in iris.groupby("species")}
    info = pd.DataFrame({"Тип": iris.dtypes.astype(str), "Пропуски": iris.isna().sum()})
    print("Первые пять строк Iris\n", iris.head().to_string(index=False))
    print("Размер таблицы", iris.shape)
    print(info)

    sample_stats = describe(samples)
    iris_stats = describe(iris[FEATURES])
    species_stats = describe(iris.pivot(columns="species", values="petal_length"))
    sorted_a = np.sort(samples["A"])
    print("Первые пять значений A", sorted_a[:5])
    print("Последние пять значений A", sorted_a[-5:])
    print("Наибольшее стандартное отклонение у выборки", sample_stats["std"].idxmax())
    print("Наибольший IQR в Iris у признака", iris_stats["IQR"].idxmax())

    corr = iris[FEATURES].corr(method="pearson")
    pair, r = strongest_pair(corr)
    print(f"Самая сильная корреляция у {pair[0]} и {pair[1]}, r = {r:.6f}")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.labelcolor": INK,
            "text.color": INK,
            "font.size": 11,
        }
    )
    histograms(samples)
    species_plots(groups)
    scatter(iris, pair)
    heatmap(corr)
    plot_ecdf(dict(samples.items()))
    plot_ecdf(groups, iris=True)
    shares = check_threshold(groups)

    estimates, summary = bootstrap(groups[SPECIES], rng)
    plot_bootstrap(estimates, summary)
    tables = {
        "Характеристики ABC": sample_stats,
        "Характеристики Iris": iris_stats,
        "Длина лепестка по видам": species_stats,
        "Корреляции": corr,
        "Порог 4 см": shares,
        "Бутстреп " + SPECIES: summary,
    }
    for name, table in tables.items():
        print(f"\n{name}\n{table.round(5).to_string()}")
    print("Сильнее меняется оценка", summary["Стандартное отклонение"].idxmax())
    tables.update(
        {
            "Выборки": samples,
            "Ряд A": pd.DataFrame({"A": sorted_a}),
            "Iris": iris,
            "Проверка Iris": info,
            "1000 повторов": estimates,
        }
    )
    save_tables(tables)
    print("\nТаблицы и графики сохранены в", OUT)


if __name__ == "__main__":
    main()
