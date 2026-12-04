"""
Report figures, drawn from the JSON the experiment scripts write, so every number in a figure is
reproducible. PNG (300 dpi) for slides and the poster, PDF (vector) for the LaTeX report.

    python evaluation/retrieval_eval.py          # retrieval + confidence results
    python scripts/train_intent_classifier.py    # intent classifier results
    python evaluation/plots.py                   # writes evaluation/figures/

Colour: the first three slots of a colour-blind-validated categorical palette, assigned to the same
entity in every figure. Two of them are below 3:1 contrast on white, so values are always also
written as labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
FIGURES = ROOT / "evaluation" / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.bbox": "tight",
})


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)
    print("wrote", FIGURES / f"{name}.png")


def grouped_barh(ax, categories, series, colors, errors=None, fmt="{:.2f}", xmax=1.0, inside=False):
    """Horizontal grouped bars with value labels. series: {label: [value per category]}."""
    n = len(series)
    height = 0.8 / n
    for k, (label, values) in enumerate(series.items()):
        positions = [i - 0.4 + height * (k + 0.5) for i in range(len(categories))]
        err = None if errors is None else errors[label]
        ax.barh(positions, values, height=height * 0.9, color=colors[k], label=label, xerr=err,
                error_kw={"ecolor": "#444444", "elinewidth": 0.8, "capsize": 1.5})
        for i, (y, v) in enumerate(zip(positions, values)):
            reach = v + (err[1][i] if err is not None else 0)
            if inside:
                ax.text(v - xmax * 0.008, y, fmt.format(v), va="center", ha="right", fontsize=7.5,
                        color="white", fontweight="bold")
            else:
                ax.text(reach + xmax * 0.012, y, fmt.format(v), va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(categories)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.1)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def figure_retrieval_methods(r: dict) -> None:
    methods = r["retrieval"]["methods"]
    names = list(methods)
    labels = {"hit1": "Hit@1", "hit3": "Hit@3 (used in prompt)", "mrr5": "MRR@5"}
    series = {labels[m]: [methods[n][m]["mean"] for n in names] for m in labels}
    errors = {labels[m]: [[methods[n][m]["mean"] - methods[n][m]["lo"] for n in names],
                          [methods[n][m]["hi"] - methods[n][m]["mean"] for n in names]] for m in labels}
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    grouped_barh(ax, [n.replace(" (BM25 + ", "\n(BM25 + ").replace("Dense only ", "Dense only\n") for n in names],
                 series, [BLUE, ORANGE, AQUA], errors=errors)
    ax.set_title(f"Retrieval method comparison (n = {r['data']['test']} test queries, 95% CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=3)
    save(fig, "fig_retrieval_methods")


def figure_alpha_sweep(r: dict) -> None:
    sweep = r["retrieval"]["alpha_sweep"]
    alphas = [float(a) for a in sweep]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for metric, label, color in (("hit3", "Hit@3", ORANGE), ("mrr5", "MRR@5", AQUA), ("hit1", "Hit@1", BLUE)):
        values = [sweep[a]["test"][metric] for a in sweep]
        ax.plot(alphas, values, color=color, linewidth=2, marker="o", markersize=4, label=label)
        ax.text(1.02, values[-1], f"{label} {values[-1]:.2f}", va="center", fontsize=7.5)
    best = r["retrieval"]["best_alpha_on_dev"]
    for x, text, style in ((0.5, "previous 0.5", ":"), (best, f"adopted {best}", "--")):
        ax.axvline(x, color=MUTED, linewidth=1, linestyle=style)
        ax.text(x, 1.0, text, ha="right" if x == 0.5 else "left", va="top", fontsize=7.5, color=MUTED)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.4, 1.01)
    ax.set_xlabel("alpha  (0 = BM25 only, 1 = dense only)")
    ax.set_title("Hybrid weight sweep on the test split")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    save(fig, "fig_alpha_sweep")


def figure_confidence_distribution(r: dict) -> None:
    rows = r["confidence"]["test_distributions"]
    groups = [
        ("Retrieved the right document", [x["production"] for x in rows if x["in_scope"] and x["correct"]]),
        ("Retrieved the wrong document", [x["production"] for x in rows if x["in_scope"] and not x["correct"]]),
        ("Off-topic question", [x["production"] for x in rows if not x["in_scope"]]),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 4.6), sharex=True)
    bins = [round(0.30 + i * 0.025, 3) for i in range(29)]
    for ax, (title, values) in zip(axes, groups):
        ax.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=0.8)
        ax.axvline(0.55, color="#d03b3b", linewidth=1.5)
        ax.set_title(f"{title}  (n = {len(values)}, lowest = {min(values):.2f})", fontsize=8.5, fontweight="normal")
        ax.set_ylabel("queries", color=MUTED, fontsize=8)
        ax.tick_params(length=0)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].text(0.545, axes[0].get_ylim()[1] * 0.85, "escalation threshold 0.55\n(nothing falls below it)",
                 ha="right", va="top", fontsize=7.5, color="#d03b3b")
    axes[-1].set_xlabel("confidence score with a live LLM (0.6 x retrieval + 0.4 x 0.75)")
    fig.suptitle("The current confidence score never triggers escalation", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_confidence_distribution")


def figure_confidence_signals(r: dict) -> None:
    auc = r["confidence"]["signal_auc_on_test"]
    names = list(auc)
    series = {
        "Is the top document the right one?": [auc[n]["retrieved_right_document"] for n in names],
        "Is the question in scope at all?": [auc[n]["in_scope_vs_off_topic"] for n in names],
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    grouped_barh(ax, names, series, [BLUE, ORANGE])
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=":", label="chance (0.5)")
    ax.set_title("How well each signal separates good from bad cases (ROC AUC)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.1), ncol=3, fontsize=8)
    save(fig, "fig_confidence_signals")


def figure_threshold_tradeoff(r: dict) -> None:
    curves = r["confidence"]["threshold_curves_on_test"]
    chosen = (("Production score (relative)", BLUE), ("Cosine similarity of top doc", ORANGE),
              ("Calibrated model (cosine, BM25, margin)", AQUA))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for name, color in chosen:
        points = [p for p in curves[name] if p["escalation_rate"] <= 0.6]
        ax.plot([p["escalation_rate"] for p in points], [p["answered_accuracy"] for p in points],
                color=color, linewidth=2, label=name)
    base = r["confidence"]["base_rate_correct_on_test"]
    ax.axhline(base, color=MUTED, linewidth=1, linestyle=":")
    ax.text(0.6, base + 0.004, f"answer everything: {base:.0%}", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_xlabel("share of queries escalated")
    ax.set_ylabel("top document correct among answered")
    ax.set_title("Escalation trade-off, if a threshold could be placed anywhere")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, "fig_escalation_tradeoff")


def figure_latency() -> None:
    files = sorted(RESULTS.glob("latency_live_default_*.json")), sorted(RESULTS.glob("latency_live_low_effort_*.json"))
    if not all(files):
        print("latency results missing, skipping")
        return
    runs = {"Default reasoning effort": load(files[0][-1].name), "Low reasoning effort": load(files[1][-1].name)}
    languages = ["English", "Hindi"]
    series = {k: [v["cases"][lang]["mean"] for lang in languages] for k, v in runs.items()}
    p95 = {k: [v["cases"][lang]["p95"] for lang in languages] for k, v in runs.items()}
    n = {lang: runs["Default reasoning effort"]["cases"][lang]["n_clean"] for lang in languages}
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    grouped_barh(ax, [f"{lang} (n = {n[lang]})" for lang in languages], series, [BLUE, ORANGE], fmt="{:.2f} s",
                 xmax=7.6, inside=True)
    for k, label in enumerate(series):
        for i, value in enumerate(p95[label]):
            y = i - 0.4 + 0.4 * (k + 0.5)
            ax.plot([value], [y], marker="|", markersize=11, color=INK, markeredgewidth=1.6)
    ax.axvline(3.0, color="#d03b3b", linewidth=1.5)
    ax.text(3.08, 0.5, "PR-1 limit: 3 s", color="#d03b3b", fontsize=8, va="center")
    ax.set_xlabel("end-to-end seconds, live LLM  (bar = mean, tick = 95th percentile)")
    ax.set_title("Response time on the deployed stack")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=2)
    save(fig, "fig_latency")


def figure_intent() -> None:
    path = RESULTS / "intent_classifier_eval.json"
    if not path.exists():
        print("intent results missing, skipping")
        return
    r = json.loads(path.read_text(encoding="utf-8"))
    intents = list(r["results"]["keyword"]["test"]["per_intent"])
    series = {label: [r["results"][key]["test"]["per_intent"][i]["f1"] for i in intents]
              for key, label in (("keyword", "Keyword rules"), ("learned", "Learned (TF-IDF + LogReg)"), ("hybrid", "Hybrid"))}
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    grouped_barh(ax, [i.replace("_", " ") for i in intents], series, [BLUE, ORANGE, AQUA])
    ax.set_title(f"Intent classification F1 by intent (n = {r['data']['test']} test queries)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=3)
    save(fig, "fig_intent_f1")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0))
    for ax, key, title in ((axes[0], "keyword", "Keyword rules"), (axes[1], "hybrid", "Hybrid")):
        matrix = r["results"][key]["test"]["confusion_matrix"]["rows_are_gold_columns_are_predicted"]
        shares = [[v / max(1, sum(row)) for v in row] for row in matrix]
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                if value:
                    ax.text(j, i, value, ha="center", va="center", fontsize=7.5,
                            color="white" if shares[i][j] > 0.55 else INK)
        labels = [i.replace("_", " ") for i in intents]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if key == "keyword" else [], fontsize=7.5)
        ax.set_title(f"{title}  (accuracy {r['results'][key]['test']['accuracy']:.0%})")
        ax.set_xlabel("predicted")
        ax.tick_params(length=0)
    axes[0].set_ylabel("actual")
    fig.tight_layout()
    save(fig, "fig_intent_confusion")


def main() -> None:
    retrieval = load("retrieval_eval.json")
    figure_retrieval_methods(retrieval)
    figure_alpha_sweep(retrieval)
    figure_confidence_distribution(retrieval)
    figure_confidence_signals(retrieval)
    figure_threshold_tradeoff(retrieval)
    figure_latency()
    figure_intent()


if __name__ == "__main__":
    main()
