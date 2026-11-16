from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fraud_detection.config import FEATURES, TARGET


class ExploratoryAnalysis:
    """Exporta as análises do notebook como tabelas e figuras sem Jupyter."""

    def run(self, frame, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        frame = frame.copy()
        # Hour é apenas exploratória; não altera as 30 features do treinamento.
        frame["Hour"] = np.floor(frame["Time"] / 3600).astype(int)
        frame.describe().to_csv(output_dir / "summary.csv")
        frame.isna().sum().to_csv(output_dir / "missing_values.csv", header=["missing"])
        frame.groupby(TARGET)["Amount"].describe().to_csv(output_dir / "amount_by_class.csv")
        hourly = frame.groupby(["Hour", TARGET])["Amount"].agg(
            ["min", "max", "count", "sum", "mean", "median", "var"]
        )
        hourly.to_csv(output_dir / "hourly_statistics.csv")
        frame.corr().to_csv(output_dir / "correlation.csv")

        def save(fig, name):
            fig.tight_layout()
            fig.savefig(output_dir / name, dpi=120)
            plt.close(fig)

        fig, ax = plt.subplots()
        frame[TARGET].value_counts().sort_index().plot.bar(ax=ax)
        ax.set(xlabel="Class (0: legítima; 1: fraude)", ylabel="Transações")
        save(fig, "class_distribution.png")

        fig, axes = plt.subplots(3, 2, figsize=(14, 12))
        for ax, metric in zip(axes.flat, ("sum", "count", "mean", "max", "median", "min")):
            hourly[metric].unstack(TARGET).plot(ax=ax, title=metric)
        save(fig, "hourly_amount.png")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, fliers in zip(axes, (True, False)):
            frame.boxplot(column="Amount", by=TARGET, ax=ax, showfliers=fliers)
        fig.suptitle("Valor por classe")
        save(fig, "amount_boxplot.png")

        fig, ax = plt.subplots()
        fraud = frame.loc[frame[TARGET] == 1]
        ax.scatter(fraud["Time"], fraud["Amount"], s=5, alpha=0.5, color="red")
        ax.set(xlabel="Time (s)", ylabel="Amount", title="Transações fraudulentas")
        save(fig, "fraud_amount.png")

        fig, ax = plt.subplots(figsize=(13, 11))
        corr = frame.corr()
        image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
        ax.set_yticks(range(len(corr)), corr.columns)
        fig.colorbar(image, ax=ax)
        save(fig, "correlation.png")

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, feature in zip(axes.flat, ("V20", "V7", "V2", "V5")):
            for label in (0, 1):
                group = frame.loc[frame[TARGET] == label]
                # Limita somente o desenho; todas as linhas entram nas estatísticas e treino.
                sample = group.sample(min(len(group), 5000), random_state=2018)
                ax.scatter(sample[feature], sample["Amount"], s=2, alpha=0.3, label=label)
                if group[feature].nunique() > 1:
                    coefficients = np.polyfit(group[feature], group["Amount"], 1)
                    x = np.array([group[feature].min(), group[feature].max()])
                    ax.plot(x, np.polyval(coefficients, x))
            ax.set(xlabel=feature, ylabel="Amount")
            ax.legend()
        save(fig, "amount_relationships.png")

        fig, axes = plt.subplots(8, 4, figsize=(16, 26))
        for ax, feature in zip(axes.flat, FEATURES + ["Hour"]):
            for label in (0, 1):
                values = frame.loc[frame[TARGET] == label, feature]
                ax.hist(values, bins=40, density=True, histtype="step", label=label)
            ax.set_title(feature)
            ax.legend(fontsize=7)
        axes.flat[-1].set_visible(False)
        save(fig, "feature_distributions.png")
