"""Estudo retrospectivo de limiares de um artefato fixo, sem fit ou promoção."""

import argparse
import base64
import hashlib
import html
import json
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, fisher_exact, ks_2samp, mannwhitneyu
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from fraud_detection.config import FEATURES, PROJECT_ROOT, TrainingConfig
from fraud_detection.data import CreditCardDataset
from fraud_detection.evaluation import FraudEvaluator

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHA = 0.05
GRID = np.arange(1, 100, dtype=float) / 100
CAPS = (0.0001, 0.0005, 0.001)
SEED = 20261116


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def holm(pvalues):
    """Controle familiar de erro tipo I, incluindo empates, na ordem original."""
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues, kind="stable")
    result = np.empty(len(pvalues))
    adjusted = np.maximum.accumulate(pvalues[order] * np.arange(len(pvalues), 0, -1))
    result[order] = np.minimum(1, adjusted)
    return result


def upper_cp(errors, total, alpha=ALPHA):
    """Limite superior unilateral exato de Clopper-Pearson."""
    errors = np.asarray(errors)
    return np.where(errors == total, 1.0, beta.ppf(1 - alpha, errors + 1, total - errors))


def rate_ci(errors, total):
    interval = binomtest(int(errors), int(total)).proportion_ci(method="exact")
    return [float(interval.low), float(interval.high)]


def operating_table(labels, scores, thresholds=GRID):
    labels, scores = np.asarray(labels), np.asarray(scores)
    negatives, positives = np.sort(scores[labels == 0]), np.sort(scores[labels == 1])
    fp = len(negatives) - np.searchsorted(negatives, thresholds, side="left")
    tp = len(positives) - np.searchsorted(positives, thresholds, side="left")
    result = pd.DataFrame({"threshold": thresholds, "fp": fp, "tp": tp})
    result["tn"], result["fn"] = len(negatives) - fp, len(positives) - tp
    result["fpr"], result["fnr"] = fp / len(negatives), result.fn / len(positives)
    result["recall"] = tp / len(positives)
    result["precision"] = np.divide(
        tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0
    )
    return result


def choose_policies(table, negative_count):
    """Grade pré-fixada e Bonferroni sobre 99 limiares × 3 metas, antes da auditoria."""
    table = table.copy()
    multiplicity = len(GRID) * len(CAPS)
    table["fpr_upper_simultaneous"] = upper_cp(
        table.fp.to_numpy(), negative_count, ALPHA / multiplicity
    )
    strict = table.sort_values(["fp", "fn", "threshold"]).iloc[0]
    policies = [
        {
            "policy": "FP primeiro",
            "cap": None,
            "threshold": float(strict.threshold),
            "status": "empirical_lexicographic",
        }
    ]
    for cap in CAPS:
        suffix = f"{cap:.4f}"
        p = np.array(
            [binomtest(int(k), negative_count, cap, alternative="less").pvalue for k in table.fp]
        )
        table[f"p_fpr_{suffix}"] = p
        table[f"p_bonferroni_{suffix}"] = np.minimum(p * multiplicity, 1)
        feasible = table.loc[table[f"p_bonferroni_{suffix}"] <= ALPHA]
        name = f"FPR < {cap * 100:g}%"
        if feasible.empty:
            policies.append(
                {"policy": name, "cap": cap, "threshold": None, "status": "insufficient_evidence"}
            )
        else:
            # Dentro do orçamento comprovado, minimizar FN; desempatar por FP e limiar.
            chosen = feasible.sort_values(["fn", "fp", "threshold"]).iloc[0]
            policies.append(
                {
                    "policy": name,
                    "cap": cap,
                    "threshold": float(chosen.threshold),
                    "status": "selected",
                }
            )
    return policies, table


def paired_test(labels, scores, candidate, baseline, label):
    """McNemar binomial exato unilateral, separado por classe real."""
    selected = np.asarray(labels) == label
    predicted = np.asarray(scores)[selected] >= candidate
    original = np.asarray(scores)[selected] >= baseline
    new_error = predicted != bool(label)
    old_error = original != bool(label)
    improved = int((old_error & ~new_error).sum())
    worsened = int((~old_error & new_error).sum())
    discordant = improved + worsened
    p = binomtest(improved, discordant, 0.5, alternative="greater").pvalue if discordant else 1
    return {
        "improved": improved,
        "worsened": worsened,
        "discordant": discordant,
        "p_value": float(p),
    }


def unique_holdouts(split):
    """Retira features vistas no treino e repetições entre/na validação e auditoria."""

    def keys(frame):
        return pd.util.hash_pandas_object(frame[FEATURES], index=False)

    train_keys, valid_keys, test_keys = keys(split.train), keys(split.valid), keys(split.test)
    valid_mask = ~valid_keys.isin(set(train_keys)) & ~valid_keys.duplicated()
    test_mask = ~test_keys.isin(set(train_keys) | set(valid_keys)) & ~test_keys.duplicated()
    return split.valid.loc[valid_mask], split.test.loc[test_mask]


def exploratory(frame, output):
    counts = frame.Class.value_counts().sort_index()
    summary = {
        "rows": len(frame),
        "columns": len(frame.columns),
        "legitimate": int(counts[0]),
        "fraud": int(counts[1]),
        "prevalence": float(counts[1] / len(frame)),
        "prevalence_ci95": rate_ci(counts[1], len(frame)),
        "missing_cells": int(frame.isna().sum().sum()),
        "non_finite_cells": int((~np.isfinite(frame.to_numpy())).sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "negative_amount": int((frame.Amount < 0).sum()),
        "negative_time": int((frame.Time < 0).sum()),
        "hours": float(frame.Time.max() / 3600),
    }
    frame.groupby("Class")[FEATURES].describe().to_csv(output / "descriptive_by_class.csv")
    frame.isna().sum().to_csv(output / "missing_values.csv", header=["missing"])
    records = []
    for feature in FEATURES:
        positive = frame.loc[frame.Class == 1, feature].to_numpy()
        negative = frame.loc[frame.Class == 0, feature].to_numpy()
        test = mannwhitneyu(positive, negative, alternative="two-sided", method="asymptotic")
        records.append(
            {
                "feature": feature,
                "fraud_median": float(np.median(positive)),
                "legitimate_median": float(np.median(negative)),
                "u": float(test.statistic),
                "p_value": float(test.pvalue),
                "rank_biserial": float(2 * test.statistic / (len(positive) * len(negative)) - 1),
            }
        )
    features = pd.DataFrame(records)
    features["p_holm"] = holm(features.p_value)
    features["abs_effect"] = features.rank_biserial.abs()
    features = features.sort_values("abs_effect", ascending=False)
    features.to_csv(output / "feature_hypotheses.csv", index=False)
    # Sensibilidade da EDA a linhas repetidas, sem modificar dados ou modelos originais.
    distinct = frame.drop_duplicates()
    sensitivity = []
    for feature in FEATURES:
        a, b = (distinct.loc[distinct.Class == c, feature].to_numpy() for c in (1, 0))
        test = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
        sensitivity.append(
            {
                "feature": feature,
                "p_value": float(test.pvalue),
                "rank_biserial": float(2 * test.statistic / (len(a) * len(b)) - 1),
            }
        )
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity["p_holm"] = holm(sensitivity.p_value)
    sensitivity.to_csv(output / "feature_hypotheses_without_duplicates.csv", index=False)
    day = (frame.Time >= 86400).astype(int)
    contingency = pd.crosstab(day, frame.Class).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    time_test = fisher_exact(contingency.to_numpy())
    summary["day_class_counts"] = contingency.to_numpy().tolist()
    summary["day_prevalence_fisher_p"] = float(time_test.pvalue)
    shift = []
    for feature in FEATURES:
        result = ks_2samp(
            frame.loc[day == 0, feature], frame.loc[day == 1, feature], method="asymp"
        )
        shift.append(
            {
                "feature": feature,
                "ks_statistic": float(result.statistic),
                "p_value": float(result.pvalue),
            }
        )
    shift = pd.DataFrame(shift)
    shift["p_holm"] = holm(shift.p_value)
    shift.sort_values("ks_statistic", ascending=False).to_csv(
        output / "temporal_shift.csv", index=False
    )
    return summary, features, shift


def bootstrap_selection(labels, scores, repeats):
    """Bootstrap estratificado dos scores fixos; não simula incerteza de um retreino."""
    rng = np.random.default_rng(SEED)
    labels, scores = np.asarray(labels), np.asarray(scores)
    support = np.unique(scores)
    counts = [np.array([(scores[labels == c] == v).sum() for v in support]) for c in (0, 1)]
    positive_at = support[:, None] >= GRID[None, :]
    max_fp = {}
    multiplicity = len(GRID) * len(CAPS)
    for cap in CAPS:
        admissible = [
            k
            for k in range(int(counts[0].sum() * cap) + 1)
            if binomtest(k, int(counts[0].sum()), cap, alternative="less").pvalue
            <= ALPHA / multiplicity
        ]
        max_fp[cap] = max(admissible) if admissible else -1
    rows = []
    for repeat in range(repeats):
        sampled = [rng.multinomial(int(c.sum()), c / c.sum()) for c in counts]
        fp, tp = (sample @ positive_at for sample in sampled)
        fn = int(counts[1].sum()) - tp
        strict = np.lexsort((GRID, fn, fp))[0]
        rows.append({"repeat": repeat, "policy": "FP primeiro", "threshold": GRID[strict]})
        for cap in CAPS:
            feasible = np.flatnonzero(fp <= max_fp[cap])
            index = (
                feasible[np.lexsort((GRID[feasible], fp[feasible], fn[feasible]))[0]]
                if len(feasible)
                else None
            )
            rows.append(
                {
                    "repeat": repeat,
                    "policy": f"FPR < {cap * 100:g}%",
                    "threshold": float(GRID[index]) if index is not None else np.nan,
                }
            )
    return pd.DataFrame(rows)


def policy_evaluation(labels, scores, policies):
    records, hypotheses, comparisons = [], [], []
    for policy in policies:
        threshold = policy["threshold"]
        if threshold is None:
            continue
        row = operating_table(labels, scores, np.array([threshold])).iloc[0].to_dict()
        n0, n1 = int(row["fp"] + row["tn"]), int(row["tp"] + row["fn"])
        for key in ("fp", "fn", "tp", "tn"):
            row[key] = int(row[key])
        row.update(policy)
        row["fpr_ci95"] = rate_ci(row["fp"], n0)
        row["fnr_ci95"] = rate_ci(row["fn"], n1)
        row["recall_ci95"] = rate_ci(row["tp"], n1)
        row["fpr_upper95_one_sided"] = float(upper_cp(row["fp"], n0))
        records.append(row)
        for cap in CAPS:
            hypotheses.append(
                {
                    "policy": policy["policy"],
                    "threshold": threshold,
                    "cap": cap,
                    "fp": row["fp"],
                    "n_legitimate": n0,
                    "p_value": float(binomtest(row["fp"], n0, cap, alternative="less").pvalue),
                }
            )
        for baseline in (0.5, 0.9):
            for label, error in ((0, "FP"), (1, "FN")):
                comparisons.append(
                    {
                        "policy": policy["policy"],
                        "threshold": threshold,
                        "baseline": baseline,
                        "error": error,
                        **paired_test(labels, scores, threshold, baseline, label),
                    }
                )
    hypotheses, comparisons = pd.DataFrame(hypotheses), pd.DataFrame(comparisons)
    hypotheses["p_holm"] = holm(hypotheses.p_value)
    comparisons["p_holm"] = holm(comparisons.p_value)
    return records, hypotheses, comparisons


def figures(frame, labels, scores, table, policies, bootstrap, features, output):
    plt.rcParams.update(
        {"figure.dpi": 140, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    paths = []

    def save(fig, name):
        path = output / name
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = frame.Class.value_counts().sort_index()
    axes[0].bar(["Legítimas", "Fraudes"], counts, color=["#31688e", "#b54e43"])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Transações (escala log)")
    for i, value in enumerate(counts):
        axes[0].text(i, value, f"{value:,}", ha="center", va="bottom")
    for label, name, color in [(0, "Legítimas", "#31688e"), (1, "Fraudes", "#b54e43")]:
        axes[1].hist(
            np.log1p(frame.loc[frame.Class == label, "Amount"]),
            bins=50,
            density=True,
            histtype="step",
            label=name,
            color=color,
        )
    axes[1].set(xlabel="log(1 + Amount)", ylabel="Densidade por classe")
    axes[1].legend()
    save(fig, "01_dataset.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    top = features.head(10).iloc[::-1]
    ax.barh(top.feature, top.rank_biserial, color="#31688e")
    ax.set(xlabel="Efeito rank-biserial: fraude versus legítima (−1 a 1)", xlim=(-1, 1))
    ax.axvline(0, color="gray", linewidth=0.8)
    save(fig, "02_feature_effects.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column, title in [
        (axes[0], "fp", "Falsos positivos"),
        (axes[1], "fn", "Falsos negativos"),
    ]:
        ax.step(table.threshold, table[column], where="post", color="#31688e")
        ax.set(xlabel="Limiar (score ≥ limiar)", ylabel=title)
        for index, policy in enumerate(policies):
            if policy["threshold"] is not None:
                ax.axvline(
                    policy["threshold"],
                    linestyle="--",
                    alpha=0.5,
                    color=plt.get_cmap("tab10")(index),
                    label=f"{policy['policy']}: {policy['threshold']:.2f}",
                )
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_ylabel("Falsos positivos (escala symlog, linear até 1)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Validação sem duplicatas — escolha antes da auditoria")
    save(fig, "03_threshold_tradeoff.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, name in [(0, "Legítimas"), (1, "Fraudes")]:
        axes[0].hist(
            np.asarray(scores)[np.asarray(labels) == label],
            bins=40,
            density=True,
            histtype="step",
            label=name,
        )
    axes[0].set(xlabel="Score da Random Forest na auditoria", ylabel="Densidade (log)")
    axes[0].set_yscale("log")
    axes[0].legend()
    precision, recall, _ = precision_recall_curve(labels, scores)
    axes[1].plot(recall, precision)
    axes[1].set(xlabel="Recall", ylabel="Precisão", xlim=(0, 1), ylim=(0, 1.02))
    save(fig, "04_scores_and_precision_recall.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    for name, group in bootstrap.groupby("policy", sort=False):
        values = group.threshold.dropna()
        if len(values):
            ax.hist(values, bins=np.arange(0, 1.02, 0.02), histtype="step", label=name)
    ax.set(xlabel="Limiar selecionado com scores fixos", ylabel="Reamostragens")
    ax.legend()
    save(fig, "05_threshold_bootstrap.png")
    return paths


def pformat(value):
    return "< 1e-300 (subfluxo numérico)" if value == 0 else f"{value:.4g}"


def table_html(frame, columns=None):
    selected = frame if columns is None else frame[columns]
    return selected.to_html(index=False, border=0, float_format=lambda x: f"{x:.6g}")


def write_report(
    result, features, shift, table, audit, hypotheses, comparisons, bootstrap, images, output
):
    e = result["exploratory"]
    policy_rows = []
    for policy in result["policies"]:
        t = policy["threshold"]
        if t is None:
            policy_rows.append(
                {
                    "Política": policy["policy"],
                    "Limiar": "Não sustentado",
                    "FP validação": "—",
                    "FN validação": "—",
                    "FP auditoria": "—",
                    "FN auditoria": "—",
                    "Recall auditoria": "—",
                }
            )
        else:
            v = table.loc[np.isclose(table.threshold, t)].iloc[0]
            a = next(r for r in audit if r["policy"] == policy["policy"])
            policy_rows.append(
                {
                    "Política": policy["policy"],
                    "Limiar": f"{t:.2f}",
                    "FP validação": int(v.fp),
                    "FN validação": int(v.fn),
                    "FP auditoria": a["fp"],
                    "FN auditoria": a["fn"],
                    "Recall auditoria": f"{100 * a['recall']:.2f}%",
                }
            )
    strict = audit[0]
    baseline = pd.DataFrame(result["audit_baselines"])
    original_baseline = next(row for row in result["audit_baselines"] if row["threshold"] == 0.5)
    uncertainty = pd.DataFrame(
        [
            {
                "Política": a["policy"],
                "FPR observada (%)": 100 * a["fpr"],
                "IC95 FPR inferior (%)": 100 * a["fpr_ci95"][0],
                "IC95 FPR superior (%)": 100 * a["fpr_ci95"][1],
                "Recall (%)": 100 * a["recall"],
                "IC95 recall inferior (%)": 100 * a["recall_ci95"][0],
                "IC95 recall superior (%)": 100 * a["recall_ci95"][1],
            }
            for a in audit
        ]
    )
    hypothesis_display = hypotheses.copy()
    comparison_display = comparisons.copy()
    for frame in (hypothesis_display, comparison_display):
        for col in ("p_value", "p_holm"):
            frame[col] = frame[col].map(pformat)
    top = features.head(12).drop(columns=["abs_effect", "u"]).copy()
    top["p_value"], top["p_holm"] = top.p_value.map(pformat), top.p_holm.map(pformat)
    stability = []
    for name, group in bootstrap.groupby("policy", sort=False):
        values = group.threshold.dropna()
        stability.append(
            {
                "Política": name,
                "Reamostragens viáveis": len(values),
                "Total": len(group),
                "Percentil 2,5%": values.quantile(0.025),
                "Mediana": values.median(),
                "Percentil 97,5%": values.quantile(0.975),
            }
        )
    figure_html = []
    for path in images:
        encoded = base64.b64encode(path.read_bytes()).decode()
        figure_html.append(
            f'<figure><img alt="{html.escape(path.stem)}" '
            f'src="data:image/png;base64,{encoded}"></figure>'
        )
    splits = pd.DataFrame(result["partitions"])
    strict_p = hypotheses.loc[
        (hypotheses.policy == "FP primeiro") & (hypotheses.cap == CAPS[0])
    ].iloc[0]
    strict_fn_comparison = comparisons.loc[
        (comparisons.policy == "FP primeiro")
        & (comparisons.baseline == 0.9)
        & (comparisons.error == "FN")
    ].iloc[0]
    content = f"""<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Estudo de limiares da Random Forest atual</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#203044;max-width:1120px;margin:auto;
padding:32px 24px;background:#fff}}h1,h2{{line-height:1.2}}h2{{margin-top:42px}}
table{{border-collapse:collapse;font-size:13px;display:block;overflow:auto;margin:18px 0}}
th,td{{border-bottom:1px solid #dbe1e8;padding:8px 10px;text-align:left;white-space:nowrap}}
th{{background:#edf2f7}}img{{max-width:100%;height:auto}}figure{{margin:24px 0}}
.decision{{padding:20px;background:#edf4fa;border-left:5px solid #31688e}}
code{{overflow-wrap:anywhere;font-size:13px}}a{{color:#125da5}}
@media print{{body{{padding:0;font-size:11px}}h2{{break-after:avoid}}figure,table{{break-inside:avoid}}}}
</style></head><body>
<h1>Estudo estatístico de limiares da Random Forest atual</h1>
<p>Gerado em {result["generated_at"]}. Escopo: somente o artefato Random Forest existente,
sem retreino, sem alteração de limiar na API e sem promoção de modelo.</p>
<div class="decision"><strong>Conclusão para a prioridade literal FP primeiro:</strong>
o candidato é <strong>{strict["threshold"]:.2f}</strong>, selecionado na validação para minimizar
primeiro FP e depois FN na grade 0,01–0,99. Na auditoria, gerou <strong>{strict["fp"]} FP e
{strict["fn"]} FN</strong>, recall {100 * strict["recall"]:.2f}%.
Isso é uma recomendação retrospectiva para este arquivo, não garantia de zero FP em produção.
Não há evidência suficiente na seleção, após multiplicidade, para sustentar a meta mais estrita
de FPR &lt; 0,01%. Contudo, o limiar da política FP primeiro, escolhido sem usar a auditoria,
apresenta evidência retrospectiva para essa meta na auditoria
(p ajustado = {pformat(strict_p.p_holm)}). Isso não transforma a auditoria em nova etapa de
seleção. As metas 0,05% e 0,1% são comparadas abaixo.</div>

<h2>1. Identidade, integridade e reprodutibilidade</h2>
<p>Artefato: <code>{html.escape(result["model_path"])}</code><br>
SHA-256: <code>{result["model_sha256"]}</code><br>
CSV SHA-256: <code>{result["dataset_sha256"]}</code><br>
Assinatura da configuração: <code>{result["training_configuration_sha256"]}</code>.</p>
<p>O bundle CLI não contém uma versão semântica/data confiável de treino; o SHA-256 identifica
exatamente a versão analisada. Modelo: {result["model_name"]},
{result["training_configuration"]["n_estimators"]} árvores,
seed {result["training_configuration"]["random_state"]},
limiar salvo 0,5; a API tem padrão independente de 0,9. As métricas nas partições originais
foram reproduzidas antes da análise. Nenhum <code>fit</code> foi executado.
Os hashes do modelo, CSV e relatório original foram conferidos novamente ao final.</p>
<p>Ambiente: <code>{html.escape(json.dumps(result["versions"], ensure_ascii=False))}</code>.</p>

<h2>2. Exploração da base e integridade dos dados</h2>
<p>{e["rows"]:,} transações, {e["columns"]} colunas, {e["fraud"]} fraudes e
{e["legitimate"]:,} legítimas. Prevalência: {100 * e["prevalence"]:.5f}%
(IC95 exato: {100 * e["prevalence_ci95"][0]:.5f}% a
{100 * e["prevalence_ci95"][1]:.5f}%). {e["missing_cells"]} células nulas,
{e["non_finite_cells"]} não finitas, {e["negative_amount"]} Amount negativos e
{e["negative_time"]} Time negativos. Horizonte de {e["hours"]:.2f} horas.
Há <strong>{e["duplicate_rows"]} linhas duplicadas</strong> além da primeira ocorrência.</p>
{figure_html[0]}
<p>As divisões originais foram reconstruídas com a seed e proporções do treino.
Para a análise principal, retiramos da validação e da auditoria vetores de features já vistos
no treino, removemos repetições internas e, da auditoria, vetores presentes na validação.
O estimador foi mantido fixo. Isso reduz vazamento por duplicatas, mas não desfaz a escolha
histórica do vencedor na validação.</p>{table_html(splits)}

<h2>3. Hipóteses exploratórias sobre as features e o tempo</h2>
<p>Para cada uma das 30 features: H0 = mesma distribuição em fraudes e legítimas;
H1 = distribuições diferentes. Mann–Whitney U bilateral, aproximação assintótica com correção
de empates. Holm controla a família de 30 testes a 5%. Efeito rank-biserial =
2U/(n_fraude × n_legítima) − 1; sinal positivo indica valores geralmente maiores em fraudes.
Este teste não demonstra causalidade nem escolhe sozinho um limiar.</p>
{table_html(top)}{figure_html[1]}
<p>Features com p ajustado &lt; 0,05: {int((features.p_holm < ALPHA).sum())}/30.
Com uma base grande, p pequeno não implica efeito operacional relevante. Resultados completos
e sensibilidade após remover duplicatas estão nos CSVs acompanhantes. Valores numéricos
iguais a zero são apresentados como abaixo da precisão computacional, não como probabilidade nula.</p>
<p>Comparação das primeiras e últimas 24 horas: contagens [legítima, fraude]
{e["day_class_counts"]}. Teste exato de Fisher bilateral para prevalência:
p = {pformat(e["day_prevalence_fisher_p"])}. Para as distribuições das features, KS bilateral
e Holm: {int((shift.p_holm < ALPHA).sum())}/30 diferenças significativas.
Time difere mecanicamente entre os períodos e não é evidência independente de drift.
Esses testes são sinais descritivos de instabilidade temporal, não validação prospectiva.</p>

<h2>4. Como os limiares foram escolhidos</h2>
<p>Regra: sinalizar fraude se score ≥ limiar. FPR = FP/(FP+TN); FNR = FN/(TP+FN).
FPR não é a fração de alertas incorretos, que é FP/(FP+TP). As metas equivalem a
10, 50 e 100 falsos alertas por 100.000 transações <em>legítimas</em>.</p>
<p><strong>Política literal:</strong> minimizar (FP, FN) lexicograficamente na validação;
entre empates, menor limiar. Não pressupõe melhora simultânea nos dois erros.
<strong>Políticas por orçamento:</strong> primeiro exigir evidência estatística de FPR menor
que a meta e, entre candidatos admissíveis, minimizar FN, depois FP e limiar.
Essas políticas podem aceitar mais FP que o limiar 0,5 para reduzir FN; são alternativas de
negócio, não alegações de dominar o padrão nos dois erros.</p>
<p>Grade fixa de 99 limiares de 0,01 a 0,99, definida antes da auditoria. Para cada meta:
H0: FPR ≥ meta; H1: FPR &lt; meta. Teste binomial exato unilateral na fronteira da nula.
Seleção exige p × 297 ≤ 0,05 (99 limiares × 3 metas, Bonferroni), evitando escolher um
p favorável entre muitos testes. O limite superior unilateral Clopper–Pearson usa
1 − 0,05/297 de confiança. Quanto à grade, nenhum limiar contínuo fora dela foi certificado.</p>
<p>A meta de 0,01% não é sustentada nesta seleção: mesmo zero FP produz limite superior
simultâneo de {100 * result["best_possible_selection_fpr_upper"]:.5f}%, acima de 0,01%.
Não encontrar evidência não demonstra que a meta seja falsa: pode faltar tamanho amostral.</p>
{table_html(pd.DataFrame(policy_rows))}{figure_html[2]}

<h2>5. Auditoria com limiares congelados</h2>
<p>O teste original não entrou na escolha dos limiares. Depois de congelar a seleção,
calculamos as métricas nos exemplos únicos reservados. O teste já havia sido usado para
relatar métricas no treino anterior; portanto esta é uma auditoria retrospectiva, não um
novo experimento prospectivo intocado. O vencedor também foi selecionado historicamente
na validação. A correção múltipla de limiares não remove esse viés de seleção de modelo.</p>
<p>Baselines na mesma auditoria sem duplicatas:</p>{table_html(baseline)}
<p>Incerteza marginal de 95%, não simultânea, por Clopper–Pearson:</p>
{table_html(uncertainty)}
<p>ROC-AUC = {result["audit_roc_auc"]:.6f}; Average Precision =
{result["audit_average_precision"]:.6f}. Essas métricas de ranking não mudam com o limiar.</p>
{figure_html[3]}
<p>Testes binomiais para cada limiar congelado e cada meta. Holm considera toda a família
de {len(hypotheses)} testes abaixo. O p-value é calculado sob a hipótese nula e não é
a probabilidade de ela ser verdadeira. Rejeitar a nula indica evidência de FPR menor que
a meta sob as premissas; não garante desempenho futuro.</p>{table_html(hypothesis_display)}
<p>Para a política FP primeiro e meta 0,01%, p bruto = {pformat(strict_p.p_value)};
p ajustado = {pformat(strict_p.p_holm)}. A leitura correta considera p ajustado e incerteza,
mesmo quando a contagem observada de FP é pequena ou zero.
A auditoria possui mais transações legítimas e testa nove hipóteses congeladas, em vez das
297 da seleção. Isso explica por que sustenta a meta de 0,01% para o candidato já congelado,
apesar de a etapa de seleção não ter sustentado uma política dedicada a essa meta.
Não escolhemos outro limiar com base nesse resultado.</p>

<h2>6. A mudança reduz FP ou FN de forma demonstrável?</h2>
<p>Comparação pareada na auditoria, contra 0,5 (modelo salvo) e 0,9 (padrão da API).
McNemar exato unilateral por classe: H0 = melhorias e pioras igualmente prováveis entre
discordâncias; H1 = menos erros com o candidato. O binomial é condicionado às discordâncias.
Sem discordâncias, p = 1. Holm corrige a família de {len(comparisons)} comparações.
As contagens de melhorias e pioras distinguem magnitude e evidência; p &gt; 0,05 não prova
equivalência nem ausência de diferença.</p>{table_html(comparison_display)}
<p><strong>Leitura prática:</strong> contra o padrão 0,9 da API, o limiar
{strict["threshold"]:.2f} mantém {strict["fp"]} FP nesta amostra e recupera
{int(strict_fn_comparison.improved)} fraudes adicionais
(p ajustado para redução de FN = {pformat(strict_fn_comparison.p_holm)}).
Contra o limiar 0,5 do arquivo salvo, muda FP de {int(original_baseline["fp"])} para
{strict["fp"]} e FN de {int(original_baseline["fn"])} para {strict["fn"]};
nesta versão, a redução de FP tem apenas duas discordâncias e não é estatisticamente significativa.
Não há melhora simultânea demonstrada sobre 0,5.</p>

<h2>7. Estabilidade do limiar com o modelo atual</h2>
<p>{result["bootstrap_repeats"]} reamostragens estratificadas da validação, seed {SEED},
mantendo o estimador e os scores fixos. A seleção é repetida com a mesma correção.
Percentis são descritivos da instabilidade condicional da política; não são um intervalo
de confiança formal do limiar ótimo, não garantem FPR e não estimam o efeito do retreino.</p>
{table_html(pd.DataFrame(stability))}{figure_html[4]}
<p>O máximo observado dos scores legítimos é instável. Por isso, zero FP na validação
não implica zero FP em outros dados. A regra dos três (aproximada) e o limite exato mostram
que há uma taxa positiva compatível com zero erros observados.
O bootstrap empírico não pode inventar uma cauda de scores acima do maior valor observado;
ele tende a subestimar eventos extremos ainda não vistos.</p>

<h2>8. O que acontece se eu retreinar o modelo?</h2>
<p><strong>O limiar pertence à versão do modelo, à população e à política de erro.</strong>
Um retreino pode mudar as árvores, o ranking e a escala dos scores. O limiar pode subir,
descer ou permanecer numericamente igual; isso não é previsível pelos p-values desta
versão. Manter {strict["threshold"]:.2f} ou qualquer outro valor automaticamente não preserva
FPR ou recall.</p>
<p>Se dados, versões de bibliotecas, hiperparâmetros, seed e condições determinísticas forem
idênticos, o estimador e os scores podem ser reproduzidos, e o limiar permanecer igual.
Com novos dados ou mudanças de distribuição/calibração, é necessário repetir a seleção
e os testes. Nenhum retreino foi realizado neste estudo; o bootstrap acima não substitui
esse experimento.</p>
<ol><li>Salvar o novo artefato e sua identificação/hash, sem sobrescrever o atual.</li>
<li>Separar dados de treino, seleção do modelo, calibração do limiar e auditoria final;
preferir separação temporal e por entidade quando houver identificadores.</li>
<li>Definir previamente o orçamento de FPR e a tolerância de FN; repetir testes e correções.</li>
<li>Auditar o novo par modelo + limiar em dados rotulados novos; comparar de forma pareada
quando os mesmos exemplos forem usados.</li>
<li>Versionar também política, limiar, hashes dos dados, contagens, intervalos e p-values;
promover somente após aprovação, com rollback e acompanhamento de FPR/recall após maturação dos rótulos.</li></ol>

<h2>9. Limites e decisão operacional</h2>
<p>Para a preferência literal de reduzir FP antes de FN, o candidato é
<strong>{strict["threshold"]:.2f}</strong> nesta versão. Para orçamentos tolerados de 0,05%
ou 0,1%, a tabela fornece outros candidatos com mais detecção, sem tratá-los como
melhora simultânea nos dois erros. Não existe um limiar único dedutível só do p-value.
O orçamento é decisão de negócio; testes quantificam evidência e incerteza.</p>
<p>Dados observacionais de aproximadamente dois dias, rótulos históricos e ausência de
identificadores de cartão impedem confirmar independência entre transações. Os testes
binomiais e rankeados supõem observações independentes e distribuição estável; repetição
por cliente pode tornar os p-values otimistas. A deduplicação não resolve dependência
por entidade nem viés histórico de seleção. Resultados devem ser tratados como evidência
retrospectiva, sem certificação prospectiva de FPR. A análise não estima custos monetários
nem calibração probabilística; score 0,9 não significa automaticamente 90% de risco.</p>
<p>Nenhum teste ou limiar foi atribuído aos outros cinco modelos: suas métricas agregadas
não permitem reconstruir scores individuais. Eles ficaram fora do escopo conforme solicitado.
Nenhuma configuração de serving foi alterada.</p>

<h2>10. Arquivos e reprodução</h2>
<p>Esta página HTML é autocontida e pode ser compartilhada sem imagens externas.
Os CSVs contêm estatísticas e scores dos holdouts, sem o dataset completo.
O JSON contém identidade, configurações, partições e resultados numéricos.</p>
<pre>python -m fraud_detection.threshold_analysis --bootstrap {result["bootstrap_repeats"]}</pre>
<p>Principais arquivos: <code>analysis.json</code>, <code>threshold_validation.csv</code>,
<code>audit_policies.csv</code>, <code>audit_fpr_hypotheses.csv</code>,
<code>paired_hypotheses.csv</code>, <code>feature_hypotheses.csv</code>,
<code>feature_hypotheses_without_duplicates.csv</code>, <code>temporal_shift.csv</code>,
<code>bootstrap_thresholds.csv</code>, <code>holdout_scores.csv</code> e figuras PNG.</p>
<h2>Referências metodológicas</h2>
<ul><li><a href="https://scikit-learn.org/stable/modules/classification_threshold.html">
scikit-learn: separação entre estimador e limiar e cuidado com reutilização de dados.</a></li>
<li><a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html">
SciPy: teste binomial exato e intervalos de proporção.</a></li>
<li><a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html">
SciPy: Mann–Whitney, hipóteses e tratamento de empates.</a></li></ul>
</body></html>"""
    (output / "report.html").write_text(content, encoding="utf-8")


def run(data_path, model_path, metrics_path, output, bootstrap_repeats=1000):
    output.mkdir(parents=True, exist_ok=True)
    original_hashes = {
        str(path.resolve()): digest(path) for path in (data_path, model_path, metrics_path)
    }
    historical = json.loads(metrics_path.read_text())
    options = dict(historical["config"])
    options.update(data_path=data_path, output_dir=output, models=tuple(options["models"]))
    config = TrainingConfig(**options)
    model = joblib.load(model_path)
    if model.name != "random_forest" or historical["best_model"] != model.name:
        raise ValueError("Este estudo exige o Random Forest vencedor e suas métricas originais.")
    frame = CreditCardDataset().load(data_path)
    split = CreditCardDataset().split(frame, config)
    original_valid_scores = model.predict_proba(split.valid)
    original_test_scores = model.predict_proba(split.test)
    for name, actual, expected in [
        (
            "validation",
            FraudEvaluator(config.threshold).evaluate(split.valid.Class, original_valid_scores),
            historical["models"][model.name]["validation"],
        ),
        (
            "test",
            FraudEvaluator(config.threshold).evaluate(split.test.Class, original_test_scores),
            historical["test"],
        ),
    ]:
        for key, value in expected.items():
            if not np.allclose(actual[key], value, rtol=1e-9, atol=1e-12):
                raise ValueError(f"Artefato/dados não reproduzem {name}.{key}: pare a análise.")
    valid, audit = unique_holdouts(split)
    valid_scores = (
        pd.Series(original_valid_scores, index=split.valid.index).loc[valid.index].to_numpy()
    )
    audit_scores = (
        pd.Series(original_test_scores, index=split.test.index).loc[audit.index].to_numpy()
    )
    # Escolher somente na validação. Auditoria nunca retroalimenta a seleção.
    policies, table = choose_policies(
        operating_table(valid.Class, valid_scores), int((valid.Class == 0).sum())
    )
    table.to_csv(output / "threshold_validation.csv", index=False)
    audit_records, hypotheses, comparisons = policy_evaluation(audit.Class, audit_scores, policies)
    pd.DataFrame(audit_records).to_csv(output / "audit_policies.csv", index=False)
    hypotheses.to_csv(output / "audit_fpr_hypotheses.csv", index=False)
    comparisons.to_csv(output / "paired_hypotheses.csv", index=False)
    score_rows = pd.concat(
        [
            pd.DataFrame(
                {
                    "row_index": part.index,
                    "partition": name,
                    "Class": part.Class.to_numpy(),
                    "score": scores,
                }
            )
            for name, part, scores in [
                ("validation_unique", valid, valid_scores),
                ("audit_unique", audit, audit_scores),
            ]
        ],
        ignore_index=True,
    )
    score_rows.to_csv(output / "holdout_scores.csv", index=False)
    summary, features, shift = exploratory(frame, output)
    boot = bootstrap_selection(valid.Class, valid_scores, bootstrap_repeats)
    boot.to_csv(output / "bootstrap_thresholds.csv", index=False)
    partitions = []
    for name, part in [
        ("train_original", split.train),
        ("validation_original", split.valid),
        ("test_original", split.test),
        ("validation_unique", valid),
        ("audit_unique", audit),
    ]:
        partitions.append(
            {
                "partition": name,
                "rows": len(part),
                "legitimate": int((part.Class == 0).sum()),
                "fraud": int(part.Class.sum()),
            }
        )
    baselines = []
    for threshold in (0.5, 0.9):
        row = operating_table(audit.Class, audit_scores, np.array([threshold])).iloc[0].to_dict()
        baselines.append(row)
    results = {
        "generated_at": datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
        "model_path": str(model_path.resolve()),
        "model_name": model.name,
        "model_sha256": digest(model_path),
        "dataset_sha256": digest(data_path),
        "training_metrics_sha256": digest(metrics_path),
        "analysis_code_sha256": digest(Path(__file__)),
        "training_configuration_sha256": hashlib.sha256(
            json.dumps(historical["config"], sort_keys=True).encode()
        ).hexdigest(),
        "training_configuration": historical["config"],
        "versions": {
            "python": platform.python_version(),
            **{
                name: version(name)
                for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib")
            },
        },
        "partitions": partitions,
        "exploratory": summary,
        "policies": policies,
        "audit_baselines": baselines,
        "audit_policies": audit_records,
        "audit_roc_auc": float(roc_auc_score(audit.Class, audit_scores)),
        "audit_average_precision": float(average_precision_score(audit.Class, audit_scores)),
        "alpha": ALPHA,
        "caps": CAPS,
        "grid": GRID.tolist(),
        "seed": SEED,
        "bootstrap_repeats": bootstrap_repeats,
        "best_possible_selection_fpr_upper": float(
            upper_cp(0, int((valid.Class == 0).sum()), ALPHA / (len(GRID) * len(CAPS)))
        ),
    }
    images = figures(frame, audit.Class, audit_scores, table, policies, boot, features, output)
    write_report(
        results,
        features,
        shift,
        table,
        audit_records,
        hypotheses,
        comparisons,
        boot,
        images,
        output,
    )
    for path, checksum in original_hashes.items():
        if digest(path) != checksum:
            raise RuntimeError(f"Arquivo original mudou durante o estudo: {path}")
    results["original_files_unchanged"] = True
    (output / "analysis.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/raw/creditcard.csv")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "artifacts/model.joblib")
    parser.add_argument("--metrics", type=Path, default=PROJECT_ROOT / "artifacts/metrics.json")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap deve ser positivo")
    output = args.output or PROJECT_ROOT / "reports/threshold_analysis" / digest(args.model)[:12]
    result = run(args.data, args.model, args.metrics, output, args.bootstrap)
    print(
        json.dumps(
            {
                "report": str((output / "report.html").resolve()),
                "policies": result["policies"],
                "audit": result["audit_policies"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
