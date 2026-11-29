"""
PolluCarc-MFSE Reproduction & Benchmarking Pipeline (Iteration 2)
Reference: Zi, Chu & Li, J. Chem. Inf. Model. 2026, 66, 10702-10719.

Pipeline Overview:
1. Featurizes 2,356 compounds into the 6 physicochemical RDKit descriptors (Paper Sec. 2.2).
2. Evaluates 4 base classifiers (KNN, Random Forest, Logistic Regression, SVM) and
   2 ensembles (Soft Voting, Stacking) using:
   - Stratified 80/20 Hold-Out Split (1,884 train / 472 test, random_state=42)
   - 5-Fold Nested Stratified Cross-Validation across all 2,356 compounds (mean +/- SD)
3. Evaluates models strictly using the 5 classification metrics taught in class
   (AUC, Accuracy, F1, Sensitivity/Recall, Specificity) plus Confusion Matrices.
4. Benchmarks results against the authors' published fingerprint models, screens 179
   unknown petrochemical pollutants (GB 31571-2015), generates publication figures
   (including visual comparison plots).
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

# Configuration & Constants
SEED = 42
N_FOLDS = 5
TUNE_FOLDS = 5
OUTDIR = "results"
os.makedirs(OUTDIR, exist_ok=True)

DATA_FILE = "carcinogenicity_dataset.csv"
UNKNOWN_FILE = "TZJ179.csv"
AUTHOR_PRED_FILE = "TZJ179_predictions.csv"

DESCRIPTOR_NAMES = ["MolWt", "TPSA", "NumHDonors", "NumHAcceptors", "MolLogP", "MolMR"]
METRICS = ["AUC", "Accuracy", "F1", "Sensitivity", "Specificity"]
SINGLE_MODELS = ["KNN", "RandomForest", "LogisticRegression", "SVM"]
ALL_MODELS = SINGLE_MODELS + ["VotingEnsemble", "StackingEnsemble"]

PAPER_RESULTS = {
    "KNN":                (0.7714, 0.7521, 0.8340, 0.8963, 0.4236),
    "RandomForest":       (0.7952, 0.7564, 0.8456, 0.9604, 0.2917),
    "LogisticRegression": (None,   None,   None,   None,   None),
    "SVM":                (0.7725, 0.7585, 0.8455, 0.9512, 0.3194),
    "VotingEnsemble":     (0.7933, 0.7627, 0.8418, 0.9085, 0.4306),
    "StackingEnsemble":   (0.7939, 0.7606, 0.8428, 0.9238, 0.3889),
}
PAPER_MFSE = (0.8060, 0.7691, 0.8497, 0.9390, 0.3819)


def featurise(smiles_list):
    rows, valid_indices = [], []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        rows.append([
            Descriptors.MolWt(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.MolLogP(mol),
            Descriptors.MolMR(mol),
        ])
        valid_indices.append(idx)
    return np.array(rows, dtype=float), valid_indices


def evaluate(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    se = tp / (tp + fn) if (tp + fn) else 0.0
    sp = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "AUC": roc_auc_score(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Sensitivity": se,
        "Specificity": sp,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


def score_model(model, X, y):
    return evaluate(y, model.predict(X), model.predict_proba(X)[:, 1])


def get_model_zoo():
    def make_pipe(clf):
        return Pipeline([("sc", StandardScaler()), ("clf", clf)])
    return {
        "KNN": (
            make_pipe(KNeighborsClassifier()),
            {"clf__n_neighbors": [3, 5, 7, 11], "clf__weights": ["uniform", "distance"]},
        ),
        "RandomForest": (
            make_pipe(RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)),
            {"clf__max_depth": [5, 10, None], "clf__min_samples_leaf": [1, 3]},
        ),
        "LogisticRegression": (
            make_pipe(LogisticRegression(max_iter=2000, random_state=SEED)),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "SVM": (
            make_pipe(SVC(probability=False, random_state=SEED)),
            [
                {"clf__kernel": ["linear"], "clf__C": [0.1, 1, 10]},
                {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.1]},
            ],
        ),
    }


def tune_base_model(name, X_train, y_train):
    pipeline, param_grid = get_model_zoo()[name]
    search = GridSearchCV(pipeline, param_grid, cv=TUNE_FOLDS, scoring="roc_auc", n_jobs=-1)
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    if name == "SVM":
        best_model.set_params(clf__probability=True).fit(X_train, y_train)
    return best_model, search.best_params_


def fit_all_models(X_train, y_train):
    fitted, best_params = {}, {}
    for name in SINGLE_MODELS:
        fitted[name], best_params[name] = tune_base_model(name, X_train, y_train)
    base_estimators = [(name, clone(model)) for name, model in fitted.items()]
    fitted["VotingEnsemble"] = VotingClassifier(estimators=base_estimators, voting="soft", n_jobs=-1).fit(X_train, y_train)
    fitted["StackingEnsemble"] = StackingClassifier(estimators=base_estimators, final_estimator=LogisticRegression(max_iter=1000, random_state=SEED), cv=5, n_jobs=-1).fit(X_train, y_train)
    return fitted, best_params


def plot_descriptor_distributions(X, y):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, j, name in zip(axes.ravel(), range(6), DESCRIPTOR_NAMES):
        lo, hi = np.percentile(X[:, j], [0.5, 99.5])
        bins = np.linspace(lo, hi, 30)
        ax.hist(X[y == 1, j], bins=bins, alpha=0.6, density=True, color="#D55E00", label="Carcinogenic (1)")
        ax.hist(X[y == 0, j], bins=bins, alpha=0.6, density=True, color="#0072B2", label="Non-carcinogenic (0)")
        ax.set_xlabel(name, fontweight="bold")
        ax.set_ylabel("Density")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(frameon=True)
    fig.suptitle("Figure 2: Physicochemical Descriptor Distributions by Class (n = 2,356)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig2_descriptor_distributions.png", dpi=200)
    plt.close(fig)


def plot_roc_curves(curves):
    plt.figure(figsize=(7, 6.5))
    for label, (fpr, tpr, auc) in curves.items():
        plt.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontweight="bold")
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontweight="bold")
    plt.title("Figure 3: Hold-Out Test Set ROC Curves (n = 472)", fontsize=12, fontweight="bold")
    plt.legend(fontsize=9, loc="lower right", frameon=True)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/fig3_roc_curves.png", dpi=200)
    plt.close()


def plot_metric_heatmap(df):
    data = df[METRICS].values.astype(float)
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    im = ax.imshow(data, cmap="Blues", vmin=0.25, vmax=0.95, aspect="auto")
    ax.set_xticks(range(len(METRICS)), METRICS, rotation=25, ha="right", fontweight="bold")
    ax.set_yticks(range(len(df)), df.index, fontsize=10, fontweight="bold")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.4f}", ha="center", va="center", fontsize=9,
                    color="white" if data[i, j] > 0.62 else "black", fontweight="bold")
    fig.colorbar(im, ax=ax, label="Metric Score")
    ax.set_title("Figure 4: Hold-Out Test Performance Heatmap Across 5 Metrics", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig4_model_heatmap.png", dpi=200)
    plt.close(fig)


def plot_confusion_matrices(cms):
    fig, axes = plt.subplots(1, len(cms), figsize=(3.8 * len(cms), 3.8))
    for ax, (title, cm) in zip(np.atleast_1d(axes), cms.items()):
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=11, fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Pred Non-Carc (0)", "Pred Carc (1)"])
        ax.set_yticks([0, 1], ["True Non-Carc (0)", "True Carc (1)"])
        ax.set_title(title, fontsize=10, fontweight="bold")
    fig.suptitle("Figure 5: Hold-Out Test Set Confusion Matrices (n = 472)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig5_confusion_matrices.png", dpi=200)
    plt.close(fig)


def plot_feature_importance(model, X_te, y_te):
    res = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=30, random_state=SEED)
    order = np.argsort(res.importances_mean)
    plt.figure(figsize=(7.5, 4.2))
    plt.barh([DESCRIPTOR_NAMES[i] for i in order], res.importances_mean[order],
             xerr=res.importances_std[order], color="#1f77b4", edgecolor="black", capsize=3)
    plt.xlabel("Decrease in Test ROC-AUC When Shuffled", fontweight="bold")
    plt.title("Figure 6: Permutation Importance of the 6 Physicochemical Descriptors", fontsize=11, fontweight="bold")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/fig6_descriptor_importance.png", dpi=200)
    plt.close()
    return pd.Series(res.importances_mean, index=DESCRIPTOR_NAMES).sort_values(ascending=False)


def plot_cv_summary(cv_summary):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = ["#2b5c8f", "#38761d", "#b45f06"]
    for ax, metric, col in zip(axes, ["AUC", "Accuracy", "F1"], colors):
        means = cv_summary[(metric, "mean")]
        stds = cv_summary[(metric, "std")]
        bars = ax.bar(ALL_MODELS, means, yerr=stds, capsize=4, color=col, alpha=0.85, edgecolor="black")
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_title(f"{metric} ({N_FOLDS}-Fold Nested CV: Mean +/- SD)", fontsize=10, fontweight="bold")
        ax.set_ylim(0.4, 0.95)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.25)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.025, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Figure 7: 5-Fold Stratified Cross-Validation Performance (n = 2,356)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig7_cv_results.png", dpi=200)
    plt.close(fig)


def plot_visual_comparison_with_authors(holdout, cv_summary):
    comp_models = ["KNN", "RandomForest", "SVM", "VotingEnsemble", "StackingEnsemble"]
    labels = ["KNN", "Random Forest", "SVM", "Voting Ensemble", "Stacking / MFSE"]

    our_holdout_auc = [holdout.loc[m, "AUC"] for m in comp_models]
    our_cv_auc = [cv_summary.loc[m, ("AUC", "mean")] for m in comp_models]
    paper_auc = [PAPER_RESULTS["KNN"][0], PAPER_RESULTS["RandomForest"][0], PAPER_RESULTS["SVM"][0],
                 PAPER_RESULTS["VotingEnsemble"][0], PAPER_MFSE[0]]

    our_holdout_f1 = [holdout.loc[m, "F1"] for m in comp_models]
    paper_f1 = [PAPER_RESULTS["KNN"][2], PAPER_RESULTS["RandomForest"][2], PAPER_RESULTS["SVM"][2],
                PAPER_RESULTS["VotingEnsemble"][2], PAPER_MFSE[2]]

    our_holdout_sp = [holdout.loc[m, "Specificity"] for m in comp_models]
    paper_sp = [PAPER_RESULTS["KNN"][4], PAPER_RESULTS["RandomForest"][4], PAPER_RESULTS["SVM"][4],
                PAPER_RESULTS["VotingEnsemble"][4], PAPER_MFSE[4]]

    our_holdout_se = [holdout.loc[m, "Sensitivity"] for m in comp_models]
    paper_se = [PAPER_RESULTS["KNN"][3], PAPER_RESULTS["RandomForest"][3], PAPER_RESULTS["SVM"][3],
                PAPER_RESULTS["VotingEnsemble"][3], PAPER_MFSE[3]]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    x = np.arange(len(comp_models))
    w = 0.26

    # Panel A: ROC-AUC comparison
    ax = axes[0]
    b1 = ax.bar(x - w, our_holdout_auc, w, label="Ours (Hold-Out, 6 Descriptors)", color="#1f77b4", edgecolor="black")
    b2 = ax.bar(x, our_cv_auc, w, label="Ours (5-Fold CV, 6 Descriptors)", color="#6baed6", edgecolor="black")
    b3 = ax.bar(x + w, paper_auc, w, label="Authors (Hold-Out, Fingerprints)", color="#d95f02", edgecolor="black")
    ax.set_xticks(x, labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0.55, 0.88)
    ax.set_ylabel("ROC-AUC Score", fontweight="bold")
    ax.set_title("A. Discriminative Power (ROC-AUC)", fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    for bars in [b1, b2, b3]:
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7, rotation=90)

    # Panel B: F1-Score comparison
    ax = axes[1]
    w2 = 0.35
    b4 = ax.bar(x - w2 / 2, our_holdout_f1, w2, label="Ours (6 Descriptors)", color="#2ca02c", edgecolor="black")
    b5 = ax.bar(x + w2 / 2, paper_f1, w2, label="Authors (Fingerprints)", color="#ff7f0e", edgecolor="black")
    ax.set_xticks(x, labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0.65, 0.92)
    ax.set_ylabel("F1-Score", fontweight="bold")
    ax.set_title("B. F1-Score Comparison", fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    for bars in [b4, b5]:
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=7.5)

    # Panel C: Sensitivity (Recall) vs Specificity Trade-off
    ax = axes[2]
    ax.scatter(paper_sp, paper_se, s=110, c="#d95f02", marker="^", edgecolors="black", label="Authors (High SE, Low SP)")
    ax.scatter(our_holdout_sp, our_holdout_se, s=110, c="#1f77b4", marker="o", edgecolors="black", label="Ours (Higher SP, Balanced)")
    for i, txt in enumerate(["KNN", "RF", "SVM", "Vote", "Stack"]):
        ax.annotate(txt, (paper_sp[i], paper_se[i]), textcoords="offset points", xytext=(5, -4), fontsize=8, color="#a63603")
        ax.annotate(txt, (our_holdout_sp[i], our_holdout_se[i]), textcoords="offset points", xytext=(5, 4), fontsize=8, color="#08519c")
    ax.set_xlabel("Specificity (True Negative Rate)", fontweight="bold")
    ax.set_ylabel("Sensitivity / Recall (True Positive Rate)", fontweight="bold")
    ax.set_title("C. Sensitivity vs. Specificity Trade-Off", fontweight="bold")
    ax.set_xlim(0.20, 0.65)
    ax.set_ylim(0.75, 1.00)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.25)

    fig.suptitle("Figure 8: Visual Comparison — Our 6-Descriptor Models vs. Authors' Fingerprint Models", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig8_visual_comparison_authors.png", dpi=200)
    plt.close(fig)


def main():
    print("\n[1] Loading Expanded Dataset")
    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.lower()
    print(f"    Total compounds: {len(df)} | Carcinogenic: {(df.label == 1).sum()} | Non-carcinogenic: {(df.label == 0).sum()}")

    print("\n[2] Computing 6 RDKit Physicochemical Descriptors")
    X, keep = featurise(df["smiles"].tolist())
    df = df.iloc[keep].reset_index(drop=True)
    y = df["label"].values

    desc_df = pd.DataFrame(X, columns=DESCRIPTOR_NAMES).assign(label=y)
    print("    Class-wise Mean Descriptor Values:")
    print(desc_df.groupby("label").mean().round(2).to_string())
    desc_df.to_csv(f"{OUTDIR}/descriptor_table.csv", index=False)
    plot_descriptor_distributions(X, y)

    print("\n[3] Stratified 80/20 Hold-Out Split (random_state=42)")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"    Train: {len(y_tr)} | Test: {len(y_te)} ({y_te.sum()} carcinogenic, {(y_te == 0).sum()} non-carcinogenic)")

    print("\n[4] Training & Tuning Models on Hold-Out Training Set")
    fitted, params = fit_all_models(X_tr, y_tr)
    params_log = [("Hold-Out Split", m, p) for m, p in params.items()]

    holdout, curves, cms = {}, {}, {}
    for name, model in fitted.items():
        holdout[name] = score_model(model, X_te, y_te)
        prob = model.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, prob)
        curves[name] = (fpr, tpr, holdout[name]["AUC"])
        cms[name] = confusion_matrix(y_te, model.predict(X_te), labels=[0, 1])

    holdout = pd.DataFrame(holdout).T.loc[ALL_MODELS]
    holdout.index.name = "model"
    print("\n    Hold-Out Test Set Results (5 Course Metrics):")
    print(holdout[METRICS].astype(float).round(4).to_string())
    holdout.round(4).to_csv(f"{OUTDIR}/holdout_results.csv")
    holdout.round(4).to_csv(f"{OUTDIR}/all_model_results.csv")

    print(f"\n[5] Running {N_FOLDS}-Fold Nested Stratified Cross-Validation Across All {len(y)} Compounds")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cv_rows = []
    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
        fold_models, fold_params = fit_all_models(X[tr_idx], y[tr_idx])
        params_log += [(f"CV Fold {fold}", m, p) for m, p in fold_params.items()]
        for name in ALL_MODELS:
            cv_rows.append({"fold": fold, "model": name, **score_model(fold_models[name], X[te_idx], y[te_idx])})
        print(f"    Fold {fold}/{N_FOLDS} completed", flush=True)

    cv_folds = pd.DataFrame(cv_rows)
    cv_folds.round(4).to_csv(f"{OUTDIR}/cv_fold_results.csv", index=False)
    cv_summary = cv_folds.groupby("model")[METRICS].agg(["mean", "std"]).loc[ALL_MODELS]
    print("\n    5-Fold Nested CV Results (Mean +/- SD):")
    print((cv_summary.xs("mean", axis=1, level=1).round(4).astype(str) + " +/- "
           + cv_summary.xs("std", axis=1, level=1).round(4).astype(str)).to_string())

    best_name = cv_summary[("AUC", "mean")].idxmax()
    best_single = cv_summary.loc[SINGLE_MODELS, ("AUC", "mean")].idxmax()
    print(f"\n    Best Model Overall (by CV AUC): {best_name} | Best Single Classifier: {best_single}")

    print("\n[6] Generating Publication & Comparison Figures")
    plot_roc_curves(curves)
    plot_metric_heatmap(holdout)
    plot_confusion_matrices({n: cms[n] for n in [best_single, "VotingEnsemble", "StackingEnsemble"]})
    plot_cv_summary(cv_summary)
    plot_visual_comparison_with_authors(holdout, cv_summary)
    importance = plot_feature_importance(fitted[best_single], X_te, y_te)
    print("    Permutation Descriptor Importance (Test AUC Drop):")
    print(importance.round(4).to_string())

    print("\n[7] Screening 179 Unknown Petrochemical Pollutants (GB 31571-2015)")
    unknown = pd.read_csv(UNKNOWN_FILE)
    unknown.columns = unknown.columns.str.lower()
    authors = pd.read_csv(AUTHOR_PRED_FILE)
    X_unk, u_keep = featurise(unknown["smiles"].tolist())
    unknown = unknown.iloc[u_keep].reset_index(drop=True)
    authors = authors.iloc[u_keep].reset_index(drop=True)

    final_model = clone(fitted[best_name]).fit(X, y)
    prob = final_model.predict_proba(X_unk)[:, 1]
    screening = pd.DataFrame({
        "name": unknown["name"] if "name" in unknown.columns else authors["Name"],
        "smiles": unknown["smiles"],
        "prob": prob.round(4),
        "pred": np.where(prob >= 0.5, "Carcinogenic", "Non-carcinogenic"),
        "author_pred": np.where(authors["Predicted_Activity"] == "Active", "Carcinogenic", "Non-carcinogenic"),
        "author_prob": authors["Probability"],
    })
    screening.to_csv(f"{OUTDIR}/unknown_pollutant_predictions.csv", index=False)
    pos_mask = prob >= 0.5
    print(f"    Predicted Carcinogenic: {pos_mask.sum()}/{len(prob)} ({100 * pos_mask.mean():.1f}%) "
          f"| Mean Positive Prob: {prob[pos_mask].mean():.4f}")
    print(f"    Authors' PolluCarc-MFSE: 130/179 (72.6%) | Agreement Rate: {(screening.pred == screening.author_pred).mean():.1%}")
    print("\nDone. All outputs saved to ./results/")


if __name__ == "__main__":
    main()
