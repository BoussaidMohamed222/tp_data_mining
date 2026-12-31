import json
import os

notebook_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# DATA MINING — Practical Work Project\n",
            "## Step 2: Controlled Resampling, Bayesian Optimization & Repeated Stratified Evaluation\n",
            "**Academic Year:** 2026/2027  \n",
            "**Program:** M2 SII (USTHB / FI / IASD)  \n",
            "**Instructors:** Dr. Houacine & Houacine  \n",
            "**Scope:** 4-regime class resampling ablation (fixing **Controlled SMOTE +20%** within the 10%–30% guidance), subsample diminishing-returns analysis, **Optuna TPE Bayesian Optimization** (15 trials, 3-fold CV) for KNN, SVM, Random Forest, and AdaBoost, and **10-repetition stratified random subsampling (`mean ± std`)** for KNN & SVM (plus 5-rep ensembles and Full-Train RF reference) evaluated on all **212,589 untouched 2023–2024 test observations**.\n",
            "\n",
            "---"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Setup & Controlled Resampling Ablation (10%–30% Guideline)\n",
            "Full reproducible experiment pipeline is implemented in `run_step1_step2_experiments.py`."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os, json\n",
            "import pandas as pd\n",
            "from IPython.display import Image, display\n",
            "\n",
            "OUT2_DIR = 'output_step2'\n",
            "FIG_DIR = 'report_figures'\n",
            "\n",
            "ablation_df = pd.read_csv(os.path.join(OUT2_DIR, 'resampling_ablation.csv'))\n",
            "print('=== 4-Regime Resampling Ablation (Untouched 2023-2024 Test Set) ===')\n",
            "display(ablation_df[['Regime', 'Model', 'Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1', 'Low Precision', 'Low Recall', 'Low F1']])\n",
            "\n",
            "sub_df = pd.read_csv(os.path.join(OUT2_DIR, 'subsampling_curve.csv'))\n",
            "print('\\n=== Stratified Subsample Size Sensitivity (KNN & RBF-SVM) ===')\n",
            "display(sub_df[['Model', 'SampleSize', 'PctTrain', 'Accuracy', 'Macro F1', 'Low F1', 'RuntimeSec']])\n",
            "display(Image(filename=os.path.join(FIG_DIR, 'fig04_resampling_and_subsampling.png'), width=900))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Bayesian Optimization (Optuna TPE — 15 Trials, 3-Fold CV)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "opt = json.load(open(os.path.join(OUT2_DIR, 'optuna_results.json'), encoding='utf-8'))\n",
            "opt_rows = [{'Model': k, 'Best CV Macro F1': v['best_cv_f1'], 'Time (s)': v['runtime_sec'], 'Best Params': str(v['best_params'])} for k, v in opt.items()]\n",
            "display(pd.DataFrame(opt_rows))\n",
            "display(Image(filename=os.path.join(FIG_DIR, 'fig05_optuna_convergence.png'), width=900))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Repeated Stratified Random Subsampling Results (`Mean ± Std`)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "agg = pd.read_csv(os.path.join(OUT2_DIR, 'model_comparison_mean_std.csv'))\n",
            "summary_tbl = pd.DataFrame({\n",
            "    'Model': agg['Model'],\n",
            "    'Protocol': [f'{int(r)} x {int(n):,}' for r, n in zip(agg['Reps'], agg['TrainN'])],\n",
            "    'Accuracy': [f'{m*100:.2f}% ± {s*100:.2f}%' for m, s in zip(agg['Accuracy_mean'], agg['Accuracy_std'])],\n",
            "    'Macro Precision': [f'{m:.4f} ± {s:.4f}' for m, s in zip(agg['Macro Precision_mean'], agg['Macro Precision_std'])],\n",
            "    'Macro Recall': [f'{m:.4f} ± {s:.4f}' for m, s in zip(agg['Macro Recall_mean'], agg['Macro Recall_std'])],\n",
            "    'Macro F1': [f'{m:.4f} ± {s:.4f}' for m, s in zip(agg['Macro F1_mean'], agg['Macro F1_std'])],\n",
            "    'Low F1': [f'{m:.4f} ± {s:.4f}' for m, s in zip(agg['Low F1_mean'], agg['Low F1_std'])],\n",
            "})\n",
            "display(summary_tbl)\n",
            "\n",
            "display(Image(filename=os.path.join(FIG_DIR, 'fig06_supervised_comparison.png'), width=920))\n",
            "display(Image(filename=os.path.join(FIG_DIR, 'fig07_feature_importance_perclass.png'), width=900))"
        ]
    }
]

notebook = {
    "cells": notebook_cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Step2_Supervised_Learning.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)
print(f"Updated Step 2 Notebook generated at: {out_path}")
