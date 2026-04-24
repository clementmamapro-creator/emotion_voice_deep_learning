# =============================================================
#  src/evaluate.py — Projet 2 : Émotions Vocales
#  Métriques, courbes d'apprentissage, matrices de confusion
# =============================================================

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import CLASS_NAMES, FIGURES_DIR, METRICS_DIR, N_CLASSES
from src.train import DEVICE, to_tensor

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)


def predict(model, model_name, X_test):
    """Effectue les prédictions avec un modèle PyTorch."""
    model.eval()

    if model_name == 'CNN_2D':
        X_test = X_test.squeeze(-1)[:, np.newaxis]

    X_t = to_tensor(X_test)
    with torch.no_grad():
        logits = model(X_t)
        proba  = torch.softmax(logits, dim=1).cpu().numpy()
        preds  = np.argmax(proba, axis=1)

    return preds, proba


def evaluate_model(model, model_name, X_test, y_test):
    """Calcule toutes les métriques pour un modèle."""
    y_pred, y_proba = predict(model, model_name, X_test)

    from torch.nn.functional import one_hot
    y_test_oh = np.eye(N_CLASSES)[y_test]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    try:
        auc = roc_auc_score(y_test_oh, y_proba, multi_class='ovr', average='weighted')
    except Exception:
        auc = float('nan')

    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', f'{model_name}_best.pt')
    size_mb = os.path.getsize(model_path) / 1e6 if os.path.exists(model_path) else 0

    return {
        'Accuracy'    : round(acc,  4),
        'Precision'   : round(prec, 4),
        'Recall'      : round(rec,  4),
        'F1-score'    : round(f1,   4),
        'ROC-AUC'     : round(auc,  4),
        'Taille (Mo)' : round(size_mb, 2),
    }


def plot_learning_curves(histories, save=True):
    """Courbes loss et accuracy pour chaque modèle."""
    n = len(histories)
    fig, axes = plt.subplots(n, 2, figsize=(13, 3.5 * n))
    fig.suptitle('Courbes d\'apprentissage — Projet 2 Emotions Vocales', fontsize=14, y=1.01)

    for i, (name, h) in enumerate(histories.items()):
        ep = range(1, len(h['loss']) + 1)
        al, aa = axes[i, 0], axes[i, 1]

        al.plot(ep, h['loss'],         label='Train', lw=2, color='#2563EB')
        al.plot(ep, h['val_loss'],     label='Val',   lw=2, color='#DC2626', ls='--')
        al.set_title(f'{name} — Loss', fontweight='bold')
        al.set_xlabel('Epoch'); al.set_ylabel('Loss')
        al.legend(); al.grid(True, alpha=0.3)

        aa.plot(ep, h['accuracy'],     label='Train', lw=2, color='#2563EB')
        aa.plot(ep, h['val_accuracy'], label='Val',   lw=2, color='#DC2626', ls='--')
        best_ep  = int(np.argmax(h['val_accuracy']))
        best_acc = h['val_accuracy'][best_ep]
        aa.axvline(best_ep + 1, color='green', ls=':', alpha=0.7)
        aa.annotate(f'Best={best_acc:.3f}', xy=(best_ep + 1, best_acc),
                    xytext=(best_ep + 2, best_acc - 0.04), color='green', fontsize=8)
        aa.set_title(f'{name} — Accuracy', fontweight='bold')
        aa.set_xlabel('Epoch'); aa.set_ylabel('Accuracy')
        aa.set_ylim([0, 1]); aa.legend(); aa.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(FIGURES_DIR, 'courbes_apprentissage.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f'Courbes sauvegardées : {path}')
    plt.show()


def plot_comparison_bars(all_metrics, save=True):
    """Graphique comparatif des scores."""
    mnames = list(all_metrics.keys())
    colors = ['#7C3AED', '#2563EB', '#059669', '#D97706', '#DC2626']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric in zip(axes, ['Accuracy', 'F1-score', 'ROC-AUC']):
        vals = [float(all_metrics[m][metric]) for m in mnames]
        bars = ax.bar(mnames, vals, color=colors, edgecolor='white', lw=1.5)
        ax.set_title(metric, fontsize=13, fontweight='bold')
        ax.set_ylim([max(0, min(vals) * 0.95), 1.01])
        ax.tick_params(axis='x', rotation=20)
        ax.grid(True, axis='y', alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                    f'{v:.4f}', ha='center', fontsize=8, fontweight='bold')

    plt.suptitle('Comparaison des modèles — Projet 2 Emotions Vocales', fontsize=13, y=1.02)
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(FIGURES_DIR, 'comparaison_scores.png'), dpi=150, bbox_inches='tight')
    plt.show()


def plot_confusion_matrices(models_dict, input_data, y_test, save=True):
    """Matrices de confusion pour chaque modèle."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Matrices de Confusion — Projet 2 Emotions Vocales', fontsize=14, y=1.01)
    short = [c[:7] for c in CLASS_NAMES]

    for ax, (name, model) in zip(axes.flat, models_dict.items()):
        X_te     = input_data[name]
        y_pred, _ = predict(model, name, X_te)
        cm       = confusion_matrix(y_test, y_pred)
        cm_n     = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        sns.heatmap(cm_n, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=short, yticklabels=short,
                    ax=ax, vmin=0, vmax=1, annot_kws={'size': 7})
        acc = accuracy_score(y_test, y_pred)
        ax.set_title(f'{name}  (Acc={acc:.4f})', fontweight='bold', fontsize=10)
        ax.set_ylabel('Reel'); ax.set_xlabel('Predit')
        ax.tick_params(axis='x', rotation=30)

    axes.flat[-1].set_visible(False)
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(FIGURES_DIR, 'matrices_confusion.png'), dpi=150, bbox_inches='tight')
    plt.show()


def generate_comparison_table(all_metrics, all_train_infos):
    """Génère et sauvegarde le tableau comparatif final."""
    rows = []
    for name, metrics in all_metrics.items():
        row = {**metrics,
               'Temps (s)' : all_train_infos[name]['time_s'],
               'Epochs'    : all_train_infos[name]['epochs_run'],
               'Parametres': all_train_infos[name]['n_params']}
        rows.append(pd.Series(row, name=name))

    df = pd.DataFrame(rows)
    csv_path = os.path.join(METRICS_DIR, 'comparaison_P2.csv')
    df.to_csv(csv_path, encoding='utf-8-sig')

    with open(os.path.join(METRICS_DIR, 'metriques_P2.json'), 'w') as f:
        json.dump({k: {mk: float(mv) for mk, mv in v.items()}
                   for k, v in all_metrics.items()}, f, indent=2)

    print(f'\n{"="*60}')
    print('  TABLEAU COMPARATIF — Projet 2 Emotions Vocales')
    print('='*60)
    print(df.to_string())
    print('='*60)
    print(f'Tableau sauvegarde : {csv_path}')
    return df
