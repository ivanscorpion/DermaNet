# -*- coding: utf-8 -*-
"""
Модуль візуалізації результатів навчання та оцінки моделі.
Зберігає всі графіки у папку results/.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Без GUI backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from utils.data_loader import IDX_TO_LABEL, NUM_CLASSES, LABEL_MAP
from utils.theme import DISEASE_CLASSES

# Стиль графіків
plt.rcParams.update({
    'figure.facecolor':  'white',
    'axes.facecolor':    '#F6F8FA',
    'axes.edgecolor':    '#CCCCCC',
    'axes.labelcolor':   '#1A1A1A',
    'xtick.color':       '#444444',
    'ytick.color':       '#444444',
    'text.color':        '#1A1A1A',
    'grid.color':        '#DDDDDD',
    'grid.linewidth':    0.8,
    'axes.titlecolor':   '#111111',
    'axes.titlesize':    13,
    'axes.labelsize':    11,
    'xtick.labelsize':   9,
    'ytick.labelsize':   9,
    'legend.facecolor':  '#FFFFFF',
    'legend.edgecolor':  '#CCCCCC',
    'legend.fontsize':   9,
    'figure.titlesize':  15,
    'font.family':       'DejaVu Sans',
})

ACCENT_COLORS = ['#58A6FF', '#3FB950', '#F78166', '#BC8CFF',
                 '#E3B341', '#39D353', '#FF7B72']

CLASS_COLORS = {
    'akiec': '#F78166',
    'bcc':   '#FF6B6B',
    'bkl':   '#E3B341',
    'df':    '#BC8CFF',
    'mel':   '#DA3633',
    'nv':    '#58A6FF',
    'vasc':  '#39D353',
}


def save_all_plots(history: dict, eval_results: dict = None,
                   data_info: dict = None, output_dir: str = None,
                   callback=None) -> list:
    """
    Зберігає всі необхідні графіки після навчання.
    
    Returns:
        Список шляхів збережених файлів
    """
    output_dir = output_dir or os.getcwd()
    os.makedirs(output_dir, exist_ok=True)
    saved_files = []
    
    plots = [
        ("training_curves",     lambda: plot_training_curves(history, output_dir)),
        ("data_distribution",   lambda: plot_data_distribution(data_info or {}, output_dir)),
    ]

    if eval_results is not None:
        plots.extend([
            ("confusion_matrix",    lambda: plot_confusion_matrix(eval_results, output_dir)),
            ("class_metrics",       lambda: plot_class_metrics(eval_results, output_dir)),
            ("roc_curves",          lambda: plot_roc_curves(eval_results, output_dir)),
            ("prediction_samples",  lambda: plot_sample_predictions(eval_results, output_dir)),
            ("metrics_summary",     lambda: plot_metrics_summary(eval_results, history, output_dir)),
            ("feature_importance",  lambda: plot_feature_stats(eval_results, output_dir)),
        ])
    
    for i, (name, fn) in enumerate(plots):
        try:
            if callback:
                callback(f"Генерація графіку: {name}...",
                         int((i / len(plots)) * 100))
            path = fn()
            if path:
                saved_files.append(path)
        except Exception as e:
            print(f"[Попередження] Не вдалося зберегти {name}: {e}")
    
    # Зведений звіт
    try:
        path = save_summary_report(history, eval_results, data_info, output_dir)
        saved_files.append(path)
    except Exception as e:
        print(f"[Попередження] Не вдалося зберегти звіт: {e}")
    
    if callback: callback("Всі графіки збережено!", 100)
    return saved_files


def plot_training_curves(history: dict, output_dir: str) -> str:
    """Криві навчання: Loss та Accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Криві навчання моделі", fontsize=15, fontweight='bold',
                 color='#111111', y=1.02)
    
    epochs = history['epochs']
    
    # Loss
    ax = axes[0]
    ax.plot(epochs, history['train_loss'], color='#58A6FF', linewidth=2,
            label='Тренувальна втрата', marker='o', markersize=3)
    ax.plot(epochs, history['val_loss'], color='#F78166', linewidth=2,
            label='Валідаційна втрата', marker='s', markersize=3, linestyle='--')
    ax.fill_between(epochs, history['train_loss'], alpha=0.1, color='#58A6FF')
    ax.fill_between(epochs, history['val_loss'],   alpha=0.1, color='#F78166')
    ax.set_title("Функція втрат (Loss)", fontweight='bold')
    ax.set_xlabel("Епоха")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, max(epochs) if epochs else 1)
    
    # Accuracy
    ax = axes[1]
    train_acc_pct = [a * 100 for a in history['train_acc']]
    val_acc_pct   = [a * 100 for a in history['val_acc']]
    
    ax.plot(epochs, train_acc_pct, color='#3FB950', linewidth=2,
            label='Тренувальна точність', marker='o', markersize=3)
    ax.plot(epochs, val_acc_pct, color='#E3B341', linewidth=2,
            label='Валідаційна точність', marker='s', markersize=3, linestyle='--')
    ax.fill_between(epochs, train_acc_pct, alpha=0.1, color='#3FB950')
    ax.fill_between(epochs, val_acc_pct,   alpha=0.1, color='#B8860B')
    ax.set_title("Точність класифікації (Accuracy)", fontweight='bold')
    ax.set_xlabel("Епоха")
    ax.set_ylabel("Точність (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    ax.set_xlim(1, max(epochs) if epochs else 1)
    
    # Мітка найкращої валідаційної точності
    if val_acc_pct:
        best_ep  = epochs[np.argmax(val_acc_pct)]
        best_acc = max(val_acc_pct)
        ax.annotate(f'Найкраще: {best_acc:.1f}%',
                    xy=(best_ep, best_acc),
                    xytext=(best_ep + 1, best_acc - 8),
                    arrowprops=dict(arrowstyle='->', color='#B8860B'),
                    color='#E3B341', fontsize=9)
    
    plt.tight_layout()
    path = os.path.join(output_dir, "01_training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    return path


def plot_confusion_matrix(eval_results: dict, output_dir: str) -> str:
    """Матриця плутанини."""
    cm     = eval_results['confusion_matrix']
    labels = [IDX_TO_LABEL[i].upper() for i in range(NUM_CLASSES)]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Матриця плутанини", fontsize=15, fontweight='bold',
                 color='#111111')
    
    # Абсолютні значення
    cmap = LinearSegmentedColormap.from_list(
        'derma', ['#FFFFFF', '#1F6FEB', '#1565C0'], N=256
    )
    
    ax = axes[0]
    im = ax.imshow(cm, cmap=cmap)
    ax.set_title("Абсолютні значення", fontweight='bold')
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Передбачений клас")
    ax.set_ylabel("Справжній клас")
    
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = cm[i, j]
            color = 'white' if val > cm.max() * 0.5 else '#111111'
            ax.text(j, i, str(val), ha='center', va='center',
                    fontsize=9, fontweight='bold', color=color)
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    # Нормалізована
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-7)
    
    ax = axes[1]
    cmap2 = LinearSegmentedColormap.from_list(
        'derma2', ['#FFFFFF', '#2E7D32', '#43A047'], N=256
    )
    im2 = ax.imshow(cm_norm, cmap=cmap2, vmin=0, vmax=1)
    ax.set_title("Нормалізована (Recall per class)", fontweight='bold')
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Передбачений клас")
    ax.set_ylabel("Справжній клас")
    
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = cm_norm[i, j]
            color = 'white' if val > 0.5 else '#111111'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=8, fontweight='bold', color=color)
    plt.colorbar(im2, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    path = os.path.join(output_dir, "02_confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    return path


def plot_class_metrics(eval_results: dict, output_dir: str) -> str:
    """Метрики по класах: Precision, Recall, F1."""
    report = eval_results['classification_report']
    labels = [IDX_TO_LABEL[i] for i in range(NUM_CLASSES)]
    
    precisions = [report[lbl]['precision'] * 100 for lbl in labels if lbl in report]
    recalls    = [report[lbl]['recall']    * 100 for lbl in labels if lbl in report]
    f1_scores  = [report[lbl]['f1-score']  * 100 for lbl in labels if lbl in report]
    supports   = [report[lbl]['support']         for lbl in labels if lbl in report]
    
    labels_short = [lbl.upper() for lbl in labels]
    x = np.arange(len(labels_short))
    width = 0.25
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle("Метрики класифікації по класах", fontsize=15,
                 fontweight='bold', color='#111111')
    
    # Bar chart
    ax = axes[0]
    bars1 = ax.bar(x - width, precisions, width, label='Precision',
                    color='#58A6FF', alpha=0.85, edgecolor='#AAAAAA')
    bars2 = ax.bar(x,         recalls,    width, label='Recall',
                    color='#3FB950', alpha=0.85, edgecolor='#AAAAAA')
    bars3 = ax.bar(x + width, f1_scores,  width, label='F1-Score',
                    color='#E3B341', alpha=0.85, edgecolor='#AAAAAA')
    
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short)
    ax.set_ylabel("Значення (%)")
    ax.set_title("Precision, Recall, F1-Score по класах")
    ax.legend()
    ax.set_ylim(0, 110)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=eval_results['accuracy']*100, color='#BC8CFF',
               linewidth=1.5, linestyle=':', label='Загальна точність')
    
    for bar in [bars1, bars2, bars3]:
        for rect in bar:
            h = rect.get_height()
            ax.annotate(f'{h:.0f}',
                        xy=(rect.get_x() + rect.get_width()/2, h),
                        xytext=(0, 2), textcoords="offset points",
                        ha='center', fontsize=7, color='#555555')
    
    # Розподіл підтримки (support)
    ax2 = axes[1]
    colors = [CLASS_COLORS.get(lbl, '#58A6FF') for lbl in labels]
    bars = ax2.bar(labels_short, supports, color=colors, alpha=0.85,
                   edgecolor='#AAAAAA', linewidth=0.8)
    ax2.set_title("Кількість тестових зразків по класах (Support)")
    ax2.set_ylabel("Кількість зображень")
    ax2.grid(axis='y', alpha=0.3)
    
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(str(int(h)),
                     xy=(bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    path = os.path.join(output_dir, "03_class_metrics.png")
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    return path


def plot_roc_curves(eval_results: dict, output_dir: str) -> str:
    """ROC криві для кожного класу."""
    y_true = eval_results['y_true']
    y_prob = eval_results.get('y_prob')
    
    if y_prob is None:
        return None
    
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize
    
    classes = list(range(NUM_CLASSES))
    y_bin = label_binarize(y_true, classes=classes)
    
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    fig.suptitle("ROC Криві для кожного класу", fontsize=15,
                 fontweight='bold', color='#111111')
    axes = axes.flatten()
    
    all_auc = []
    labels  = [IDX_TO_LABEL[i] for i in range(NUM_CLASSES)]
    
    for i, (label, ax) in enumerate(zip(labels, axes[:NUM_CLASSES])):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc_val = auc(fpr, tpr)
        all_auc.append(roc_auc_val)
        
        color = CLASS_COLORS.get(label, ACCENT_COLORS[i % len(ACCENT_COLORS)])
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f'AUC = {roc_auc_val:.3f}')
        ax.fill_between(fpr, tpr, alpha=0.1, color=color)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, lw=1)
        ax.set_title(label.upper(), fontweight='bold', color=color)
        ax.set_xlabel('FPR')
        ax.set_ylabel('TPR')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
    
    # Усереднена ROC
    ax = axes[7]
    mean_auc = np.mean(all_auc)
    for i, label in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        color = CLASS_COLORS.get(label, ACCENT_COLORS[i % len(ACCENT_COLORS)])
        ax.plot(fpr, tpr, color=color, lw=1.2, alpha=0.6, label=label.upper())
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, lw=1)
    ax.set_title(f'Всі класи (Avg AUC={mean_auc:.3f})', fontweight='bold')
    ax.set_xlabel('FPR')
    ax.set_ylabel('TPR')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(output_dir, "04_roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    return path


def plot_data_distribution(data_info: dict, output_dir: str) -> str:
    """Розподіл класів у датасеті."""
    from collections import Counter
    
    y = data_info.get('y', np.array([]))
    if len(y) == 0:
        return None
    
    class_counts = Counter(y.tolist())
    labels       = [IDX_TO_LABEL[i] for i in range(NUM_CLASSES)]
    counts       = [class_counts.get(i, 0) for i in range(NUM_CLASSES)]
    colors       = [CLASS_COLORS.get(lbl, ACCENT_COLORS[i % len(ACCENT_COLORS)])
                    for i, lbl in enumerate(labels)]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Розподіл класів у датасеті HAM10000", fontsize=15,
                 fontweight='bold', color='#111111')
    
    # Стовпчикова діаграма
    ax = axes[0]
    bars = ax.bar([lbl.upper() for lbl in labels], counts,
                  color=colors, alpha=0.85, edgecolor='#AAAAAA')
    ax.set_title("Кількість зображень по класах")
    ax.set_xlabel("Клас")
    ax.set_ylabel("Кількість зображень")
    ax.grid(axis='y', alpha=0.3)
    
    for bar, cnt in zip(bars, counts):
        ax.annotate(str(cnt),
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', fontsize=9, fontweight='bold')
    
    # Кругова діаграма
    ax = axes[1]
    wedges, texts, autotexts = ax.pie(
        counts, labels=[lbl.upper() for lbl in labels],
        colors=colors, autopct='%1.1f%%',
        pctdistance=0.8, startangle=90,
        wedgeprops=dict(edgecolor='white', linewidth=1.5)
    )
    for text in texts:
        text.set_color('#111111')
        text.set_fontsize(9)
    for autotext in autotexts:
        autotext.set_color('#111111')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(8)
    ax.set_title("Відсоткове співвідношення класів")
    
    plt.tight_layout()
    path = os.path.join(output_dir, "05_data_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    return path


def plot_sample_predictions(eval_results: dict, output_dir: str) -> str:
    """Приклади правильних та неправильних передбачень."""
    y_true = eval_results['y_true']
    y_pred = eval_results['y_pred']
    
    correct   = np.where(y_true == y_pred)[0]
    incorrect = np.where(y_true != y_pred)[0]
    
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle("Аналіз передбачень (правильні vs неправильні)",
                 fontsize=14, fontweight='bold', color='#111111')
    
    # Зліва: правильні класи
    ax_left = fig.add_subplot(1, 2, 1)
    class_correct = {}
    for idx in correct:
        cls = y_true[idx]
        class_correct[cls] = class_correct.get(cls, 0) + 1
    
    labels = [IDX_TO_LABEL[i].upper() for i in range(NUM_CLASSES)]
    correct_counts   = [class_correct.get(i, 0) for i in range(NUM_CLASSES)]
    incorrect_counts = []
    class_incorrect  = {}
    for idx in incorrect:
        cls = y_true[idx]
        class_incorrect[cls] = class_incorrect.get(cls, 0) + 1
    incorrect_counts = [class_incorrect.get(i, 0) for i in range(NUM_CLASSES)]
    
    x = np.arange(NUM_CLASSES)
    ax_left.bar(x - 0.2, correct_counts,   0.4, label='Правильно',
                color='#3FB950', alpha=0.85)
    ax_left.bar(x + 0.2, incorrect_counts, 0.4, label='Неправильно',
                color='#F85149', alpha=0.85)
    ax_left.set_xticks(x)
    ax_left.set_xticklabels(labels, rotation=45, ha='right')
    ax_left.set_title("Правильні vs неправильні передбачення")
    ax_left.set_ylabel("Кількість")
    ax_left.legend()
    ax_left.grid(axis='y', alpha=0.3)
    
    # Справа: матриця помилкових класифікацій
    ax_right = fig.add_subplot(1, 2, 2)
    
    error_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES))
    for idx in incorrect:
        error_matrix[y_true[idx], y_pred[idx]] += 1
    
    np.fill_diagonal(error_matrix, 0)
    
    cmap = LinearSegmentedColormap.from_list(
        'errors', ['#FFFFFF', '#C62828', '#B71C1C'], N=256
    )
    im = ax_right.imshow(error_matrix, cmap=cmap)
    ax_right.set_xticks(range(NUM_CLASSES))
    ax_right.set_yticks(range(NUM_CLASSES))
    ax_right.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax_right.set_yticklabels(labels, fontsize=8)
    ax_right.set_title("Матриця помилок (без діагоналі)")
    ax_right.set_xlabel("Передбачений")
    ax_right.set_ylabel("Справжній")
    
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if error_matrix[i, j] > 0:
                ax_right.text(j, i, str(int(error_matrix[i, j])),
                              ha='center', va='center', fontsize=8,
                              color='white', fontweight='bold')  # kept white on dark cells
    plt.colorbar(im, ax=ax_right, shrink=0.8)
    
    plt.tight_layout()
    path = os.path.join(output_dir, "06_prediction_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    return path


def plot_metrics_summary(eval_results: dict, history: dict,
                          output_dir: str) -> str:
    """Зведений дашборд метрик."""
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor('white')
    fig.suptitle("Зведений звіт — DermaNet Класифікатор",
                 fontsize=16, fontweight='bold', color='#111111', y=0.98)
    
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.4, wspace=0.35)
    
    # Метрики
    metrics = [
        ("Accuracy",   eval_results['accuracy']*100,  '#58A6FF'),
        ("F1 (macro)", eval_results['f1_macro']*100,  '#3FB950'),
        ("Precision",  eval_results['precision']*100, '#E3B341'),
        ("Recall",     eval_results['recall']*100,    '#F78166'),
    ]
    if eval_results.get('auc'):
        metrics.append(("AUC-ROC", eval_results['auc']*100, '#BC8CFF'))
    
    for i, (name, val, color) in enumerate(metrics[:4]):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor('#F0F0F0')
        
        # Кругова шкала
        theta = np.linspace(0, 2*np.pi, 100)
        ax.plot(np.cos(theta), np.sin(theta), color='#CCCCCC', lw=2)
        
        pct = val / 100
        theta_fill = np.linspace(-np.pi/2, -np.pi/2 + 2*np.pi*pct, 100)
        ax.plot(np.cos(theta_fill), np.sin(theta_fill), color=color, lw=5)
        
        ax.text(0, 0, f'{val:.1f}%', ha='center', va='center',
                fontsize=14, fontweight='bold', color=color)
        ax.text(0, -1.4, name, ha='center', va='center',
                fontsize=10, color='#555555', fontweight='bold')
        
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.7, 1.4)
        ax.axis('off')
    
    # Крива loss
    ax = fig.add_subplot(gs[1, :2])
    if history['epochs']:
        ax.plot(history['epochs'], history['train_loss'],
                color='#58A6FF', lw=2, label='Train')
        ax.plot(history['epochs'], history['val_loss'],
                color='#F78166', lw=2, linestyle='--', label='Val')
        ax.set_title("Функція втрат", fontweight='bold')
        ax.set_xlabel("Епоха")
        ax.legend()
        ax.grid(alpha=0.3)
    
    # Крива accuracy
    ax = fig.add_subplot(gs[1, 2:])
    if history['epochs']:
        ax.plot(history['epochs'], [a*100 for a in history['train_acc']],
                color='#3FB950', lw=2, label='Train')
        ax.plot(history['epochs'], [a*100 for a in history['val_acc']],
                color='#E3B341', lw=2, linestyle='--', label='Val')
        ax.set_title("Точність", fontweight='bold')
        ax.set_xlabel("Епоха")
        ax.set_ylabel("%")
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 105)
    
    # F1 по класах
    ax = fig.add_subplot(gs[2, :])
    report = eval_results['classification_report']
    labels = [IDX_TO_LABEL[i].upper() for i in range(NUM_CLASSES)]
    f1s = [report.get(IDX_TO_LABEL[i], {}).get('f1-score', 0) * 100
           for i in range(NUM_CLASSES)]
    colors_list = [CLASS_COLORS.get(IDX_TO_LABEL[i], '#58A6FF')
                   for i in range(NUM_CLASSES)]
    
    bars = ax.bar(labels, f1s, color=colors_list, alpha=0.85,
                  edgecolor='#AAAAAA')
    ax.axhline(y=eval_results['f1_macro']*100, color='#BC8CFF',
               linewidth=1.5, linestyle=':', label=f"Macro F1 = {eval_results['f1_macro']*100:.1f}%")
    ax.set_title("F1-Score по класах", fontweight='bold')
    ax.set_ylabel("F1 (%)")
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 110)
    
    for bar, val in zip(bars, f1s):
        ax.annotate(f'{val:.0f}%',
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', fontsize=8, color='#111111')
    
    path = os.path.join(output_dir, "07_metrics_dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    return path


def plot_feature_stats(eval_results: dict, output_dir: str) -> str:
    """Статистика ознак та розподіл впевненості передбачень."""
    y_prob = eval_results.get('y_prob')
    y_true = eval_results['y_true']
    y_pred = eval_results['y_pred']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Аналіз розподілу впевненості та помилок",
                 fontsize=14, fontweight='bold', color='#111111')
    
    # 1. Розподіл впевненості (правильні vs неправильні)
    ax = axes[0, 0]
    if y_prob is not None:
        confidences = y_prob.max(axis=1)
        correct_conf   = confidences[y_true == y_pred]
        incorrect_conf = confidences[y_true != y_pred]
        
        ax.hist(correct_conf, bins=30, color='#3FB950', alpha=0.7,
                label=f'Правильні (n={len(correct_conf)})', density=True)
        ax.hist(incorrect_conf, bins=30, color='#F85149', alpha=0.7,
                label=f'Неправильні (n={len(incorrect_conf)})', density=True)
        ax.set_title("Розподіл впевненості")
        ax.set_xlabel("Впевненість моделі")
        ax.set_ylabel("Щільність")
        ax.legend()
        ax.grid(alpha=0.3)
    
    # 2. Калібрувальна крива
    ax = axes[0, 1]
    if y_prob is not None:
        from sklearn.calibration import calibration_curve
        try:
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
            prob_all = y_prob.flatten()
            bin_all  = y_bin.flatten()
            
            fraction_pos, mean_pred = calibration_curve(
                bin_all, prob_all, n_bins=10
            )
            ax.plot(mean_pred, fraction_pos, color='#58A6FF', lw=2,
                    marker='o', markersize=5, label='Модель')
            ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Ідеальна')
            ax.fill_between(mean_pred, fraction_pos, mean_pred,
                            alpha=0.1, color='#58A6FF')
            ax.set_title("Калібрувальна крива")
            ax.set_xlabel("Середня передбачена ймовірність")
            ax.set_ylabel("Частка позитивних")
            ax.legend()
            ax.grid(alpha=0.3)
        except Exception:
            ax.text(0.5, 0.5, 'Недостатньо даних', ha='center', va='center',
                    color='#555555', fontsize=12)
    
    # 3. Top-k accuracy
    ax = axes[1, 0]
    if y_prob is not None:
        k_values = list(range(1, min(8, NUM_CLASSES+1)))
        topk_accs = []
        for k in k_values:
            top_k = np.argsort(y_prob, axis=1)[:, -k:]
            correct = sum(1 for i, t in enumerate(y_true) if t in top_k[i])
            topk_accs.append(correct / len(y_true) * 100)
        
        ax.bar(k_values, topk_accs, color='#58A6FF', alpha=0.85,
               edgecolor='#AAAAAA')
        ax.plot(k_values, topk_accs, color='#E3B341', lw=2, marker='o')
        for k, acc in zip(k_values, topk_accs):
            ax.annotate(f'{acc:.1f}%',
                        xy=(k, acc), xytext=(0, 5),
                        textcoords="offset points",
                        ha='center', fontsize=8)
        ax.set_title("Top-k точність")
        ax.set_xlabel("k")
        ax.set_ylabel("Точність (%)")
        ax.set_ylim(0, 110)
        ax.grid(axis='y', alpha=0.3)
    
    # 4. Per-class confidence
    ax = axes[1, 1]
    if y_prob is not None:
        labels = [IDX_TO_LABEL[i].upper() for i in range(NUM_CLASSES)]
        class_confs = []
        for cls in range(NUM_CLASSES):
            mask = y_true == cls
            if mask.sum() > 0:
                class_confs.append(y_prob[mask, cls])
            else:
                class_confs.append([0])
        
        bp = ax.boxplot(class_confs, labels=labels, patch_artist=True,
                        medianprops=dict(color='#E3B341', linewidth=2))
        colors_list = [CLASS_COLORS.get(IDX_TO_LABEL[i], '#58A6FF')
                       for i in range(NUM_CLASSES)]
        for patch, color in zip(bp['boxes'], colors_list):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        
        ax.set_title("Впевненість по класах (boxplot)")
        ax.set_ylabel("Ймовірність правильного класу")
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(output_dir, "08_confidence_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    return path


def save_summary_report(history: dict, eval_results: dict = None,
                         data_info: dict = None, output_dir: str = None) -> str:
    """Зберігає текстовий звіт."""
    output_dir = output_dir or os.getcwd()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    report_lines = [
        "=" * 70,
        "   DERMANET — ЗВІТ НАВЧАННЯ ТА ОЦІНКИ МОДЕЛІ",
        f"   Дата: {timestamp}",
        "=" * 70,
        "",
    ]

    if eval_results is not None:
        report_lines += [
            "ЗАГАЛЬНІ МЕТРИКИ:",
            f"  Accuracy:        {eval_results['accuracy']*100:.2f}%",
            f"  F1 (macro):      {eval_results['f1_macro']*100:.2f}%",
            f"  F1 (weighted):   {eval_results['f1_weighted']*100:.2f}%",
            f"  Precision:       {eval_results['precision']*100:.2f}%",
            f"  Recall:          {eval_results['recall']*100:.2f}%",
        ]
        if eval_results.get('auc'):
            report_lines.append(f"  AUC-ROC:         {eval_results['auc']*100:.2f}%")

        report_lines += [
            "",
            "МЕТРИКИ ПО КЛАСАХ:",
            f"{'Клас':<10} {'Precision':>12} {'Recall':>10} {'F1':>10} {'Support':>10}",
            "-" * 55,
        ]
        report = eval_results['classification_report']
        for i in range(NUM_CLASSES):
            lbl = IDX_TO_LABEL[i]
            r = report.get(lbl, {})
            report_lines.append(
                f"{lbl.upper():<10} "
                f"{r.get('precision',0)*100:>11.1f}% "
                f"{r.get('recall',0)*100:>9.1f}% "
                f"{r.get('f1-score',0)*100:>9.1f}% "
                f"{int(r.get('support',0)):>10}"
            )
    else:
        report_lines += [
            "ЗАГАЛЬНІ МЕТРИКИ:",
            "  Оцінка на тестовій вибірці не була проведена.",
        ]

    if history.get('epochs'):
        report_lines += [
            "",
            "НАВЧАННЯ:",
            f"  Епохи:           {len(history['epochs'])}",
            f"  Кінцева Train Acc: {history['train_acc'][-1]*100:.2f}%",
            f"  Кінцева Val Acc:   {history['val_acc'][-1]*100:.2f}%",
            f"  Найкраща Val Acc:  {max(history['val_acc'])*100:.2f}%",
        ]
    
    report_lines += ["", "=" * 70]

    path = os.path.join(output_dir, "00_summary_report.txt")
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    return path
    
    report_lines += [
        "",
        "МЕТРИКИ ПО КЛАСАХ:",
        f"{'Клас':<10} {'Precision':>12} {'Recall':>10} {'F1':>10} {'Support':>10}",
        "-" * 55,
    ]
    
    report = eval_results['classification_report']
    for i in range(NUM_CLASSES):
        lbl = IDX_TO_LABEL[i]
        r = report.get(lbl, {})
        report_lines.append(
            f"{lbl.upper():<10} "
            f"{r.get('precision',0)*100:>11.1f}% "
            f"{r.get('recall',0)*100:>9.1f}% "
            f"{r.get('f1-score',0)*100:>9.1f}% "
            f"{int(r.get('support',0)):>10}"
        )
    
    if history['epochs']:
        report_lines += [
            "",
            "НАВЧАННЯ:",
            f"  Епохи:           {len(history['epochs'])}",
            f"  Кінцева Train Acc: {history['train_acc'][-1]*100:.2f}%",
            f"  Кінцева Val Acc:   {history['val_acc'][-1]*100:.2f}%",
            f"  Найкраща Val Acc:  {max(history['val_acc'])*100:.2f}%",
        ]
    
    report_lines += ["", "=" * 70]
    
    path = os.path.join(output_dir, "00_summary_report.txt")
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    return path