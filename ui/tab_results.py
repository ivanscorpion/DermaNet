# -*- coding: utf-8 -*-
"""
Вкладка результатів — перегляд графіків та метрик
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import numpy as np

from utils.theme import COLORS, FONTS, DISEASE_CLASSES
from ui.widgets import ModernButton, MetricBadge


class ResultsTab:
    """Вкладка для перегляду результатів навчання та графіків."""
    
    def __init__(self, parent, shared_state: dict):
        self.shared_state = shared_state
        self._plot_images  = {}
        self._current_plot = None
        
        self.frame = tk.Frame(parent, bg=COLORS['bg_dark'])
        self._build_ui()
    
    def _build_ui(self):
        # Верхня панель заголовку
        header = tk.Frame(self.frame, bg=COLORS['bg_dark'])
        header.pack(fill='x', padx=16, pady=(12, 0))
        
        tk.Label(header, text="📊  Результати навчання та оцінки",
                  bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                  font=FONTS['heading']).pack(side='left')
        
        # Кнопки дій
        btn_row = tk.Frame(header, bg=COLORS['bg_dark'])
        btn_row.pack(side='right')
        
        ModernButton(btn_row, text="Відкрити папку", icon="📁",
                      style='secondary',
                      command=self._open_results_dir).pack(side='left', padx=(0, 6))
        ModernButton(btn_row, text="Оновити", icon="🔄",
                      style='secondary',
                      command=self.refresh).pack(side='left')
        
        tk.Frame(self.frame, bg=COLORS['border'], height=1).pack(fill='x', padx=16, pady=8)
        
        # Метрики зверху
        self._metrics_frame = tk.Frame(self.frame, bg=COLORS['bg_dark'])
        self._metrics_frame.pack(fill='x', padx=16, pady=(0, 8))
        self._build_metrics_row()
        
        tk.Frame(self.frame, bg=COLORS['border'], height=1).pack(fill='x', padx=16, pady=4)
        
        # Notebook: графіки | аналіз матриці
        nb_style = ttk.Style()
        nb_style.theme_use('default')
        nb_style.configure('Results.TNotebook',
                            background=COLORS['bg_dark'], borderwidth=0)
        nb_style.configure('Results.TNotebook.Tab',
                            background=COLORS['bg_medium'],
                            foreground=COLORS['text_secondary'],
                            font=FONTS['label_bold'],
                            padding=[14, 6], borderwidth=0)
        nb_style.map('Results.TNotebook.Tab',
                     background=[('selected', COLORS['bg_light'])],
                     foreground=[('selected', COLORS['accent_blue'])])

        self._notebook = ttk.Notebook(self.frame, style='Results.TNotebook')
        self._notebook.pack(fill='both', expand=True, padx=16, pady=(4, 16))

        # Вкладка 1 — Графіки
        plots_frame = tk.Frame(self._notebook, bg=COLORS['bg_dark'])
        self._notebook.add(plots_frame, text='📈  Графіки')

        # Вкладка 2 — Аналіз матриці помилок
        self._cm_tab_frame = tk.Frame(self._notebook, bg=COLORS['bg_dark'])
        self._notebook.add(self._cm_tab_frame, text='🔢  Аналіз матриці помилок')
        self._build_confusion_analysis_tab(self._cm_tab_frame)

        # Будуємо вміст вкладки графіків
        content = plots_frame
        
        # === ЛІВА: Список графіків ===
        left = tk.Frame(content, bg=COLORS['bg_medium'], width=220)
        left.pack(side='left', fill='y', padx=(0, 8))
        left.pack_propagate(False)
        
        tk.Label(left, text="📂  Графіки",
                  bg=COLORS['bg_medium'], fg=COLORS['text_primary'],
                  font=FONTS['subhead']).pack(anchor='w', padx=12, pady=(12, 6))
        
        tk.Frame(left, bg=COLORS['border'], height=1).pack(fill='x', padx=12)
        
        # Список графіків
        self._plot_list = tk.Listbox(
            left,
            bg=COLORS['bg_medium'],
            fg=COLORS['text_secondary'],
            selectbackground=COLORS['bg_light'],
            selectforeground=COLORS['accent_blue'],
            font=FONTS['label'],
            relief='flat', bd=0,
            activestyle='none',
            cursor='hand2',
        )
        self._plot_list.pack(fill='both', expand=True, padx=4, pady=4)
        self._plot_list.bind('<<ListboxSelect>>', self._on_plot_select)
        
        # Кнопки дій
        btn_frame = tk.Frame(left, bg=COLORS['bg_medium'])
        btn_frame.pack(fill='x', padx=8, pady=8)
        
        ModernButton(btn_frame, text="Зберегти всі", style='secondary',
                      command=self._save_all_plots).pack(fill='x', pady=(0, 4))
        ModernButton(btn_frame, text="Звіт .txt", style='secondary',
                      command=self._open_report).pack(fill='x')
        
        # === ПРАВА: Перегляд графіку ===
        right = tk.Frame(content, bg=COLORS['bg_medium'])
        right.pack(side='right', fill='both', expand=True)
        
        # Назва графіку
        self._plot_title = tk.Label(right, text="Оберіть графік зі списку",
                                     bg=COLORS['bg_medium'],
                                     fg=COLORS['text_secondary'],
                                     font=FONTS['subhead'])
        self._plot_title.pack(anchor='w', padx=12, pady=(12, 4))
        
        tk.Frame(right, bg=COLORS['border'], height=1).pack(fill='x', padx=12, pady=4)
        
        # Canvas для зображення
        self._img_frame = tk.Frame(right, bg=COLORS['bg_medium'])
        self._img_frame.pack(fill='both', expand=True, padx=8, pady=8)
        
        self._img_canvas = tk.Canvas(self._img_frame,
                                      bg=COLORS['bg_dark'],
                                      highlightthickness=0,
                                      cursor='hand2')
        self._img_canvas.pack(fill='both', expand=True)
        
        # Навігаційні кнопки
        nav = tk.Frame(right, bg=COLORS['bg_medium'])
        nav.pack(fill='x', padx=12, pady=(0, 8))
        
        self._btn_prev = ModernButton(nav, text="◀ Попередній",
                                       style='secondary',
                                       command=self._prev_plot)
        self._btn_prev.pack(side='left')
        
        self._btn_next = ModernButton(nav, text="Наступний ▶",
                                       style='secondary',
                                       command=self._next_plot)
        self._btn_next.pack(side='right')
        
        self._plot_index_label = tk.Label(nav, text="",
                                           bg=COLORS['bg_medium'],
                                           fg=COLORS['text_secondary'],
                                           font=FONTS['label'])
        self._plot_index_label.pack(side='left', padx=12)
        
        # Початковий порожній стан
        self._show_empty_state()
    
    def _build_metrics_row(self):
        """Рядок з метриками зверху."""
        for w in self._metrics_frame.winfo_children():
            w.destroy()
        
        eval_r = self.shared_state.get('eval_results')
        model  = self.shared_state.get('model')
        
        if eval_r is None:
            tk.Label(self._metrics_frame,
                      text="Метрики недоступні. Навчіть модель для перегляду результатів.",
                      bg=COLORS['bg_dark'], fg=COLORS['text_muted'],
                      font=FONTS['label']).pack(anchor='w')
            return
        
        defs = [
            ('🎯 Accuracy',   f"{eval_r['accuracy']*100:.2f}%",  COLORS['accent_blue']),
            ('📐 F1 Macro',   f"{eval_r['f1_macro']*100:.2f}%",  COLORS['accent_green']),
            ('📏 Precision',  f"{eval_r['precision']*100:.2f}%", COLORS['accent_yellow']),
            ('📡 Recall',     f"{eval_r['recall']*100:.2f}%",    COLORS['accent_orange']),
        ]
        if eval_r.get('auc'):
            defs.append(('📈 AUC-ROC', f"{eval_r['auc']*100:.2f}%", COLORS['accent_purple']))
        
        if model:
            import time as _t
            mins = model.training_time / 60
            defs.append(('⏱️ Час навч.', f"{mins:.1f} хв", COLORS['text_secondary']))
        
        for i, (label, value, color) in enumerate(defs):
            card = tk.Frame(self._metrics_frame, bg=COLORS['bg_card'])
            card.grid(row=0, column=i, padx=4, sticky='ew')
            self._metrics_frame.columnconfigure(i, weight=1)
            
            tk.Label(card, text=value, bg=COLORS['bg_card'], fg=color,
                      font=("Segoe UI", 16, "bold")).pack(pady=(10, 2))
            tk.Label(card, text=label, bg=COLORS['bg_card'],
                      fg=COLORS['text_secondary'],
                      font=FONTS['small']).pack(pady=(0, 10))
    
    def _show_empty_state(self):
        self._img_canvas.delete('all')
        w = self._img_canvas.winfo_width() or 600
        h = self._img_canvas.winfo_height() or 400
        self._img_canvas.create_text(
            300, 200,
            text="📊\n\nГрафіки з'являться після навчання моделі",
            fill=COLORS['text_muted'], font=FONTS['body'],
            justify='center'
        )
    
    def refresh(self):
        """Оновлення вкладки після навчання."""
        self._build_metrics_row()
        self._load_plots()
        self._refresh_confusion_analysis()
    
    def _load_plots(self):
        """Завантаження графіків з папки результатів."""
        results_dir = self.shared_state.get('results_dir')
        if not results_dir:
            return
        
        plots_dir = os.path.join(results_dir, "plots")
        if not os.path.isdir(plots_dir):
            return
        
        self._plot_list.delete(0, 'end')
        self._plot_images.clear()
        
        plot_files = sorted([
            f for f in os.listdir(plots_dir)
            if f.endswith('.png')
        ])
        
        plot_names = {
            '01_training_curves.png':    '📈 Криві навчання',
            '02_confusion_matrix.png':   '🔢 Матриця плутанини',
            '03_class_metrics.png':      '📊 Метрики по класах',
            '04_roc_curves.png':         '📉 ROC криві',
            '05_data_distribution.png':  '🥧 Розподіл даних',
            '06_prediction_analysis.png':'🎯 Аналіз передбачень',
            '07_metrics_dashboard.png':  '🏆 Зведений дашборд',
            '08_confidence_analysis.png':'🔍 Аналіз впевненості',
        }
        
        self._plot_paths = []
        for fname in plot_files:
            path = os.path.join(plots_dir, fname)
            name = plot_names.get(fname, fname)
            self._plot_list.insert('end', f"  {name}")
            self._plot_paths.append((name, path))
        
        if self._plot_paths:
            self._plot_list.selection_set(0)
            self._load_plot_image(0)
    
    def _on_plot_select(self, event):
        sel = self._plot_list.curselection()
        if sel:
            self._load_plot_image(sel[0])
    
    def _load_plot_image(self, index: int):
        """Завантаження та відображення графіку."""
        if not hasattr(self, '_plot_paths') or not self._plot_paths:
            return
        
        index = max(0, min(index, len(self._plot_paths) - 1))
        self._current_plot_index = index
        
        name, path = self._plot_paths[index]
        self._plot_title.config(text=name)
        self._plot_index_label.config(
            text=f"{index+1} / {len(self._plot_paths)}"
        )
        
        try:
            from PIL import Image, ImageTk
            
            img = Image.open(path)
            
            # Підлаштування під розмір canvas
            self._img_canvas.update_idletasks()
            cw = max(self._img_canvas.winfo_width(), 400)
            ch = max(self._img_canvas.winfo_height(), 300)
            
            img.thumbnail((cw, ch), Image.LANCZOS)
            
            self._current_tk_img = ImageTk.PhotoImage(img)
            self._img_canvas.delete('all')
            
            x = cw // 2
            y = ch // 2
            self._img_canvas.create_image(x, y, anchor='center',
                                           image=self._current_tk_img)
            
            # Клік для збільшення
            self._img_canvas.bind('<Button-1>',
                                   lambda e, p=path: self._open_full_image(p))
        
        except Exception as e:
            self._img_canvas.delete('all')
            self._img_canvas.create_text(
                300, 200, text=f"Помилка завантаження:\n{e}",
                fill=COLORS['accent_orange'], font=FONTS['body'],
                justify='center'
            )
    
    def _open_full_image(self, path: str):
        """Відкриття зображення у системному переглядачі."""
        try:
            import subprocess, sys
            if sys.platform == 'win32':
                os.startfile(path)
            elif sys.platform == 'darwin':
                subprocess.run(['open', path])
            else:
                subprocess.run(['xdg-open', path])
        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося відкрити файл:\n{e}")
    
    def _prev_plot(self):
        if hasattr(self, '_current_plot_index') and self._current_plot_index > 0:
            new_idx = self._current_plot_index - 1
            self._plot_list.selection_clear(0, 'end')
            self._plot_list.selection_set(new_idx)
            self._load_plot_image(new_idx)
    
    def _next_plot(self):
        if hasattr(self, '_current_plot_index') and hasattr(self, '_plot_paths'):
            if self._current_plot_index < len(self._plot_paths) - 1:
                new_idx = self._current_plot_index + 1
                self._plot_list.selection_clear(0, 'end')
                self._plot_list.selection_set(new_idx)
                self._load_plot_image(new_idx)
    
    def _open_results_dir(self):
        results_dir = self.shared_state.get('results_dir')
        if not results_dir:
            messagebox.showinfo("Інформація",
                                 "Папка результатів ще не створена.\n"
                                 "Запустіть навчання моделі.")
            return
        
        try:
            import subprocess, sys
            plots_dir = os.path.join(results_dir, "plots")
            target = plots_dir if os.path.isdir(plots_dir) else results_dir
            if sys.platform == 'win32':
                os.startfile(target)
            elif sys.platform == 'darwin':
                subprocess.run(['open', target])
            else:
                subprocess.run(['xdg-open', target])
        except Exception as e:
            messagebox.showerror("Помилка", str(e))
    
    def _save_all_plots(self):
        """Копіювання всіх графіків у вибрану папку."""
        if not hasattr(self, '_plot_paths') or not self._plot_paths:
            messagebox.showinfo("Інформація", "Немає графіків для збереження.")
            return
        
        dest = filedialog.askdirectory(title="Оберіть папку для збереження графіків")
        if not dest:
            return
        
        import shutil
        count = 0
        for name, path in self._plot_paths:
            try:
                shutil.copy2(path, os.path.join(dest, os.path.basename(path)))
                count += 1
            except Exception:
                pass
        
        messagebox.showinfo("Готово", f"Збережено {count} графіків у:\n{dest}")
    
    def _build_confusion_analysis_tab(self, parent: tk.Frame):
        """Побудова панелі аналізу матриці помилок."""
        # Заголовок
        header = tk.Frame(parent, bg=COLORS['bg_dark'])
        header.pack(fill='x', padx=12, pady=(12, 4))
        tk.Label(header, text="🔢  Детальний аналіз матриці помилок",
                 bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                 font=FONTS['heading']).pack(side='left')

        tk.Frame(parent, bg=COLORS['border'], height=1).pack(fill='x', padx=12, pady=4)

        # Контейнер з прокруткою
        outer = tk.Frame(parent, bg=COLORS['bg_dark'])
        outer.pack(fill='both', expand=True, padx=12, pady=(0, 12))

        # Canvas + scrollbar для прокрутки
        self._cm_canvas = tk.Canvas(outer, bg=COLORS['bg_dark'],
                                     highlightthickness=0)
        vsb = ttk.Scrollbar(outer, orient='vertical',
                              command=self._cm_canvas.yview)
        vsb.pack(side='right', fill='y')
        self._cm_canvas.pack(side='left', fill='both', expand=True)
        self._cm_canvas.configure(yscrollcommand=vsb.set)

        self._cm_inner = tk.Frame(self._cm_canvas, bg=COLORS['bg_dark'])
        self._cm_window = self._cm_canvas.create_window(
            (0, 0), window=self._cm_inner, anchor='nw')

        self._cm_inner.bind('<Configure>',
            lambda e: self._cm_canvas.configure(
                scrollregion=self._cm_canvas.bbox('all')))
        self._cm_canvas.bind('<Configure>',
            lambda e: self._cm_canvas.itemconfig(
                self._cm_window, width=e.width))

        # Початково — заглушка
        self._cm_placeholder = tk.Label(
            self._cm_inner,
            text="🔢\n\nАналіз з'явиться після навчання моделі",
            bg=COLORS['bg_dark'], fg=COLORS['text_muted'],
            font=FONTS['body'], justify='center')
        self._cm_placeholder.pack(pady=80)

    def _refresh_confusion_analysis(self):
        """Оновлення аналізу матриці після навчання."""
        eval_r = self.shared_state.get('eval_results')
        if eval_r is None:
            return

        # Очищаємо вміст
        for w in self._cm_inner.winfo_children():
            w.destroy()

        cm = eval_r.get('confusion_matrix')
        report = eval_r.get('classification_report', {})
        if cm is None:
            return

        cm = np.array(cm)
        n = cm.shape[0]

        # Назви класів
        cls_keys = list(DISEASE_CLASSES.keys())
        class_names = [DISEASE_CLASSES[k]['abbr'] if k in DISEASE_CLASSES
                        else f'Class {i}' for i, k in enumerate(cls_keys[:n])]
        class_full  = [DISEASE_CLASSES[k]['name'] if k in DISEASE_CLASSES
                        else f'Class {i}' for i, k in enumerate(cls_keys[:n])]
        class_colors = [DISEASE_CLASSES[k]['color'] if k in DISEASE_CLASSES
                         else COLORS['accent_blue'] for k in cls_keys[:n]]

        # ── 1. Загальна статистика ─────────────────────────────────────────
        total_samples = int(cm.sum())
        correct = int(np.trace(cm))
        wrong   = total_samples - correct

        stat_frame = tk.Frame(self._cm_inner, bg=COLORS['bg_dark'])
        stat_frame.pack(fill='x', pady=(8, 4))

        stats = [
            ('Всього зразків',   str(total_samples), COLORS['text_primary']),
            ('Правильно',        f'{correct} ({correct/total_samples*100:.1f}%)', COLORS['accent_green']),
            ('Неправильно',      f'{wrong} ({wrong/total_samples*100:.1f}%)',    COLORS['accent_orange']),
        ]
        for label, value, color in stats:
            card = tk.Frame(stat_frame, bg=COLORS['bg_card'])
            card.pack(side='left', padx=4, pady=4, ipadx=16, ipady=8)
            tk.Label(card, text=value, bg=COLORS['bg_card'],
                     fg=color, font=("Segoe UI", 15, "bold")).pack(pady=(6,2))
            tk.Label(card, text=label, bg=COLORS['bg_card'],
                     fg=COLORS['text_secondary'],
                     font=FONTS['small']).pack(pady=(0, 6))

        tk.Frame(self._cm_inner, bg=COLORS['border'],
                  height=1).pack(fill='x', pady=8)

        # ── 2. Таблиця по класах: TP FP FN TN Precision Recall F1 ─────────
        tk.Label(self._cm_inner,
                 text="📋  Метрики по класах (з матриці помилок)",
                 bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                 font=FONTS['subhead']).pack(anchor='w', pady=(0, 6))

        tbl_frame = tk.Frame(self._cm_inner, bg=COLORS['bg_medium'])
        tbl_frame.pack(fill='x', pady=(0, 8))

        headers = ['Клас', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall', 'F1', 'Support']
        col_widths = [10, 6, 6, 6, 8, 10, 10, 10, 8]

        # Заголовки таблиці
        hdr_row = tk.Frame(tbl_frame, bg=COLORS['bg_light'])
        hdr_row.pack(fill='x')
        for h, w in zip(headers, col_widths):
            tk.Label(hdr_row, text=h, width=w,
                     bg=COLORS['bg_light'], fg=COLORS['accent_blue'],
                     font=FONTS['small_bold'],
                     anchor='center').pack(side='left', padx=2, pady=4)

        # Рядки по класах
        for i in range(n):
            tp = int(cm[i, i])
            fp = int(cm[:, i].sum() - tp)
            fn = int(cm[i, :].sum() - tp)
            tn = int(cm.sum() - tp - fp - fn)
            prec   = tp / (tp + fp + 1e-9)
            rec    = tp / (tp + fn + 1e-9)
            f1     = 2 * prec * rec / (prec + rec + 1e-9)
            support = int(cm[i, :].sum())

            # Колір рядка залежно від F1
            if f1 >= 0.8:
                row_fg = COLORS['accent_green']
            elif f1 >= 0.5:
                row_fg = COLORS['accent_yellow']
            else:
                row_fg = COLORS['accent_orange']

            row_bg = COLORS['bg_card'] if i % 2 == 0 else COLORS['bg_medium']
            row = tk.Frame(tbl_frame, bg=row_bg)
            row.pack(fill='x')

            vals = [
                (class_names[i], class_colors[i]),
                (str(tp),        COLORS['accent_green']),
                (str(fp),        COLORS['accent_orange']),
                (str(fn),        COLORS['accent_orange']),
                (str(tn),        COLORS['text_secondary']),
                (f'{prec:.3f}',  row_fg),
                (f'{rec:.3f}',   row_fg),
                (f'{f1:.3f}',    row_fg),
                (str(support),   COLORS['text_secondary']),
            ]
            for (txt, fg), w in zip(vals, col_widths):
                tk.Label(row, text=txt, width=w,
                         bg=row_bg, fg=fg,
                         font=FONTS['small'],
                         anchor='center').pack(side='left', padx=2, pady=3)

        tk.Frame(self._cm_inner, bg=COLORS['border'],
                  height=1).pack(fill='x', pady=8)

        # ── 3. Найгірші помилки (найчастіші сплутування) ──────────────────
        tk.Label(self._cm_inner,
                 text="⚠️  Найчастіші помилки класифікації",
                 bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                 font=FONTS['subhead']).pack(anchor='w', pady=(0, 6))

        errors_frame = tk.Frame(self._cm_inner, bg=COLORS['bg_dark'])
        errors_frame.pack(fill='x', pady=(0, 8))

        # Знаходимо топ-5 позадіагональних елементів
        cm_off = cm.copy()
        np.fill_diagonal(cm_off, 0)
        flat_idx = np.argsort(cm_off.ravel())[::-1][:8]
        top_errors = [(divmod(idx, n), int(cm_off.ravel()[idx]))
                       for idx in flat_idx if cm_off.ravel()[idx] > 0]

        if not top_errors:
            tk.Label(errors_frame, text="Немає помилок класифікації! 🎉",
                     bg=COLORS['bg_dark'], fg=COLORS['accent_green'],
                     font=FONTS['body']).pack(anchor='w')
        else:
            # Заголовки
            err_hdr = tk.Frame(errors_frame, bg=COLORS['bg_light'])
            err_hdr.pack(fill='x')
            for h, w in [('Справжній клас', 18), ('Передбачений як', 18),
                          ('Кількість', 10), ('% від справжніх', 16)]:
                tk.Label(err_hdr, text=h, width=w,
                         bg=COLORS['bg_light'], fg=COLORS['accent_blue'],
                         font=FONTS['small_bold'],
                         anchor='center').pack(side='left', padx=2, pady=4)

            for rank, ((true_i, pred_j), count) in enumerate(top_errors):
                pct = count / max(cm[true_i, :].sum(), 1) * 100
                row_bg = COLORS['bg_card'] if rank % 2 == 0 else COLORS['bg_medium']
                row = tk.Frame(errors_frame, bg=row_bg)
                row.pack(fill='x')

                true_name = (f"{class_names[true_i]} — "
                              f"{class_full[true_i][:28]}") if true_i < len(class_names) else '?'
                pred_name = (f"{class_names[pred_j]} — "
                              f"{class_full[pred_j][:28]}") if pred_j < len(class_names) else '?'

                severity_color = (COLORS['error_text'] if pct > 30
                                  else COLORS['accent_yellow'] if pct > 15
                                  else COLORS['text_secondary'])

                vals = [
                    (true_name, class_colors[true_i]  if true_i < len(class_colors) else COLORS['text_primary'], 18),
                    (pred_name, class_colors[pred_j]  if pred_j < len(class_colors) else COLORS['text_primary'], 18),
                    (str(count), COLORS['text_primary'], 10),
                    (f'{pct:.1f}%', severity_color, 16),
                ]
                for txt, fg, w in vals:
                    tk.Label(row, text=txt, width=w,
                             bg=row_bg, fg=fg,
                             font=FONTS['small'],
                             anchor='center').pack(side='left', padx=2, pady=3)

        tk.Frame(self._cm_inner, bg=COLORS['border'],
                  height=1).pack(fill='x', pady=8)

        # ── 4. Найкращі та найгірші класи ─────────────────────────────────
        tk.Label(self._cm_inner,
                 text="🏆  Рейтинг класів за F1",
                 bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                 font=FONTS['subhead']).pack(anchor='w', pady=(0, 6))

        # Обчислюємо F1 для кожного класу
        f1_scores = []
        for i in range(n):
            tp = int(cm[i, i])
            fp = int(cm[:, i].sum() - tp)
            fn = int(cm[i, :].sum() - tp)
            prec = tp / (tp + fp + 1e-9)
            rec  = tp / (tp + fn + 1e-9)
            f1   = 2 * prec * rec / (prec + rec + 1e-9)
            f1_scores.append((i, f1, class_names[i], class_full[i],
                               class_colors[i]))

        f1_sorted = sorted(f1_scores, key=lambda x: x[1], reverse=True)

        rank_frame = tk.Frame(self._cm_inner, bg=COLORS['bg_dark'])
        rank_frame.pack(fill='x', pady=(0, 12))

        for rank, (i, f1, abbr, full_name, color) in enumerate(f1_sorted):
            medal = ['🥇', '🥈', '🥉'][rank] if rank < 3 else f'{rank+1}.'
            bar_pct = max(int(f1 * 300), 4)
            row = tk.Frame(rank_frame, bg=COLORS['bg_card'])
            row.pack(fill='x', pady=2)

            tk.Label(row, text=medal, width=3,
                     bg=COLORS['bg_card'], fg=COLORS['text_primary'],
                     font=FONTS['label']).pack(side='left', padx=(8, 4), pady=4)
            tk.Label(row, text=abbr, width=7,
                     bg=COLORS['bg_card'], fg=color,
                     font=FONTS['label_bold']).pack(side='left')
            tk.Label(row, text=f'{full_name[:35]}', width=36,
                     bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                     font=FONTS['small'], anchor='w').pack(side='left')

            # Прогрес-бар F1
            bar_bg = tk.Frame(row, bg=COLORS['bg_medium'],
                               width=300, height=14)
            bar_bg.pack(side='left', padx=8)
            bar_bg.pack_propagate(False)
            bar_fill = tk.Frame(bar_bg, bg=color,
                                 width=bar_pct, height=14)
            bar_fill.place(x=0, y=0)

            tk.Label(row, text=f'F1 = {f1:.3f}', width=12,
                     bg=COLORS['bg_card'], fg=COLORS['text_primary'],
                     font=FONTS['label_bold']).pack(side='left', padx=8)

        # Оновлюємо scrollregion
        self._cm_inner.update_idletasks()
        self._cm_canvas.configure(
            scrollregion=self._cm_canvas.bbox('all'))

    def _open_report(self):
        """Відкриття текстового звіту."""
        results_dir = self.shared_state.get('results_dir')
        if not results_dir:
            messagebox.showinfo("Інформація", "Результати ще не доступні.")
            return
        
        report_path = os.path.join(results_dir, "plots", "00_summary_report.txt")
        if not os.path.isfile(report_path):
            messagebox.showinfo("Інформація", "Звіт ще не створено.")
            return
        
        # Вікно перегляду
        win = tk.Toplevel(self.frame)
        win.title("Звіт навчання — DermaNet")
        win.geometry("700x500")
        win.configure(bg=COLORS['bg_dark'])
        
        text = tk.Text(win, bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                        font=FONTS['mono'], padx=20, pady=20,
                        relief='flat', state='normal')
        sb = ttk.Scrollbar(win, command=text.yview)
        sb.pack(side='right', fill='y')
        text.pack(fill='both', expand=True)
        text.configure(yscrollcommand=sb.set)
        
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                text.insert('end', f.read())
        except Exception as e:
            text.insert('end', f"Помилка читання: {e}")
        
        text.config(state='disabled')
