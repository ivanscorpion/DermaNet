# -*- coding: utf-8 -*-
"""
Вкладка навчання моделі
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import time

from utils.theme import COLORS, FONTS, DEFAULT_TRAINING_PARAMS, DISEASE_CLASSES
from ui.widgets import (CardFrame, ModernButton, LogConsole,
                         MetricBadge, ProgressSection)


class TrainingTab:
    """Вкладка для налаштування та запуску навчання."""
    
    def __init__(self, parent, shared_state: dict, on_complete_cb=None):
        self.shared_state  = shared_state
        self.on_complete_cb = on_complete_cb
        self._stop_event   = threading.Event()
        self._is_training  = False
        
        self.frame = tk.Frame(parent, bg=COLORS['bg_dark'])
        self._build_ui()
    
    def _build_ui(self):
        # Головний макет: ліва панель (налаштування) + права панель (логи)
        paned = tk.PanedWindow(self.frame, orient='horizontal',
                                bg=COLORS['border'], sashwidth=2,
                                sashrelief='flat')
        paned.pack(fill='both', expand=True, padx=0, pady=0)
        
        # === ЛІВА ПАНЕЛЬ — Налаштування ===
        left = tk.Frame(paned, bg=COLORS['bg_dark'])
        paned.add(left, width=380, minsize=320)
        
        canvas = tk.Canvas(left, bg=COLORS['bg_dark'],
                            highlightthickness=0)
        sb = ttk.Scrollbar(left, orient='vertical', command=canvas.yview,
                            style='Vertical.TScrollbar')
        scroll_frame = tk.Frame(canvas, bg=COLORS['bg_dark'])
        
        scroll_frame.bind('<Configure>',
            lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=scroll_frame, anchor='nw')
        canvas.configure(yscrollcommand=sb.set)
        
        sb.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        
        # Прив'язка скролу
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind('<MouseWheel>', _on_mousewheel)
        scroll_frame.bind('<MouseWheel>', _on_mousewheel)
        
        self._build_left_panel(scroll_frame)
        
        # === ПРАВА ПАНЕЛЬ — Логи + прогрес ===
        right = tk.Frame(paned, bg=COLORS['bg_medium'])
        paned.add(right, minsize=400)
        self._build_right_panel(right)
    
    def _build_left_panel(self, parent):
        pad = {'padx': 12, 'pady': 6}
        
        # --- Заголовок ---
        tk.Label(parent, text="⚙️  Налаштування навчання",
                  bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                  font=FONTS['heading']).pack(anchor='w', **pad)
        
        tk.Frame(parent, bg=COLORS['border'], height=1).pack(fill='x', padx=12)
        
        # --- Датасет ---
        ds_card = self._make_card(parent, "📁  Датасет", COLORS['accent_blue'])
        
        tk.Label(ds_card, text="Шлях до папки HAM10000:",
                  bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                  font=FONTS['label']).pack(anchor='w')
        
        path_row = tk.Frame(ds_card, bg=COLORS['bg_card'])
        path_row.pack(fill='x', pady=4)
        
        self._dataset_path = tk.StringVar()
        tk.Entry(path_row, textvariable=self._dataset_path,
                  bg=COLORS['bg_light'], fg=COLORS['text_primary'],
                  insertbackground=COLORS['text_primary'],
                  relief='flat', font=FONTS['small'],
                  bd=4).pack(side='left', fill='x', expand=True)
        
        ModernButton(path_row, text="Огляд", style='secondary',
                      command=self._browse_dataset).pack(side='right', padx=(6, 0))
        
        tk.Label(ds_card, text="Зовнішній тестовий датасет (опційно):",
                  bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                  font=FONTS['label']).pack(anchor='w', pady=(8, 0))
        
        external_row = tk.Frame(ds_card, bg=COLORS['bg_card'])
        external_row.pack(fill='x', pady=4)
        
        self._external_test_dir = tk.StringVar()
        tk.Entry(external_row, textvariable=self._external_test_dir,
                  bg=COLORS['bg_light'], fg=COLORS['text_primary'],
                  insertbackground=COLORS['text_primary'],
                  relief='flat', font=FONTS['small'],
                  bd=4).pack(side='left', fill='x', expand=True)
        
        ModernButton(external_row, text="Огляд", style='secondary',
                      command=self._browse_external_test).pack(side='right', padx=(6, 0))
        
        tk.Label(ds_card,
                  text="💡 Якщо вкажеш іншу папку, вона буде використана як чистий тест.",
                  bg=COLORS['bg_card'], fg=COLORS['text_muted'],
                  font=("Segoe UI", 8)).pack(anchor='w')
        
        # Ліміт зразків
        tk.Label(ds_card, text="Макс. зразків (0 = всі):",
                  bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                  font=FONTS['label']).pack(anchor='w', pady=(8, 0))
        
        self._max_samples = tk.IntVar(value=0)
        samples_row = tk.Frame(ds_card, bg=COLORS['bg_card'])
        samples_row.pack(fill='x')
        
        ttk.Scale(samples_row, from_=0, to=10000, variable=self._max_samples,
                   orient='horizontal', style='TScale',
                   command=lambda v: self._max_samples.set(int(float(v)))
                   ).pack(side='left', fill='x', expand=True, pady=4)
        
        tk.Label(samples_row, textvariable=self._max_samples,
                  bg=COLORS['bg_card'], fg=COLORS['accent_blue'],
                  font=FONTS['label_bold'], width=6).pack(side='right')
        
        tk.Label(ds_card,
                  text="💡 0 = повний датасет (~10015 зображень)",
                  bg=COLORS['bg_card'], fg=COLORS['text_muted'],
                  font=("Segoe UI", 8)).pack(anchor='w')
        
        # --- Розбиття даних ---
        split_card = self._make_card(parent, "🔀  Розбиття даних", COLORS['accent_green'])
        
        for label, var_name, default, slider_max in [
            ("Тестова вибірка (%):", '_test_size', 0, 40),
            ("Валідаційна вибірка (%):", '_val_size', 20, 30),
        ]:
            tk.Label(split_card, text=label, bg=COLORS['bg_card'],
                      fg=COLORS['text_secondary'],
                      font=FONTS['label']).pack(anchor='w')
            
            setattr(self, var_name, tk.IntVar(value=default))
            var = getattr(self, var_name)
            
            row = tk.Frame(split_card, bg=COLORS['bg_card'])
            row.pack(fill='x', pady=(2, 8))
            
            ttk.Scale(row, from_=0, to=slider_max, variable=var,
                       orient='horizontal',
                       command=lambda v, _v=var: _v.set(int(float(v)))
                       ).pack(side='left', fill='x', expand=True)
            
            tk.Label(row, textvariable=var, bg=COLORS['bg_card'],
                      fg=COLORS['accent_green'],
                      font=FONTS['label_bold'], width=4).pack(side='right')
        
        # --- Параметри зображень ---
        img_card = self._make_card(parent, "🖼️  Зображення", COLORS['accent_purple'])
        
        tk.Label(img_card, text="Розмір зображення (px):",
                  bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                  font=FONTS['label']).pack(anchor='w')
        
        self._image_size = tk.IntVar(value=128)
        size_row = tk.Frame(img_card, bg=COLORS['bg_card'])
        size_row.pack(fill='x', pady=(2, 6))
        
        for sz in [32, 64, 96, 128]:
            btn = tk.Button(size_row, text=str(sz),
                             bg=COLORS['bg_light'],
                             fg=COLORS['text_secondary'],
                             relief='flat', bd=0,
                             font=FONTS['label'],
                             padx=10, pady=4, cursor='hand2',
                             command=lambda s=sz: self._set_image_size(s))
            btn.pack(side='left', padx=2)
        
        self._size_label = tk.Label(img_card, text="Поточний: 64px",
                                     bg=COLORS['bg_card'],
                                     fg=COLORS['accent_purple'],
                                     font=FONTS['label_bold'])
        self._size_label.pack(anchor='w')
        
        # Аугментація
        self._augmentation = tk.BooleanVar(value=True)
        ttk.Checkbutton(img_card, text="Аугментація (балансування класів)",
                         variable=self._augmentation,
                         style='TCheckbutton').pack(anchor='w', pady=(8, 0))
        
        # --- Модель ---
        model_card = self._make_card(parent, "🧠  Архітектура моделі", COLORS['accent_yellow'])
        
        tk.Label(model_card, text="Тип моделі:",
                  bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                  font=FONTS['label']).pack(anchor='w')
        
        self._model_type = tk.StringVar(
            value="CNN ResNet18 (transfer learning — рекомендовано)"
        )
        model_combo = ttk.Combobox(model_card, textvariable=self._model_type,
                                    values=[
                                        "CNN ResNet18 (transfer learning — рекомендовано)",
                                        "Глибока нейромережа (Deep MLP)",
                                        "Оптимізована нейромережа (Regulated MLP)",
                                        "Гібридний метод (MLP + Random Forest)",
                                        "Порівняльний метод: Random Forest",
                                    ],
                                    state='readonly', font=FONTS['body'])
        model_combo.pack(fill='x', pady=(4, 0))
        model_combo.bind(
            '<<ComboboxSelected>>',
            lambda _e: self._on_model_type_changed()
        )
        tk.Label(
            model_card,
            text="ResNet18: ~5k train (швидко), 15 епох. GPU: cu124 wheel з pytorch.org",
            bg=COLORS['bg_card'], fg=COLORS['text_muted'],
            font=FONTS['small'], wraplength=320, justify='left',
        ).pack(anchor='w', pady=(4, 0))
        
        # --- Гіперпараметри ---
        hp_card = self._make_card(parent, "⚡  Гіперпараметри", COLORS['accent_orange'])
        
        for label, var_name, default, mn, mx in [
            ("Кількість епох:", '_epochs', 15, 5, 80),
            ("Розмір батчу:", '_batch_size', 32, 8, 256),
        ]:
            tk.Label(hp_card, text=label, bg=COLORS['bg_card'],
                      fg=COLORS['text_secondary'],
                      font=FONTS['label']).pack(anchor='w')
            
            setattr(self, var_name, tk.IntVar(value=default))
            var = getattr(self, var_name)
            
            row = tk.Frame(hp_card, bg=COLORS['bg_card'])
            row.pack(fill='x', pady=(2, 8))
            
            ttk.Scale(row, from_=mn, to=mx, variable=var,
                       orient='horizontal',
                       command=lambda v, _v=var: _v.set(int(float(v)))
                       ).pack(side='left', fill='x', expand=True)
            
            tk.Label(row, textvariable=var, bg=COLORS['bg_card'],
                      fg=COLORS['accent_orange'],
                      font=FONTS['label_bold'], width=5).pack(side='right')
        
        # Learning rate
        tk.Label(hp_card, text="Швидкість навчання:",
                  bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                  font=FONTS['label']).pack(anchor='w')
        
        self._lr = tk.StringVar(value="0.0003")
        lr_combo = ttk.Combobox(hp_card, textvariable=self._lr,
                                  values=["0.0001", "0.0003", "0.0005", "0.001", "0.005", "0.01"],
                                  state='readonly', font=FONTS['body'])
        lr_combo.pack(fill='x', pady=(4, 0))
        
        # --- Збереження ---
        save_card = self._make_card(parent, "💾  Збереження", COLORS['accent_teal'])
        
        tk.Label(save_card, text="Папка для результатів:",
                  bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                  font=FONTS['label']).pack(anchor='w')
        
        results_row = tk.Frame(save_card, bg=COLORS['bg_card'])
        results_row.pack(fill='x', pady=4)
        
        self._results_dir = tk.StringVar(value=os.path.join(
            os.path.expanduser("~"), "DermaNet_Results"
        ))
        tk.Entry(results_row, textvariable=self._results_dir,
                  bg=COLORS['bg_light'], fg=COLORS['text_primary'],
                  insertbackground=COLORS['text_primary'],
                  relief='flat', font=FONTS['small'], bd=4
                  ).pack(side='left', fill='x', expand=True)
        
        ModernButton(results_row, text="Огляд", style='secondary',
                      command=self._browse_results).pack(side='right', padx=(6, 0))
        
        # --- Кнопки ---
        btn_frame = tk.Frame(parent, bg=COLORS['bg_dark'])
        btn_frame.pack(fill='x', padx=12, pady=16)
        
        self._btn_train = ModernButton(
            btn_frame, text="Розпочати навчання",
            icon="🚀", style='success',
            command=self._start_training
        )
        self._btn_train.pack(fill='x', pady=(0, 8))
        
        self._btn_stop = ModernButton(
            btn_frame, text="Зупинити",
            icon="⏹", style='danger',
            command=self._stop_training
        )
        self._btn_stop.pack(fill='x', pady=(0, 8))
        self._btn_stop.set_state(False)
        
        ModernButton(
            btn_frame, text="Завантажити модель",
            icon="📂", style='secondary',
            command=self._load_model
        ).pack(fill='x', pady=(0, 6))
        
        ModernButton(
            btn_frame, text="Скинути автозавантаження",
            icon="🗑️", style='secondary',
            command=self._forget_model
        ).pack(fill='x')
    
    def _build_right_panel(self, parent):
        """Права панель: статус, прогрес, метрики, лог."""
        
        # Заголовок
        header = tk.Frame(parent, bg=COLORS['bg_medium'])
        header.pack(fill='x', padx=16, pady=(12, 0))
        
        tk.Label(header, text="📟  Процес навчання",
                  bg=COLORS['bg_medium'], fg=COLORS['text_primary'],
                  font=FONTS['heading']).pack(anchor='w')
        
        tk.Frame(parent, bg=COLORS['border'], height=1).pack(fill='x', padx=16, pady=8)
        
        # Метрики в реальному часі
        metrics_frame = tk.Frame(parent, bg=COLORS['bg_medium'])
        metrics_frame.pack(fill='x', padx=16, pady=(0, 8))
        
        self._badges = {}
        badge_defs = [
            ('epoch', 'Епоха', '—', COLORS['accent_blue']),
            ('train_acc', 'Train Acc', '—', COLORS['accent_green']),
            ('val_acc', 'Val Acc', '—', COLORS['accent_yellow']),
            ('val_loss', 'Val Loss', '—', COLORS['accent_orange']),
        ]
        
        for col, (key, label, val, color) in enumerate(badge_defs):
            badge = MetricBadge(metrics_frame, label=label, value=val,
                                 color=color, bg=COLORS['bg_light'])
            badge.grid(row=0, column=col, padx=4, pady=4, sticky='ew')
            metrics_frame.columnconfigure(col, weight=1)
            self._badges[key] = badge
        
        # Прогрес-бари
        prog_frame = tk.Frame(parent, bg=COLORS['bg_medium'])
        prog_frame.pack(fill='x', padx=16, pady=(0, 8))
        
        self._progress_load = ProgressSection(prog_frame, "Завантаження даних")
        self._progress_load.pack(fill='x', pady=(0, 4))
        
        self._progress_train = ProgressSection(prog_frame, "Навчання")
        self._progress_train.pack(fill='x', pady=(0, 4))
        
        self._progress_eval = ProgressSection(prog_frame, "Оцінка")
        self._progress_eval.pack(fill='x')
        
        # ETA
        self._eta_label = tk.Label(parent, text="",
                                    bg=COLORS['bg_medium'],
                                    fg=COLORS['text_secondary'],
                                    font=FONTS['small'])
        self._eta_label.pack(anchor='w', padx=16, pady=4)
        
        tk.Frame(parent, bg=COLORS['border'], height=1).pack(fill='x', padx=16, pady=4)
        
        # Лог-консоль
        log_header = tk.Frame(parent, bg=COLORS['bg_medium'])
        log_header.pack(fill='x', padx=16)
        tk.Label(log_header, text="📋  Лог навчання",
                  bg=COLORS['bg_medium'], fg=COLORS['text_secondary'],
                  font=FONTS['label_bold']).pack(side='left')
        
        ModernButton(log_header, text="Очистити", style='secondary',
                      command=lambda: self._log.clear(),
                      padx=8, pady=2).pack(side='right')
        
        self._log = LogConsole(parent)
        self._log.pack(fill='both', expand=True, padx=16, pady=(8, 16))
        
        # Вітальне повідомлення
        self._log.log("=" * 55, 'muted')
        self._log.log("  DermaNet — Система Діагностики Уражень Шкіри", 'bold')
        self._log.log("  HAM10000 | 7 класів | Глибока нейромережа MLP", 'muted')
        self._log.log("=" * 55, 'muted')
        self._log.log("")
        self._log.log("Класи захворювань:", 'info')
        
        from utils.data_loader import IDX_TO_LABEL, NUM_CLASSES
        from utils.theme import DISEASE_CLASSES
        for i in range(NUM_CLASSES):
            lbl = IDX_TO_LABEL[i]
            info = DISEASE_CLASSES.get(lbl, {})
            self._log.log(f"  [{i}] {lbl.upper()} — {info.get('name', lbl)}", 'muted')
        
        self._log.log("")
        self._log.log("Оберіть папку з датасетом і натисніть '🚀 Розпочати навчання'", 'success')
    
    def _make_card(self, parent, title: str, accent: str) -> tk.Frame:
        """Допоміжна функція для створення картки."""
        outer = tk.Frame(parent, bg=COLORS['bg_dark'])
        outer.pack(fill='x', padx=12, pady=6)
        
        # Ліва смуга
        tk.Frame(outer, bg=accent, width=3).pack(side='left', fill='y')
        
        inner = tk.Frame(outer, bg=COLORS['bg_card'])
        inner.pack(fill='both', expand=True)
        
        # Заголовок
        tk.Label(inner, text=title, bg=COLORS['bg_card'],
                  fg=COLORS['text_primary'],
                  font=FONTS['label_bold']).pack(anchor='w', padx=12, pady=(8, 0))
        
        tk.Frame(inner, bg=COLORS['border'], height=1).pack(fill='x', padx=12, pady=4)
        
        content = tk.Frame(inner, bg=COLORS['bg_card'])
        content.pack(fill='x', padx=12, pady=(0, 10))
        
        return content
    
    def _set_image_size(self, size: int):
        self._image_size.set(size)

    def _on_model_type_changed(self):
        from model.factory import is_transfer_model
        if is_transfer_model(self._model_type.get()):
            self._image_size.set(128)
            if self._epochs.get() > 20:
                self._epochs.set(15)
            self._lr.set("0.0003")
        else:
            if self._image_size.get() > 96:
                self._image_size.set(64)
            self._lr.set("0.001")
        self._size_label.config(text=f"Поточний: {size}px")
    
    def _browse_dataset(self):
        path = filedialog.askdirectory(title="Оберіть папку з датасетом HAM10000")
        if path:
            self._dataset_path.set(path)
    
    def _browse_external_test(self):
        path = filedialog.askdirectory(title="Оберіть папку з зовнішнім тестовим датасетом")
        if path:
            self._external_test_dir.set(path)
    
    def _browse_results(self):
        path = filedialog.askdirectory(title="Оберіть папку для збереження результатів")
        if path:
            self._results_dir.set(path)
    
    def _start_training(self):
        """Запуск навчання у фоновому потоці."""
        if self._is_training:
            return
        
        if not self._dataset_path.get():
            messagebox.showerror("Помилка",
                                  "Будь ласка, оберіть папку з датасетом HAM10000!")
            return
        
        if not os.path.isdir(self._dataset_path.get()):
            messagebox.showerror("Помилка",
                                  "Вказана папка не існує!")
            return
        
        if self._external_test_dir.get() and not os.path.isdir(self._external_test_dir.get()):
            messagebox.showerror("Помилка",
                                  "Вказана папка зовнішнього тесту не існує!")
            return
        
        # Збір параметрів
        params = {
            'data_dir':     self._dataset_path.get(),
            'max_samples':  self._max_samples.get() or None,
            'image_size':   self._image_size.get(),
            'test_size':    self._test_size.get() / 100,
            'val_size':     self._val_size.get() / 100,
            'external_test_dir': self._external_test_dir.get() or None,
            'augmentation': self._augmentation.get(),
            'model_type':   self._model_type.get(),
            'epochs':       self._epochs.get(),
            'batch_size':   self._batch_size.get(),
            'learning_rate':float(self._lr.get()),
            'results_dir':  self._results_dir.get(),
        }
        
        self.shared_state['training_params'] = params
        
        # UI
        self._is_training = True
        self._stop_event.clear()
        self._btn_train.set_state(False)
        self._btn_stop.set_state(True)
        self._log.clear()
        self._reset_progress()
        
        # Фоновий потік
        thread = threading.Thread(
            target=self._training_worker,
            args=(params,),
            daemon=True
        )
        thread.start()
    
    def _stop_training(self):
        self._stop_event.set()
        self._log.log("⏹  Зупинка навчання...", 'warning')
    
    def _training_worker(self, params: dict):
        """Навчання у фоновому потоці."""
        try:
            self._log.log(f"🚀  Запуск навчання | {params['model_type']}", 'success')
            self._log.log(f"📁  Датасет: {params['data_dir']}", 'info')
            self._log.log(f"🖼️  Розмір зображення: {params['image_size']}px", 'info')
            self._log.log(f"⚡  Епохи: {params['epochs']}", 'info')
            self._log.log("-" * 50, 'muted')
            
            start_total = time.time()
            
            # --- Завантаження даних ---
            self._log.log("📥  Завантаження датасету HAM10000...", 'info')
            
            from utils.data_loader import load_ham10000, prepare_datasets
            
            data = load_ham10000(
                params['data_dir'],
                image_size=params['image_size'],
                max_samples=params['max_samples'],
                callback=lambda msg, pct: self._update_load_progress(msg, pct)
            )
            
            if self._stop_event.is_set():
                return
            
            self._log.log(
                f"✅  Завантажено {len(data['X'])} зображень, {data['num_classes']} класи",
                'success'
            )
            if params.get('external_test_dir'):
                self._log.log(
                    f"📂  Зовнішній тестовий датасет: {params['external_test_dir']}",
                    'info'
                )
            
            # --- Підготовка вибірок ---
            self._log.log("🔀  Підготовка вибірок...", 'info')
            
            from model.factory import is_transfer_model
            use_cnn_fast = is_transfer_model(params['model_type'])

            datasets = prepare_datasets(
                data,
                image_size=params['image_size'],
                test_size=params['test_size'],
                val_size=params['val_size'],
                external_test_dir=params.get('external_test_dir'),
                augmentation=params['augmentation'],
                cnn_fast=use_cnn_fast,
                callback=lambda msg, pct: self._update_load_progress(
                    msg, min(100, 80 + int(pct * 0.2))
                )
            )
            
            self._log.log(
                f"✅  Train: {len(datasets['X_train'])}, "
                f"Val: {len(datasets['X_val'])}, "
                f"Test: {len(datasets['X_test'])}",
                'success'
            )
            
            if self._stop_event.is_set():
                return
            
            # --- Навчання ---
            from model.factory import create_skin_model

            if use_cnn_fast:
                import torch
                if torch.cuda.is_available():
                    self._log.log(
                        f"🚀  GPU: {torch.cuda.get_device_name(0)}", 'success'
                    )
                else:
                    self._log.log(
                        "⚠️  Навчання на CPU (~1–2 год). На ПК з NVIDIA: "
                        "pip install torch torchvision --index-url "
                        "https://download.pytorch.org/whl/cu124",
                        'warning',
                    )
                self._log.log(
                    "⚡  Швидкий режим CNN: ~5500 зображень train, кеш тензорів",
                    'info',
                )

            model = create_skin_model(
                image_size=params['image_size'],
                num_classes=data['num_classes'],
                model_type=params['model_type'],
            )
            
            self._log.log(f"🧠  Архітектура: {params['model_type']}", 'info')
            self._log.log("🏋️  Починаємо навчання...", 'info')
            self._log.log("-" * 50, 'muted')
            
            epoch_counter = [0]
            
            def train_callback(msg, pct):
                # Захист від None
                if msg is None:
                    return
                if pct is not None and pct >= 0:
                    self._update_train_progress(msg, max(0, min(100, int(pct))))

                # Парсинг рядка епохи
                if 'Епоха' in msg or '📊 Епоха' in msg:
                    epoch_counter[0] += 1
                    self._parse_and_update_epoch_metrics(msg, epoch_counter[0])
                    self._log.log(f"  {msg}", 'epoch')
                elif 'НОВА НАЙКРАЩА' in msg or '✨' in msg:
                    self._log.log(f"  {msg}", 'success')
                elif '🏆' in msg:
                    self._log.log(f"  {msg}", 'success')
                elif 'PCA' in msg or 'Scaler' in msg.lower() or 'калібр' in msg.lower():
                    self._log.log(f"  {msg}", 'info')
                elif 'Витягування' in msg or 'Features' in msg:
                    self._log.log(f"  {msg}", 'muted')
                elif 'завершено' in msg.lower() or 'завершена' in msg.lower() or '✅' in msg:
                    self._log.log(f"{msg}", 'success')
                elif '⚠️' in msg or 'пропущено' in msg.lower():
                    self._log.log(f"  {msg}", 'warning')
                elif msg.strip():
                    self._log.log(f"  {msg}", 'muted')
            
            train_results = model.train(
                datasets,
                epochs=params['epochs'],
                callback=train_callback,
                stop_event=self._stop_event,
                batch_size=params['batch_size'],
                learning_rate=params['learning_rate'],
            )
            
            if self._stop_event.is_set():
                self._log.log("⏹  Навчання зупинено.", 'warning')
                self._on_training_end()
                return
            
            self._log.log("-" * 50, 'muted')
            self._log.log(
                f"🏆  Найкраща Val Acc: {train_results['best_val_acc']*100:.2f}%",
                'success'
            )
            
            # --- Оцінка ---
            eval_results = None
            if datasets.get('X_test') is None or len(datasets.get('X_test')) == 0:
                self._log.log("⚠️  Тестовий набір порожній — оцінка та графіки пропускаються.", 'warning')
            else:
                self._log.log("📊  Оцінка на тестовій вибірці...", 'info')
                try:
                    eval_kw = {}
                    if hasattr(model, '_forward_proba'):
                        eval_kw['batch_size'] = params['batch_size']
                    eval_results = model.evaluate(
                        datasets['X_test'], datasets['y_test'],
                        callback=lambda msg, pct: self._update_eval_progress(msg, pct),
                        **eval_kw,
                    )
                    self._log.log(
                        f"✅  Test Accuracy: {eval_results['accuracy']*100:.2f}%  |  "
                        f"F1 (macro): {eval_results['f1_macro']*100:.2f}%",
                        'success'
                    )
                except Exception as e:
                    import traceback
                    self._log.log(f"⚠️  Оцінка не вдалася: {str(e)}", 'warning')
                    self._log.log("ℹ️  Продовжуємо збереженням моделі та побудовою графіків без оцінки.", 'muted')
                    self._log.log(traceback.format_exc(), 'muted')
                    eval_results = None
            
            # --- Збереження моделі ---
            os.makedirs(params['results_dir'], exist_ok=True)
            model_path = os.path.join(params['results_dir'], "dermanet_model.pkl")
            try:
                model.save(model_path)
                self._log.log(f"💾  Модель збережено: {model_path}", 'success')
            except Exception as e:
                self._log.log(f"⚠️  Не вдалося зберегти модель: {str(e)}", 'warning')
                self._log.log("ℹ️  Перевірте права доступу до папки результатів або вільне місце на диску.", 'muted')
            
            # --- Збереження графіків ---
            self._log.log("📈  Генерація графіків...", 'info')
            from utils.visualizer import save_all_plots
            plots_dir = os.path.join(params['results_dir'], "plots")
            try:
                saved = save_all_plots(
                    history=model.history,
                    eval_results=eval_results,
                    data_info={'y': data['y']},
                    output_dir=plots_dir,
                    callback=lambda msg, pct: self._log.log(f"  {msg}", 'muted')
                )
                self._log.log(f"✅  Збережено {len(saved)} графіків у: {plots_dir}", 'success')
            except Exception as e:
                self._log.log(f"⚠️  Не вдалося зберегти графіки: {str(e)}", 'warning')
                self._log.log("ℹ️  Папка результатів може бути недоступною або сталася помилка під час генерації графіків.", 'muted')
            
            # Оновлення спільного стану
            self.shared_state['model']       = model
            self.shared_state['datasets']    = datasets
            self.shared_state['data_info']   = {'y': data['y'], 'df_meta': data.get('df_meta')}
            self.shared_state['eval_results']= eval_results
            self.shared_state['results_dir'] = params['results_dir']
            
            elapsed = time.time() - start_total
            self._log.log("-" * 50, 'muted')
            self._log.log(f"⏱️  Загальний час: {elapsed/60:.1f} хв", 'info')
            self._log.log("🎉  Навчання успішно завершено!", 'success')
            self._log.log("    Перейдіть на вкладку 'Діагностика' або 'Результати'", 'muted')
            
            # Виклик callback головного вікна
            if self.on_complete_cb:
                self.frame.after(0, self.on_complete_cb)
        
        except Exception as e:
            import traceback
            self._log.log(f"❌  Помилка: {str(e)}", 'error')
            self._log.log(traceback.format_exc(), 'error')
        
        finally:
            self._on_training_end()
    
    def _parse_and_update_epoch_metrics(self, msg: str, epoch: int):
        """Парсинг рядка епохи та оновлення значків."""
        try:
            import re
            epoch_m = re.search(r'Епоха\s+(\d+)/(\d+)', msg)
            train_m = re.search(r'acc=([\d.]+)', msg)
            val_m   = re.search(r'Val:.*acc=([\d.]+)', msg)
            loss_m  = re.search(r'Val:.*loss=([\d.]+)', msg)
            
            if epoch_m:
                ep = epoch_m.group(1) + '/' + epoch_m.group(2)
                self._badges['epoch'].update_value(ep)
            if train_m:
                self._badges['train_acc'].update_value(
                    f"{float(train_m.group(1))*100:.1f}%"
                )
            if val_m:
                self._badges['val_acc'].update_value(
                    f"{float(val_m.group(1))*100:.1f}%",
                    COLORS['accent_green']
                )
            if loss_m:
                self._badges['val_loss'].update_value(
                    f"{float(loss_m.group(1)):.4f}"
                )
        except Exception:
            pass
    
    def _update_load_progress(self, msg: str, pct: float):
        self._progress_load.set_progress(pct, msg[:45] + "..." if len(msg) > 45 else msg)
    
    def _update_train_progress(self, msg: str, pct: float):
        self._progress_train.set_progress(pct, msg[:45] + "..." if len(msg) > 45 else msg)
    
    def _update_eval_progress(self, msg: str, pct: float):
        self._progress_eval.set_progress(pct, msg[:45] + "..." if len(msg) > 45 else msg)
    
    def _reset_progress(self):
        self._progress_load.reset()
        self._progress_train.reset()
        self._progress_eval.reset()
        for badge in self._badges.values():
            badge.update_value("—")
        self._eta_label.config(text="")
    
    def _on_training_end(self):
        self._is_training = False
        self.frame.after(0, lambda: (
            self._btn_train.set_state(True),
            self._btn_stop.set_state(False),
        ))
    
    def _forget_model(self):
        """Видаляє конфіг автозавантаження."""
        import os
        config_path = os.path.join(os.path.expanduser("~"), ".dermanet_config.json")
        if os.path.isfile(config_path):
            os.remove(config_path)
            messagebox.showinfo(
                "Готово",
                "Автозавантаження скинуто.\n"
                "При наступному запуску модель не завантажиться автоматично."
            )
        else:
            messagebox.showinfo("Інформація", "Немає збереженого автозавантаження.")

    def _load_model(self):
        """Завантаження збереженої моделі."""
        path = filedialog.askopenfilename(
            title="Оберіть файл моделі",
            filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")]
        )
        if not path:
            return
        
        try:
            from model.factory import load_skin_model
            model = load_skin_model(path)
            self.shared_state['model'] = model
            self._log.log(f"✅  Модель завантажено: {path}", 'success')
            self._log.log(f"   Тип: {model.model_type}", 'muted')
            self._log.log(f"   Найкраща Val Acc: {model.best_val_acc*100:.1f}%", 'muted')
            
            # Зберігаємо шлях для наступного автозавантаження
            import json, os
            results_dir = os.path.dirname(path)
            self.shared_state['results_dir'] = results_dir

            # Відносний шлях від кореня проекту (ui/../) — працює на будь-якому пристрої
            this_dir = os.path.abspath(os.path.dirname(__file__))
            project_root = os.path.abspath(os.path.join(this_dir, '..'))
            def _to_rel(p):
                try:
                    return os.path.relpath(p, project_root)
                except ValueError:
                    return p

            config = {
                'last_model_path':  _to_rel(path),
                'last_results_dir': _to_rel(results_dir),
                'training_params':  {},
            }
            config_path = os.path.join(os.path.expanduser("~"), ".dermanet_config.json")
            try:
                with open(config_path, 'w', encoding='utf-8') as f:
                    json.dump(config, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
            
            if self.on_complete_cb:
                self.frame.after(0, self.on_complete_cb)
        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося завантажити модель:\n{e}")
