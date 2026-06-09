# -*- coding: utf-8 -*-
"""
Вкладка діагностики (передбачення для нових зображень)
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import numpy as np

from utils.theme import COLORS, FONTS, DISEASE_CLASSES, RISK_COLORS
from ui.widgets import CardFrame, ModernButton


class PredictTab:
    """Вкладка для завантаження та діагностики зображень."""
    
    def __init__(self, parent, shared_state: dict):
        self.shared_state = shared_state
        self._current_image_path = None
        
        self.frame = tk.Frame(parent, bg=COLORS['bg_dark'])
        self._build_ui()
    
    def _build_ui(self):
        main = tk.Frame(self.frame, bg=COLORS['bg_dark'])
        main.pack(fill='both', expand=True, padx=16, pady=16)
        
        # === ЛІВА ЧАСТИНА ===
        left = tk.Frame(main, bg=COLORS['bg_dark'])
        left.pack(side='left', fill='both', expand=True, padx=(0, 8))
        
        tk.Label(left, text="🔍  Діагностика ураження шкіри",
                  bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                  font=FONTS['heading']).pack(anchor='w', pady=(0, 12))
        
        # Рядок статусу моделі + постійна кнопка Аналізувати
        header_row = tk.Frame(left, bg=COLORS['bg_dark'])
        header_row.pack(fill='x', pady=(0, 12))

        self._model_status = tk.Label(
            header_row,
            text="⚠️  Модель не завантажена. Перейдіть до вкладки 'Навчання'.",
            bg=COLORS['bg_dark'], fg=COLORS['accent_yellow'],
            font=FONTS['label'], wraplength=600, justify='left'
        )
        self._model_status.pack(side='left', anchor='w')

        # Постійна кнопка Аналізувати (завжди видна)
        from ui.widgets import ModernButton as _MB
        self._analyze_button = _MB(header_row, text="🔬  Аналізувати",
                                   style='primary', command=self._analyze_image)
        self._analyze_button.pack(side='right')
        
        # Карта завантаження
        upload_card = tk.Frame(left, bg=COLORS['bg_card'])
        upload_card.pack(fill='x', pady=(0, 12))
        tk.Frame(upload_card, bg=COLORS['accent_blue'], width=3).pack(side='left', fill='y')
        card_inner = tk.Frame(upload_card, bg=COLORS['bg_card'])
        card_inner.pack(fill='both', expand=True, padx=12, pady=12)
        
        tk.Label(card_inner, text="📁  Завантаження зображення",
                  bg=COLORS['bg_card'], fg=COLORS['text_primary'],
                  font=FONTS['subhead']).pack(anchor='w', pady=(0, 8))
        
        self._drop_zone = tk.Frame(card_inner, bg=COLORS['bg_light'],
                                    cursor='hand2', pady=30)
        self._drop_zone.pack(fill='x', pady=(0, 8))
        
        tk.Label(self._drop_zone, text="🖼️",
                  bg=COLORS['bg_light'], font=("Segoe UI", 36)).pack()
        self._drop_label = tk.Label(
            self._drop_zone,
            text="Натисніть, щоб обрати зображення",
            bg=COLORS['bg_light'], fg=COLORS['text_secondary'],
            font=FONTS['body']
        )
        self._drop_label.pack()
        tk.Label(self._drop_zone,
                  text="Підтримувані формати: JPG, PNG, BMP",
                  bg=COLORS['bg_light'], fg=COLORS['text_muted'],
                  font=FONTS['small']).pack()
        
        for widget in [self._drop_zone] + list(self._drop_zone.winfo_children()):
            widget.bind('<Button-1>', lambda e: self._browse_image())
        
        self._drop_zone.bind('<Enter>', lambda e: self._drop_zone.config(bg=COLORS['bg_hover']))
        self._drop_zone.bind('<Leave>', lambda e: self._drop_zone.config(bg=COLORS['bg_light']))
        
        self._file_label = tk.Label(card_inner, text="",
                                     bg=COLORS['bg_card'],
                                     fg=COLORS['accent_blue'],
                                     font=FONTS['small'])
        self._file_label.pack(anchor='w')
        
        # Preview
        preview_frame = tk.Frame(left, bg=COLORS['bg_card'])
        preview_frame.pack(fill='both', expand=True)
        tk.Frame(preview_frame, bg=COLORS['accent_purple'], width=3).pack(side='left', fill='y')
        pf_inner = tk.Frame(preview_frame, bg=COLORS['bg_card'])
        pf_inner.pack(fill='both', expand=True, padx=12, pady=12)
        
        tk.Label(pf_inner, text="🖼️  Попередній перегляд",
                  bg=COLORS['bg_card'], fg=COLORS['text_primary'],
                  font=FONTS['subhead']).pack(anchor='w', pady=(0, 8))
        
        self._preview_canvas = tk.Canvas(
            pf_inner, bg=COLORS['bg_light'],
            width=300, height=300,
            highlightthickness=1,
            highlightbackground=COLORS['border']
        )
        self._preview_canvas.pack()
        self._preview_canvas.create_text(
            150, 150, text="Зображення не завантажено",
            fill=COLORS['text_muted'], font=FONTS['body']
        )
        
        ModernButton(
            left, text="🔬  Аналізувати зображення",
            style='primary',
            command=self._analyze_image
        ).pack(fill='x', pady=12)

        # Дубль-кнопка під прев'ю (щоб була помітна навіть при зміненому layout)
        ModernButton(
            pf_inner, text="🔬  Аналізувати",
            style='primary',
            command=self._analyze_image
        ).pack(fill='x', pady=(10, 0))
        
        # === ПРАВА ЧАСТИНА ===
        right = tk.Frame(main, bg=COLORS['bg_dark'])
        right.pack(side='right', fill='both', expand=True, padx=(8, 0))
        
        tk.Label(right, text="📋  Результати діагностики",
                  bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                  font=FONTS['heading']).pack(anchor='w', pady=(0, 12))
        
        self._result_frame = tk.Frame(right, bg=COLORS['bg_dark'])
        self._result_frame.pack(fill='both', expand=True)
        
        self._show_empty_result()
    
    def _browse_image(self):
        path = filedialog.askopenfilename(
            title="Оберіть зображення ураження шкіри",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )
        if path:
            self._current_image_path = path
            self._file_label.config(text=f"📄 {os.path.basename(path)}")
            self._load_preview(path)
    
    def _load_preview(self, path: str):
        try:
            from PIL import Image, ImageTk
            img = Image.open(path).convert('RGB')
            img.thumbnail((300, 300), Image.LANCZOS)
            canvas_img = Image.new('RGB', (300, 300), (28, 33, 40))
            x = (300 - img.width) // 2
            y = (300 - img.height) // 2
            canvas_img.paste(img, (x, y))
            self._preview_tk = ImageTk.PhotoImage(canvas_img)
            self._preview_canvas.delete('all')
            self._preview_canvas.create_image(0, 0, anchor='nw',
                                               image=self._preview_tk)
        except Exception as e:
            self._preview_canvas.delete('all')
            self._preview_canvas.create_text(
                150, 150, text=f"Помилка: {e}",
                fill=COLORS['accent_orange'], font=FONTS['small'], width=280
            )
    
    def _analyze_image(self):
        """Аналіз зображення — повністю через PIL без preprocess_single_image."""
        model = self.shared_state.get('model')
        
        if model is None:
            messagebox.showwarning("Увага",
                                    "Модель не навчена!\n\n"
                                    "Перейдіть до вкладки 'Навчання' та навчіть модель.")
            return
        
        if not self._current_image_path:
            messagebox.showwarning("Увага", "Оберіть зображення для аналізу!")
            return
        
        try:
            from PIL import Image as PILImage
            
            # --- Отримати img_size з моделі (надійно) ---
            img_size = int(getattr(model, 'image_size', 64))
            img_size = max(img_size, 32)   # мінімум 32px
            
            # --- Завантажити та перевірити зображення ---
            pil_img = PILImage.open(self._current_image_path).convert('RGB')
            if pil_img.width < 4 or pil_img.height < 4:
                raise ValueError(
                    f"Зображення занадто маленьке: {pil_img.size}. "
                    f"Мінімум 4×4 пікселі."
                )
            
            # --- Resize до потрібного розміру ---
            pil_img = pil_img.resize((img_size, img_size), PILImage.LANCZOS)
            img_arr = np.array(pil_img, dtype=np.float32) / 255.0
            
            # --- Нормалізація ---
            datasets = self.shared_state.get('datasets')
            if datasets and datasets.get('mean') is not None:
                mean = np.array(datasets['mean'], dtype=np.float32)
                std  = np.array(datasets['std'],  dtype=np.float32)
            elif getattr(model, 'norm_mean', None) is not None:
                mean = np.array(model.norm_mean, dtype=np.float32)
                std  = np.array(model.norm_std,  dtype=np.float32)
            else:
                # Стандартна ImageNet нормалізація
                mean = np.array([[[0.485, 0.456, 0.406]]], dtype=np.float32)
                std  = np.array([[[0.229, 0.224, 0.225]]], dtype=np.float32)
            
            std = np.where(std < 1e-7, 1.0, std)   # захист від ділення на 0
            img_arr = (img_arr - mean) / std
            
            # --- Передбачення ---
            result = model.predict_image(img_arr)
            self._show_result(result)
        
        except Exception as e:
            import traceback
            messagebox.showerror("Помилка аналізу",
                                  f"{e}\n\n{traceback.format_exc()}")
    
    def _show_empty_result(self):
        for w in self._result_frame.winfo_children():
            w.destroy()
        empty = tk.Frame(self._result_frame, bg=COLORS['bg_medium'])
        empty.pack(fill='both', expand=True)
        tk.Label(empty, text="🔬",
                  bg=COLORS['bg_medium'], font=("Segoe UI", 48)
                  ).pack(expand=True, pady=(60, 8))
        tk.Label(empty,
                  text="Завантажте зображення та\nнатисніть 'Аналізувати'",
                  bg=COLORS['bg_medium'], fg=COLORS['text_muted'],
                  font=FONTS['body'], justify='center').pack()
    
    def _show_result(self, result: dict):
        from utils.data_loader import IDX_TO_LABEL
        
        for w in self._result_frame.winfo_children():
            w.destroy()
        
        label  = result['predicted_label']
        conf   = result['confidence']
        probs  = result['probabilities']
        info   = DISEASE_CLASSES.get(label, {})
        
        # Scrollable
        canvas = tk.Canvas(self._result_frame, bg=COLORS['bg_dark'],
                            highlightthickness=0)
        sb = ttk.Scrollbar(self._result_frame, orient='vertical',
                            command=canvas.yview)
        sf = tk.Frame(canvas, bg=COLORS['bg_dark'])
        sf.bind('<Configure>',
                lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=sf, anchor='nw')
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        canvas.pack(fill='both', expand=True)
        
        risk   = info.get('risk', 'Невідомо')
        rcolor = RISK_COLORS.get(risk, COLORS['text_primary'])
        dcolor = info.get('color', COLORS['accent_blue'])
        
        # --- Головний результат ---
        result_card = tk.Frame(sf, bg=dcolor)
        result_card.pack(fill='x', pady=(0, 12))
        inner = tk.Frame(result_card, bg=COLORS['bg_card'])
        inner.pack(fill='x', padx=3)
        tk.Frame(inner, bg=dcolor, height=4).pack(fill='x')
        content = tk.Frame(inner, bg=COLORS['bg_card'])
        content.pack(fill='x', padx=16, pady=16)
        
        diag_row = tk.Frame(content, bg=COLORS['bg_card'])
        diag_row.pack(fill='x')
        tk.Label(diag_row, text=label.upper(),
                  bg=COLORS['bg_card'], fg=dcolor,
                  font=("Segoe UI", 22, "bold")).pack(side='left')
        tk.Label(diag_row, text=f"  {risk}  ",
                  bg=rcolor, fg='white',
                  font=FONTS['label_bold'],
                  padx=8, pady=4).pack(side='right')
        
        tk.Label(content, text=info.get('name', label),
                  bg=COLORS['bg_card'], fg=COLORS['text_primary'],
                  font=FONTS['heading']).pack(anchor='w', pady=(4, 0))
        tk.Label(content, text=info.get('name_en', ''),
                  bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                  font=FONTS['body']).pack(anchor='w')
        
        conf_pct = conf * 100
        tk.Label(content, text=f"Впевненість: {conf_pct:.1f}%",
                  bg=COLORS['bg_card'], fg=dcolor,
                  font=("Segoe UI", 16, "bold")).pack(anchor='w', pady=(12, 4))
        
        bar_bg = tk.Frame(content, bg=COLORS['bg_light'], height=12)
        bar_bg.pack(fill='x')
        bar_bg.pack_propagate(False)
        tk.Frame(bar_bg, bg=dcolor, height=12).place(relwidth=conf, relheight=1)
        
        # --- Опис ---
        for title, text, accent in [
            ("📖  Опис", info.get('description', '—'), COLORS['accent_blue']),
            ("💊  Рекомендоване лікування", info.get('treatment', '—'), COLORS['accent_green']),
        ]:
            card = tk.Frame(sf, bg=COLORS['bg_card'])
            card.pack(fill='x', pady=(0, 8))
            tk.Frame(card, bg=accent, width=3).pack(side='left', fill='y')
            ci = tk.Frame(card, bg=COLORS['bg_card'])
            ci.pack(fill='x', padx=12, pady=12)
            tk.Label(ci, text=title, bg=COLORS['bg_card'],
                      fg=COLORS['text_primary'],
                      font=FONTS['subhead']).pack(anchor='w', pady=(0, 6))
            tk.Label(ci, text=text, bg=COLORS['bg_card'],
                      fg=COLORS['text_secondary'],
                      font=FONTS['body'], wraplength=380, justify='left').pack(anchor='w')
        
        # --- Розподіл ймовірностей ---
        prob_card = tk.Frame(sf, bg=COLORS['bg_card'])
        prob_card.pack(fill='x', pady=(0, 8))
        tk.Frame(prob_card, bg=COLORS['accent_purple'], width=3).pack(side='left', fill='y')
        pb_inner = tk.Frame(prob_card, bg=COLORS['bg_card'])
        pb_inner.pack(fill='x', padx=12, pady=12)
        tk.Label(pb_inner, text="📊  Розподіл ймовірностей",
                  bg=COLORS['bg_card'], fg=COLORS['text_primary'],
                  font=FONTS['subhead']).pack(anchor='w', pady=(0, 8))
        
        sorted_idx = np.argsort(probs)[::-1]
        for cls_idx in sorted_idx:
            cls_label = IDX_TO_LABEL[cls_idx]
            cls_prob  = probs[cls_idx]
            cls_color = DISEASE_CLASSES.get(cls_label, {}).get('color', COLORS['accent_blue'])
            is_top    = cls_idx == result['predicted_class']
            
            row = tk.Frame(pb_inner, bg=COLORS['bg_card'])
            row.pack(fill='x', pady=3)
            
            tk.Label(row, text=cls_label.upper(),
                      bg=COLORS['bg_card'],
                      fg=cls_color if is_top else COLORS['text_secondary'],
                      font=FONTS['label_bold'] if is_top else FONTS['label'],
                      width=8, anchor='w').pack(side='left')
            
            bar_cont = tk.Frame(row, bg=COLORS['bg_light'], height=8)
            bar_cont.pack(side='left', fill='x', expand=True, padx=(4, 8))
            bar_cont.pack_propagate(False)
            tk.Frame(bar_cont,
                      bg=cls_color if is_top else COLORS['bg_hover'],
                      height=8).place(relwidth=min(cls_prob, 1.0), relheight=1)
            
            tk.Label(row, text=f"{cls_prob*100:.1f}%",
                      bg=COLORS['bg_card'],
                      fg=cls_color if is_top else COLORS['text_muted'],
                      font=FONTS['label_bold'] if is_top else FONTS['label'],
                      width=7).pack(side='right')
        
        # --- Застереження ---
        warn_frame = tk.Frame(sf, bg=COLORS['warning'], pady=1)
        warn_frame.pack(fill='x')
        warn_inner = tk.Frame(warn_frame, bg='#2D2200')
        warn_inner.pack(fill='x', pady=1, padx=1)
        tk.Label(warn_inner,
                  text="⚠️  УВАГА: Результат є лише попереднім аналізом на основі ШІ.\n"
                       "    Для точного діагнозу зверніться до лікаря-дерматолога!",
                  bg='#2D2200', fg=COLORS['accent_yellow'],
                  font=FONTS['label'], justify='left', padx=12, pady=8
                  ).pack(anchor='w')
    
    def on_model_loaded(self):
        model = self.shared_state.get('model')
        if model:
            self._model_status.config(
                text=f"✅  Модель завантажена: {model.model_type}  |  "
                     f"Val Acc: {model.best_val_acc*100:.1f}%",
                fg=COLORS['accent_green']
            )
