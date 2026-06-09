# -*- coding: utf-8 -*-
"""
Вкладка 'Про систему'
"""

import tkinter as tk
from tkinter import ttk
from utils.theme import COLORS, FONTS, DISEASE_CLASSES


class AboutTab:
    """Інформаційна вкладка про систему та класи захворювань."""
    
    def __init__(self, parent):
        self.frame = tk.Frame(parent, bg=COLORS['bg_dark'])
        self._build_ui()
    
    def _build_ui(self):
        # Scrollable container
        canvas = tk.Canvas(self.frame, bg=COLORS['bg_dark'],
                            highlightthickness=0)
        sb = ttk.Scrollbar(self.frame, orient='vertical',
                            command=canvas.yview,
                            style='Vertical.TScrollbar')
        sf = tk.Frame(canvas, bg=COLORS['bg_dark'])
        
        sf.bind('<Configure>',
                lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=sf, anchor='nw')
        canvas.configure(yscrollcommand=sb.set)
        
        sb.pack(side='right', fill='y')
        canvas.pack(fill='both', expand=True)
        
        def _scroll(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind('<MouseWheel>', _scroll)
        sf.bind('<MouseWheel>', _scroll)
        
        # Контент
        self._build_hero(sf)
        self._build_classes(sf)
        self._build_architecture(sf)
        self._build_dataset_info(sf)
        self._build_references(sf)
    
    def _build_hero(self, parent):
        """Секція заголовку."""
        hero = tk.Frame(parent, bg=COLORS['bg_medium'])
        hero.pack(fill='x', padx=0, pady=(0, 16))
        
        inner = tk.Frame(hero, bg=COLORS['bg_medium'])
        inner.pack(padx=40, pady=30)
        
        tk.Label(inner, text="🔬 DermaNet",
                  bg=COLORS['bg_medium'], fg=COLORS['accent_blue'],
                  font=("Segoe UI", 32, "bold")).pack()
        
        tk.Label(inner,
                  text="Нейромережевий метод ідентифікації дерматологічних захворювань\nза фотозображеннями",
                  bg=COLORS['bg_medium'], fg=COLORS['text_primary'],
                  font=("Segoe UI", 14), justify='center').pack(pady=(4, 0))
        
        tk.Label(inner,
                  text="Дипломна робота  •  Датасет: HAM10000 (Skin Cancer MNIST)",
                  bg=COLORS['bg_medium'], fg=COLORS['text_secondary'],
                  font=FONTS['body']).pack(pady=(8, 0))
        
        # Badges
        badges = tk.Frame(inner, bg=COLORS['bg_medium'])
        badges.pack(pady=(16, 0))
        
        for text, color in [
            ("7 класів", COLORS['accent_blue']),
            ("10 015 зображень", COLORS['accent_green']),
            ("ResNet18 CNN", COLORS['accent_purple']),
            ("PyTorch + scikit-learn", COLORS['accent_yellow']),
        ]:
            tk.Label(badges, text=f"  {text}  ",
                      bg=color, fg='white',
                      font=FONTS['label_bold'],
                      padx=6, pady=4).pack(side='left', padx=4)
    
    def _build_classes(self, parent):
        """Інформація про класи захворювань."""
        section_label = tk.Label(parent, text="🩺  Класи захворювань HAM10000",
                                  bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                                  font=FONTS['heading'])
        section_label.pack(anchor='w', padx=20, pady=(0, 12))
        
        from utils.theme import RISK_COLORS
        
        for abbr, info in DISEASE_CLASSES.items():
            card = tk.Frame(parent, bg=COLORS['bg_card'])
            card.pack(fill='x', padx=20, pady=4)
            
            color = info['color']
            tk.Frame(card, bg=color, width=5).pack(side='left', fill='y')
            
            inner = tk.Frame(card, bg=COLORS['bg_card'])
            inner.pack(fill='x', padx=16, pady=12)
            
            # Заголовок
            row = tk.Frame(inner, bg=COLORS['bg_card'])
            row.pack(fill='x')
            
            tk.Label(row, text=info['abbr'],
                      bg=color, fg='white',
                      font=FONTS['label_bold'],
                      padx=8, pady=2).pack(side='left')
            
            tk.Label(row, text=info['name'],
                      bg=COLORS['bg_card'], fg=COLORS['text_primary'],
                      font=FONTS['subhead']).pack(side='left', padx=10)
            
            risk_color = RISK_COLORS.get(info['risk'], COLORS['text_secondary'])
            tk.Label(row, text=f"⚠ {info['risk']} ризик",
                      bg=COLORS['bg_card'], fg=risk_color,
                      font=FONTS['label_bold']).pack(side='right')
            
            # Англійська назва
            tk.Label(inner, text=info['name_en'],
                      bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                      font=FONTS['small']).pack(anchor='w', pady=(4, 0))
            
            # Опис
            tk.Label(inner, text=info['description'],
                      bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                      font=FONTS['label'], wraplength=700,
                      justify='left').pack(anchor='w', pady=(4, 0))
            
            # Лікування
            treat_row = tk.Frame(inner, bg=COLORS['bg_card'])
            treat_row.pack(fill='x', pady=(6, 0))
            tk.Label(treat_row, text="💊 Лікування: ",
                      bg=COLORS['bg_card'], fg=COLORS['accent_green'],
                      font=FONTS['label_bold']).pack(side='left')
            tk.Label(treat_row, text=info['treatment'],
                      bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                      font=FONTS['label'], wraplength=600,
                      justify='left').pack(side='left')
    
    def _build_architecture(self, parent):
        """Архітектура системи."""
        tk.Frame(parent, bg=COLORS['border'], height=1).pack(fill='x', padx=20, pady=16)
        
        tk.Label(parent, text="🧠  Архітектура системи",
                  bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                  font=FONTS['heading']).pack(anchor='w', padx=20, pady=(0, 12))
        
        arch_card = tk.Frame(parent, bg=COLORS['bg_card'])
        arch_card.pack(fill='x', padx=20, pady=4)
        tk.Frame(arch_card, bg=COLORS['accent_purple'], width=5).pack(side='left', fill='y')
        
        inner = tk.Frame(arch_card, bg=COLORS['bg_card'])
        inner.pack(fill='x', padx=16, pady=16)
        
        stages = [
            ("1️⃣  Завантаження", 
             "Читання зображень із датасету HAM10000. "
             "Підтримка обох частин (part 1 + part 2). "
             "Автоматичний пошук CSV метаданих."),
            
            ("2️⃣  Попередня обробка",
             "Ресайзинг зображень (32/64/96/128px). "
             "Нормалізація (per-channel mean/std). "
             "Аугментація: відзеркалення, обертання, зміна яскравості/контрасту/насиченості."),
            
            ("3️⃣  Балансування класів",
             "Клас NV (родимки) суттєво переважає (~67%). "
             "Аугментація мінорних класів до рівня мажоритарного. "
             "Стратифікований розподіл train/val/test."),
            
            ("4️⃣  Витягування ознак",
             "Багатомасштабний екстрактор (MultiScaleFeatureExtractor):\n"
             "  • Кольорові гістограми RGB + HSV (32 bins × 6 каналів)\n"
             "  • Статистичні моменти (mean, std, skewness, kurtosis)\n"
             "  • HOG-подібні градієнтні ознаки (Sobel)\n"
             "  • Local Binary Pattern (LBP) текстури\n"
             "  • Частотний спектр (FFT радіальний профіль)\n"
             "  • Просторові блокові статистики (4×4 сітка)\n"
             "  • Ознаки симетрії (діагностичний критерій меланоми)"),
            
            ("5️⃣  PCA + Класифікатор",
             "Масштабування (StandardScaler). "
             "PCA зменшення розмірності (256 компонент). "
             "Класифікатор: Глибока нейромережа (Deep MLP) / Гібридний метод (MLP + Random Forest) / Порівняльний Random Forest."),
            
            ("6️⃣  Оцінка та візуалізація",
             "Метрики: Accuracy, F1, Precision, Recall, AUC-ROC. "
             "8 типів графіків: криві навчання, матриця плутанини, "
             "ROC криві, аналіз впевненості та ін."),
        ]
        
        for title, desc in stages:
            row = tk.Frame(inner, bg=COLORS['bg_card'])
            row.pack(fill='x', pady=6)
            
            tk.Label(row, text=title,
                      bg=COLORS['bg_card'], fg=COLORS['accent_blue'],
                      font=FONTS['subhead']).pack(anchor='w')
            tk.Label(row, text=desc,
                      bg=COLORS['bg_card'], fg=COLORS['text_secondary'],
                      font=FONTS['label'], wraplength=700,
                      justify='left').pack(anchor='w', padx=20)
            
            tk.Frame(inner, bg=COLORS['border'], height=1).pack(fill='x', pady=2)
    
    def _build_dataset_info(self, parent):
        """Інформація про датасет."""
        tk.Frame(parent, bg=COLORS['border'], height=1).pack(fill='x', padx=20, pady=16)
        
        tk.Label(parent, text="📦  Датасет HAM10000",
                  bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                  font=FONTS['heading']).pack(anchor='w', padx=20, pady=(0, 12))
        
        ds_card = tk.Frame(parent, bg=COLORS['bg_card'])
        ds_card.pack(fill='x', padx=20, pady=4)
        tk.Frame(ds_card, bg=COLORS['accent_teal'], width=5).pack(side='left', fill='y')
        
        inner = tk.Frame(ds_card, bg=COLORS['bg_card'])
        inner.pack(fill='x', padx=16, pady=16)
        
        facts = [
            ("Повна назва:", "Human Against Machine with 10000 training images (HAM10000)"),
            ("Автори:", "Tschandl P., Rosendahl C., Kittler H. (2018)"),
            ("Джерело:", "Kaggle: kmader/skin-cancer-mnist-ham10000"),
            ("Розмір:", "10 015 дерматоскопічних зображень, 7 класів"),
            ("Оригінальний розмір:", "600×450 пікселів"),
            ("Формат міток:", "CSV файл з image_id та dx (діагноз)"),
            ("Ліцензія:", "CC BY-NC-SA 4.0"),
            ("Збір даних:", "Австрія та Австралія, різні демографічні групи"),
        ]
        
        for label, value in facts:
            row = tk.Frame(inner, bg=COLORS['bg_card'])
            row.pack(fill='x', pady=3)
            tk.Label(row, text=label, bg=COLORS['bg_card'],
                      fg=COLORS['text_secondary'],
                      font=FONTS['label_bold'], width=22, anchor='w').pack(side='left')
            tk.Label(row, text=value, bg=COLORS['bg_card'],
                      fg=COLORS['text_primary'],
                      font=FONTS['label']).pack(side='left')
    
    def _build_references(self, parent):
        """Посилання та авторство."""
        tk.Frame(parent, bg=COLORS['border'], height=1).pack(fill='x', padx=20, pady=16)
        
        tk.Label(parent, text="📚  Використані технології",
                  bg=COLORS['bg_dark'], fg=COLORS['text_primary'],
                  font=FONTS['heading']).pack(anchor='w', padx=20, pady=(0, 12))
        
        refs_card = tk.Frame(parent, bg=COLORS['bg_card'])
        refs_card.pack(fill='x', padx=20, pady=(4, 20))
        tk.Frame(refs_card, bg=COLORS['accent_orange'], width=5).pack(side='left', fill='y')
        
        inner = tk.Frame(refs_card, bg=COLORS['bg_card'])
        inner.pack(fill='x', padx=16, pady=16)
        
        techs = [
            ("Python 3.x",        "Мова програмування"),
            ("scikit-learn",      "MLPClassifier, RandomForest, SVM, PCA, метрики"),
            ("Pillow (PIL)",       "Завантаження та обробка зображень"),
            ("NumPy / Pandas",    "Числові обчислення та робота з даними"),
            ("Matplotlib / Seaborn", "Візуалізація графіків"),
            ("tkinter",           "Графічний інтерфейс користувача"),
            ("joblib",            "Серіалізація моделі"),
            ("HAM10000",          "Датасет Skin Cancer MNIST (Kaggle)"),
        ]
        
        for i, (tech, desc) in enumerate(techs):
            row = tk.Frame(inner, bg=COLORS['bg_card'])
            row.pack(fill='x', pady=4)
            
            tk.Label(row, text=f"  •  {tech}",
                      bg=COLORS['bg_card'], fg=COLORS['accent_blue'],
                      font=FONTS['label_bold'], width=28, anchor='w'
                      ).pack(side='left')
            tk.Label(row, text=desc, bg=COLORS['bg_card'],
                      fg=COLORS['text_secondary'],
                      font=FONTS['label']).pack(side='left')
        
        tk.Frame(inner, bg=COLORS['border'], height=1).pack(fill='x', pady=8)
        
        tk.Label(inner,
                  text="⚕️  Застереження: Система призначена для навчальних цілей.\n"
                       "   Для медичної діагностики зверніться до кваліфікованого дерматолога.",
                  bg=COLORS['bg_card'], fg=COLORS['accent_yellow'],
                  font=FONTS['label'], justify='left').pack(anchor='w')
