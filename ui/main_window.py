# -*- coding: utf-8 -*-
"""
Головне вікно застосунку DermaNet
"""

import tkinter as tk
from tkinter import ttk, messagebox
import os

from utils.theme import COLORS, FONTS
from ui.tab_train import TrainingTab
from ui.tab_predict import PredictTab
from ui.tab_results import ResultsTab
from ui.tab_about import AboutTab
from ui.widgets import StatusBar


class MainWindow:
    """Головне вікно з вкладками."""
    
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.configure(bg=COLORS['bg_dark'])
        
        # Спільний стан між вкладками
        self.shared_state = {
            'model': None,
            'datasets': None,
            'data_info': None,
            'results_dir': None,
            'eval_results': None,
            'training_params': None,
        }
        
        self._setup_styles()
        self._build_ui()
    
    def _setup_styles(self):
        """Налаштування ttk стилів."""
        style = ttk.Style()
        style.theme_use('clam')
        
        C = COLORS
        
        # Notebook (вкладки)
        style.configure('DermaNet.TNotebook',
                         background=C['bg_dark'],
                         borderwidth=0,
                         tabmargins=[0, 0, 0, 0])
        style.configure('DermaNet.TNotebook.Tab',
                         background=C['bg_medium'],
                         foreground=C['text_secondary'],
                         padding=[20, 10],
                         font=FONTS['body_bold'],
                         borderwidth=0,
                         focuscolor=C['bg_medium'])
        style.map('DermaNet.TNotebook.Tab',
                  background=[('selected', C['bg_light']),
                               ('active', C['bg_hover'])],
                  foreground=[('selected', C['accent_blue']),
                               ('active', C['text_primary'])])
        
        # Frame
        style.configure('Card.TFrame',
                         background=C['bg_card'],
                         relief='flat')
        style.configure('Main.TFrame',
                         background=C['bg_dark'])
        style.configure('Dark.TFrame',
                         background=C['bg_medium'])
        
        # Label
        style.configure('Title.TLabel',
                         background=C['bg_dark'],
                         foreground=C['text_primary'],
                         font=FONTS['title'])
        style.configure('Heading.TLabel',
                         background=C['bg_card'],
                         foreground=C['text_primary'],
                         font=FONTS['heading'])
        style.configure('Body.TLabel',
                         background=C['bg_card'],
                         foreground=C['text_primary'],
                         font=FONTS['body'])
        style.configure('Muted.TLabel',
                         background=C['bg_card'],
                         foreground=C['text_secondary'],
                         font=FONTS['small'])
        style.configure('Dark.TLabel',
                         background=C['bg_dark'],
                         foreground=C['text_primary'],
                         font=FONTS['body'])
        style.configure('DarkMuted.TLabel',
                         background=C['bg_dark'],
                         foreground=C['text_secondary'],
                         font=FONTS['small'])
        style.configure('Medium.TLabel',
                         background=C['bg_medium'],
                         foreground=C['text_primary'],
                         font=FONTS['body'])
        style.configure('MediumMuted.TLabel',
                         background=C['bg_medium'],
                         foreground=C['text_secondary'],
                         font=FONTS['small'])
        
        # Entry
        style.configure('TEntry',
                         fieldbackground=C['bg_light'],
                         foreground=C['text_primary'],
                         insertcolor=C['text_primary'],
                         borderwidth=1,
                         relief='solid')
        
        # Progressbar
        style.configure('Blue.Horizontal.TProgressbar',
                         troughcolor=C['progress_bg'],
                         background=C['accent_blue'],
                         borderwidth=0,
                         thickness=12)
        style.configure('Green.Horizontal.TProgressbar',
                         troughcolor=C['progress_bg'],
                         background=C['accent_green'],
                         borderwidth=0,
                         thickness=12)
        
        # Scale (slider)
        style.configure('TScale',
                         background=C['bg_card'],
                         troughcolor=C['bg_light'],
                         sliderrelief='flat')
        
        # Scrollbar
        style.configure('Vertical.TScrollbar',
                         background=C['bg_light'],
                         troughcolor=C['bg_medium'],
                         borderwidth=0,
                         arrowcolor=C['text_secondary'])
        
        # Combobox
        style.configure('TCombobox',
                         fieldbackground=C['bg_light'],
                         background=C['bg_light'],
                         foreground=C['text_primary'],
                         selectbackground=C['accent_blue'],
                         selectforeground=C['text_white'],
                         borderwidth=1,
                         arrowcolor=C['text_secondary'])
        style.map('TCombobox',
                  fieldbackground=[('readonly', C['bg_light'])],
                  selectbackground=[('readonly', C['bg_light'])],
                  foreground=[('readonly', C['text_primary'])])
        
        # Checkbutton
        style.configure('TCheckbutton',
                         background=C['bg_card'],
                         foreground=C['text_primary'],
                         font=FONTS['body'])
        style.map('TCheckbutton',
                  background=[('active', C['bg_card'])],
                  indicatorcolor=[('selected', C['accent_blue'])])
        
        # Separator
        style.configure('TSeparator', background=C['border'])
    
    def _build_ui(self):
        """Побудова UI."""
        # Заголовок
        header = tk.Frame(self.root, bg=COLORS['bg_dark'], height=60)
        header.pack(fill='x', side='top')
        header.pack_propagate(False)
        
        # Логотип + назва
        logo_frame = tk.Frame(header, bg=COLORS['bg_dark'])
        logo_frame.pack(side='left', padx=20, pady=10)
        
        tk.Label(logo_frame, text="🔬", font=("Segoe UI", 24),
                  bg=COLORS['bg_dark'], fg=COLORS['accent_blue']).pack(side='left')
        
        title_frame = tk.Frame(logo_frame, bg=COLORS['bg_dark'])
        title_frame.pack(side='left', padx=10)
        
        tk.Label(title_frame, text="DermaNet",
                  font=("Segoe UI", 18, "bold"),
                  bg=COLORS['bg_dark'], fg=COLORS['accent_blue']).pack(anchor='w')
        tk.Label(title_frame,
                  text="Нейромережева Ідентифікація Дерматологічних Захворювань",
                  font=FONTS['small'],
                  bg=COLORS['bg_dark'], fg=COLORS['text_secondary']).pack(anchor='w')
        
        # Роздільник
        tk.Frame(self.root, bg=COLORS['border'], height=1).pack(fill='x')
        
        # Notebook з вкладками
        self.notebook = ttk.Notebook(self.root, style='DermaNet.TNotebook')
        self.notebook.pack(fill='both', expand=True, padx=0, pady=0)
        
        # Створення вкладок
        self.train_tab   = TrainingTab(self.notebook, self.shared_state, self._on_model_trained)
        self.predict_tab = PredictTab(self.notebook, self.shared_state)
        self.results_tab = ResultsTab(self.notebook, self.shared_state)
        self.about_tab   = AboutTab(self.notebook)
        
        self.notebook.add(self.train_tab.frame,   text="  🧠  Навчання  ")
        self.notebook.add(self.predict_tab.frame,  text="  🔍  Діагностика  ")
        self.notebook.add(self.results_tab.frame,  text="  📊  Результати  ")
        self.notebook.add(self.about_tab.frame,    text="  ℹ️  Про систему  ")
        
        # Статус-бар
        tk.Frame(self.root, bg=COLORS['border'], height=1).pack(fill='x')
        self.status_bar = StatusBar(self.root)
        self.status_bar.pack(fill='x', side='bottom')
        
        # Початкове повідомлення
        self.status_bar.set("Готово. Оберіть папку з датасетом HAM10000 та розпочніть навчання.")
        
        # Автозавантаження останньої моделі
        self.root.after(500, self._try_autoload_model)
    
    def _try_autoload_model(self):
        """Автозавантаження моделі при старті якщо є збережена."""
        import json, os
        config_path = os.path.join(os.path.expanduser("~"), ".dermanet_config.json")

        # Корінь проекту — папка вище від ui/
        this_dir = os.path.abspath(os.path.dirname(__file__))
        project_root = os.path.abspath(os.path.join(this_dir, '..'))

        def _resolve(p):
            """Відносний шлях (від project_root) → абсолютний. Абсолютний — без змін."""
            if not p:
                return p
            if os.path.isabs(p):
                return p
            return os.path.normpath(os.path.join(project_root, p))

        model_path = None
        results_dir = ''
        train_params = {}

        # 1) Try config in user home
        if os.path.isfile(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                cfg_model   = _resolve(config.get('last_model_path', ''))
                cfg_results = _resolve(config.get('last_results_dir', ''))
                cfg_train   = config.get('training_params', {})
                if cfg_model and os.path.isfile(cfg_model):
                    model_path = cfg_model
                    results_dir = cfg_results
                    train_params = cfg_train
            except Exception:
                pass

        # 2) If not found, search common locations (project root, cwd, model/)
        if not model_path:
            candidates = [
                os.path.join(project_root, 'dermanet_model.pkl'),
                os.path.join(project_root, 'model', 'dermanet_model.pkl'),
                os.path.join(os.getcwd(), 'dermanet_model.pkl'),
                os.path.join(os.getcwd(), 'model', 'dermanet_model.pkl'),
                os.path.join(project_root, 'dermanet_model.joblib'),
                os.path.join(project_root, 'model', 'dermanet_model.joblib'),
            ]

            # Allow override via environment variable
            env_path = os.environ.get('DERMANET_MODEL_PATH')
            if env_path:
                candidates.insert(0, env_path)

            for p in candidates:
                try:
                    if p and os.path.isfile(p):
                        model_path = p
                        results_dir = os.path.dirname(p)
                        break
                except Exception:
                    continue

        if not model_path:
            return

        try:
            self.status_bar.set(f"⏳ Завантаження моделі: {model_path} ...")
            from model.factory import load_skin_model
            model = load_skin_model(model_path)

            self.shared_state['model'] = model
            self.shared_state['results_dir'] = results_dir
            self.shared_state['training_params'] = train_params

            # Відновлення eval_results якщо є
            eval_path = os.path.join(results_dir, 'eval_results.pkl') if results_dir else ''
            if eval_path and os.path.isfile(eval_path):
                try:
                    import joblib
                    self.shared_state['eval_results'] = joblib.load(eval_path)
                except Exception:
                    pass

            self._on_model_trained()
            self.status_bar.set(
                f"✅ Модель завантажено автоматично: {os.path.basename(model_path)}  |  "
                f"Val Acc: {model.best_val_acc*100:.1f}%"
            )
        except Exception as e:
            self.status_bar.set(f"⚠️ Не вдалося завантажити останню модель: {e}")
    
    def _on_model_trained(self):
        """Callback після успішного навчання."""
        self.status_bar.set("✅ Модель навчена! Перейдіть на вкладку 'Діагностика' або 'Результати'.")
        # Оновлення вкладки результатів
        self.results_tab.refresh()
        # Оновлення вкладки діагностики
        self.predict_tab.on_model_loaded()
        # Збереження конфігу для автозавантаження
        self._save_config()
    
    def _save_config(self):
        """Зберігає шлях до моделі у конфіг для автозавантаження."""
        import json, os, joblib

        results_dir  = self.shared_state.get('results_dir', '')
        model        = self.shared_state.get('model')
        train_params = self.shared_state.get('training_params', {})
        eval_results = self.shared_state.get('eval_results')

        if not results_dir or not model:
            return

        # Зберігаємо відносний шлях від кореня проекту,
        # щоб конфіг працював на будь-якому пристрої
        this_dir = os.path.abspath(os.path.dirname(__file__))
        project_root = os.path.abspath(os.path.join(this_dir, '..'))

        def _to_rel(p):
            try:
                return os.path.relpath(p, project_root)
            except ValueError:
                return p  # різні диски на Windows — залишаємо абсолютний

        model_path = os.path.join(results_dir, 'dermanet_model.pkl')

        config = {
            'last_model_path':  _to_rel(model_path),
            'last_results_dir': _to_rel(results_dir),
            'training_params':  {k: v for k, v in train_params.items()
                                  if isinstance(v, (str, int, float, bool))},
        }
        
        config_path = os.path.join(os.path.expanduser("~"), ".dermanet_config.json")
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        
        # Збереження eval_results окремо
        if eval_results and results_dir:
            try:
                eval_path = os.path.join(results_dir, 'eval_results.pkl')
                joblib.dump(eval_results, eval_path)
            except Exception:
                pass
