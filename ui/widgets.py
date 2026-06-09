# -*- coding: utf-8 -*-
"""
Кастомні UI-компоненти для DermaNet
"""

import tkinter as tk
from tkinter import ttk
from utils.theme import COLORS, FONTS


class StatusBar(tk.Frame):
    """Статус-бар внизу вікна."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=COLORS['bg_medium'],
                          height=28, **kwargs)
        self.pack_propagate(False)
        
        self._label = tk.Label(self, text="", bg=COLORS['bg_medium'],
                                fg=COLORS['text_secondary'],
                                font=FONTS['small'], anchor='w', padx=12)
        self._label.pack(side='left', fill='x', expand=True)
        
        # Версія
        tk.Label(self, text="DermaNet v1.0  |  HAM10000",
                  bg=COLORS['bg_medium'], fg=COLORS['text_muted'],
                  font=FONTS['small'], padx=12).pack(side='right')
    
    def set(self, text: str, color: str = None):
        self._label.config(text=f"  {text}",
                            fg=color or COLORS['text_secondary'])


class CardFrame(tk.Frame):
    """Картка з рамкою та заголовком."""
    
    def __init__(self, parent, title: str = "", icon: str = "",
                  accent: str = None, **kwargs):
        bg = kwargs.pop('bg', COLORS['bg_card'])
        super().__init__(parent, bg=bg,
                          relief='flat', bd=0, **kwargs)
        
        # Ліва кольорова смуга
        if accent:
            tk.Frame(self, bg=accent, width=3).pack(side='left', fill='y')
        
        # Контент
        self._content = tk.Frame(self, bg=bg)
        self._content.pack(fill='both', expand=True, padx=12, pady=10)
        
        # Заголовок
        if title:
            header = tk.Frame(self._content, bg=bg)
            header.pack(fill='x', pady=(0, 8))
            
            if icon:
                tk.Label(header, text=icon, bg=bg,
                          font=("Segoe UI", 13),
                          fg=accent or COLORS['accent_blue']).pack(side='left', padx=(0, 6))
            
            tk.Label(header, text=title, bg=bg,
                      font=FONTS['subhead'],
                      fg=COLORS['text_primary']).pack(side='left')
            
            tk.Frame(self._content, bg=COLORS['border'],
                      height=1).pack(fill='x', pady=(0, 8))
    
    @property
    def content(self):
        return self._content


class ModernButton(tk.Button):
    """Сучасна кнопка з hover-ефектом."""
    
    def __init__(self, parent, text: str = "",
                  style: str = "primary",
                  icon: str = "",
                  command=None, **kwargs):
        
        styles = {
            'primary': {
                'bg': COLORS['info'],
                'fg': COLORS['text_white'],
                'active_bg': '#2979FF',
            },
            'success': {
                'bg': COLORS['success'],
                'fg': COLORS['text_white'],
                'active_bg': '#2EA043',
            },
            'danger': {
                'bg': COLORS['error'],
                'fg': COLORS['text_white'],
                'active_bg': '#B91C1C',
            },
            'secondary': {
                'bg': COLORS['bg_hover'],
                'fg': COLORS['text_primary'],
                'active_bg': COLORS['bg_light'],
            },
            'warning': {
                'bg': COLORS['warning'],
                'fg': COLORS['text_white'],
                'active_bg': '#B45309',
            },
        }
        
        s = styles.get(style, styles['primary'])
        label = f"{icon}  {text}" if icon else text
        
        # Не передаємо padx/pady якщо вони вже є у kwargs
        kwargs.setdefault('padx', 16)
        kwargs.setdefault('pady', 8)

        super().__init__(
            parent, text=label,
            bg=s['bg'], fg=s['fg'],
            activebackground=s['active_bg'],
            activeforeground=s['fg'],
            font=FONTS['button'],
            relief='flat', bd=0,
            cursor='hand2',
            command=command,
            **kwargs
        )
        
        self._bg = s['bg']
        self._active_bg = s['active_bg']
        self.bind('<Enter>', lambda e: self.config(bg=self._active_bg))
        self.bind('<Leave>', lambda e: self.config(bg=self._bg))
    
    def set_state(self, enabled: bool):
        self.config(state='normal' if enabled else 'disabled')
        if not enabled:
            self.config(bg=COLORS['text_muted'])
        else:
            self.config(bg=self._bg)


class LogConsole(tk.Frame):
    """Консоль для виводу логів."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=COLORS['bg_dark'], **kwargs)
        
        # Scrollbar
        sb = ttk.Scrollbar(self, style='Vertical.TScrollbar')
        sb.pack(side='right', fill='y')
        
        self._text = tk.Text(
            self,
            bg=COLORS['bg_dark'],
            fg=COLORS['text_primary'],
            font=FONTS['mono'],
            relief='flat',
            bd=0,
            wrap='word',
            state='disabled',
            yscrollcommand=sb.set,
            padx=10, pady=8,
            cursor='arrow',
            selectbackground=COLORS['bg_hover'],
        )
        self._text.pack(fill='both', expand=True)
        sb.config(command=self._text.yview)
        
        # Теги для кольорів
        self._text.tag_config('info',    foreground=COLORS['accent_blue'])
        self._text.tag_config('success', foreground=COLORS['accent_green'])
        self._text.tag_config('warning', foreground=COLORS['accent_yellow'])
        self._text.tag_config('error',   foreground=COLORS['accent_orange'])
        self._text.tag_config('epoch',   foreground=COLORS['accent_purple'])
        self._text.tag_config('muted',   foreground=COLORS['text_secondary'])
        self._text.tag_config('bold',    font=FONTS['mono_big'])
    
    def log(self, message: str, level: str = 'info'):
        self._text.config(state='normal')
        self._text.insert('end', message + '\n', level)
        self._text.config(state='disabled')
        self._text.see('end')
    
    def clear(self):
        self._text.config(state='normal')
        self._text.delete('1.0', 'end')
        self._text.config(state='disabled')


class MetricBadge(tk.Frame):
    """Значок з числовою метрикою."""
    
    def __init__(self, parent, label: str, value: str = "—",
                  color: str = None, bg: str = None, **kwargs):
        _bg = bg or COLORS['bg_light']
        super().__init__(parent, bg=_bg, **kwargs)
        
        _color = color or COLORS['accent_blue']
        
        tk.Label(self, text=value, bg=_bg, fg=_color,
                  font=("Segoe UI", 18, "bold")).pack(pady=(10, 0))
        tk.Label(self, text=label, bg=_bg,
                  fg=COLORS['text_secondary'],
                  font=FONTS['small']).pack(pady=(0, 10))
        
        self._value_label = self.winfo_children()[0]
        self._color = _color
    
    def update_value(self, value: str, color: str = None):
        self._value_label.config(
            text=value,
            fg=color or self._color
        )


class ProgressSection(tk.Frame):
    """Секція з прогрес-баром та мітками."""
    
    def __init__(self, parent, label: str = "", **kwargs):
        super().__init__(parent, bg=COLORS['bg_card'], **kwargs)
        
        # Верхня рядок
        row = tk.Frame(self, bg=COLORS['bg_card'])
        row.pack(fill='x')
        
        self._label = tk.Label(row, text=label, bg=COLORS['bg_card'],
                                fg=COLORS['text_secondary'],
                                font=FONTS['small'])
        self._label.pack(side='left')
        
        self._pct = tk.Label(row, text="0%", bg=COLORS['bg_card'],
                              fg=COLORS['accent_blue'],
                              font=FONTS['small_bold'])
        self._pct.pack(side='right')
        
        # Прогрес-бар
        self._var = tk.DoubleVar(value=0)
        self._bar = ttk.Progressbar(
            self, variable=self._var,
            style='Blue.Horizontal.TProgressbar',
            maximum=100, mode='determinate'
        )
        self._bar.pack(fill='x', pady=(4, 0))
    
    def set_progress(self, pct: float, label: str = None):
        pct = max(0, min(100, pct))
        self._var.set(pct)
        self._pct.config(text=f"{pct:.0f}%")
        if label:
            self._label.config(text=label)
    
    def reset(self):
        self._var.set(0)
        self._pct.config(text="0%")
