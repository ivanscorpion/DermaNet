#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
  НЕЙРОМЕРЕЖЕВИЙ МЕТОД ІДЕНТИФІКАЦІЇ ДЕРМАТОЛОГІЧНИХ
  ЗАХВОРЮВАНЬ ЗА ФОТОЗОБРАЖЕННЯМИ
  
  Дипломна робота
  Набір даних: HAM10000 (Skin Cancer MNIST)
  Kaggle: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
============================================================
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, font
import threading
import os
import sys
import json

# Підключення модулів застосунку
from ui.main_window import MainWindow


def main():
    """Головна точка входу застосунку."""
    root = tk.Tk()
    root.title("DermaNet — Нейромережева Ідентифікація Дерматологічних Захворювань")
    root.geometry("1400x900")
    root.minsize(1200, 800)
    
    # Іконка (якщо є)
    try:
        root.iconbitmap("assets/icon.ico")
    except:
        pass
    
    # Запуск головного вікна
    app = MainWindow(root)
    
    # Центрування на екрані
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f"+{x}+{y}")
    
    root.mainloop()


if __name__ == "__main__":
    main()
