# -*- coding: utf-8 -*-
"""
Тема та стилі застосунку DermaNet
"""

# Кольорова палітра
COLORS = {
    # Основні кольори
    "bg_dark":       "#0D1117",
    "bg_medium":     "#161B22",
    "bg_light":      "#21262D",
    "bg_card":       "#1C2128",
    "bg_hover":      "#2D333B",
    
    # Акцентні кольори
    "accent_blue":   "#58A6FF",
    "accent_green":  "#3FB950",
    "accent_orange": "#F78166",
    "accent_purple": "#BC8CFF",
    "accent_teal":   "#39D353",
    "accent_yellow": "#E3B341",
    
    # Текст
    "text_primary":  "#E6EDF3",
    "text_secondary":"#8B949E",
    "text_muted":    "#484F58",
    "text_white":    "#FFFFFF",
    
    # Межі
    "border":        "#30363D",
    "border_active": "#58A6FF",
    
    # Статуси
    "success":       "#238636",
    "success_text":  "#3FB950",
    "warning":       "#9E6A03",
    "warning_text":  "#E3B341",
    "error":         "#DA3633",
    "error_text":    "#F85149",
    "info":          "#1F6FEB",
    "info_text":     "#58A6FF",
    
    # Прогрес-бар
    "progress_bg":   "#21262D",
    "progress_fill": "#1F6FEB",
}

# Шрифти
FONTS = {
    "title":    ("Segoe UI", 20, "bold"),
    "heading":  ("Segoe UI", 14, "bold"),
    "subhead":  ("Segoe UI", 12, "bold"),
    "body":     ("Segoe UI", 11),
    "body_bold":("Segoe UI", 11, "bold"),
    "small":    ("Segoe UI", 9),
    "small_bold":("Segoe UI", 9, "bold"),
    "mono":     ("Consolas", 10),
    "mono_big": ("Consolas", 11),
    "label":    ("Segoe UI", 10),
    "label_bold":("Segoe UI", 10, "bold"),
    "button":   ("Segoe UI", 11, "bold"),
}

# Класи захворювань HAM10000
DISEASE_CLASSES = {
    "akiec": {
        "name": "Актинічний кератоз / Карцинома in situ",
        "name_en": "Actinic Keratoses / Intraepithelial Carcinoma",
        "abbr": "AKIEC",
        "color": "#F78166",
        "risk": "Високий",
        "description": "Передракове ураження шкіри, спричинене тривалим впливом ультрафіолетового випромінювання.",
        "treatment": "Кріотерапія, топічні препарати (5-FU, імідохімод), фотодинамічна терапія.",
    },
    "bcc": {
        "name": "Базально-клітинна карцинома",
        "name_en": "Basal Cell Carcinoma",
        "abbr": "BCC",
        "color": "#FF6B6B",
        "risk": "Середній",
        "description": "Найпоширеніший тип раку шкіри, що виникає з базальних клітин епідермісу.",
        "treatment": "Хірургічне видалення, мікрографічна хірургія Моса, радіотерапія.",
    },
    "bkl": {
        "name": "Доброякісні кератози",
        "name_en": "Benign Keratosis-like Lesions",
        "abbr": "BKL",
        "color": "#E3B341",
        "risk": "Низький",
        "description": "Включає себорейні кератози, сонячне лентиго та плоскоклітинну папілому.",
        "treatment": "Зазвичай не потребує лікування; кріотерапія за косметичними показаннями.",
    },
    "df": {
        "name": "Дерматофіброма",
        "name_en": "Dermatofibroma",
        "abbr": "DF",
        "color": "#BC8CFF",
        "risk": "Дуже низький",
        "description": "Доброякісне новоутворення шкіри, що складається з фібробластів.",
        "treatment": "Спостереження; хірургічне видалення за бажанням пацієнта.",
    },
    "mel": {
        "name": "Меланома",
        "name_en": "Melanoma",
        "abbr": "MEL",
        "color": "#DA3633",
        "risk": "Критичний",
        "description": "Найнебезпечніший тип раку шкіри, що виникає з меланоцитів. Потребує негайного лікування.",
        "treatment": "Хірургічне видалення, імунотерапія, таргетна терапія, хіміотерапія.",
    },
    "nv": {
        "name": "Меланоцитарний невус",
        "name_en": "Melanocytic Nevi",
        "abbr": "NV",
        "color": "#58A6FF",
        "risk": "Низький",
        "description": "Звичайна родимка — доброякісне скупчення меланоцитів у шкірі.",
        "treatment": "Спостереження; видалення при зміні форми, кольору або розміру.",
    },
    "vasc": {
        "name": "Судинні ураження",
        "name_en": "Vascular Lesions",
        "abbr": "VASC",
        "color": "#39D353",
        "risk": "Низький",
        "description": "Включає ангіоми, ангіокератоми, піогенні гранульоми та крововиливи.",
        "treatment": "Лазерна терапія, склеротерапія, хірургічне видалення.",
    },
}

# Параметри навчання за замовчуванням
DEFAULT_TRAINING_PARAMS = {
    "test_size": 0.0,
    "val_size": 0.2,
    "image_size": 64,
    "batch_size": 32,
    "epochs": 30,
    "learning_rate": 0.001,
    "augmentation": True,
    "model_type": "EfficientNet-Like CNN",
}

RISK_COLORS = {
    "Критичний":    "#DA3633",
    "Високий":      "#F78166",
    "Середній":     "#E3B341",
    "Низький":      "#3FB950",
    "Дуже низький": "#58A6FF",
}
