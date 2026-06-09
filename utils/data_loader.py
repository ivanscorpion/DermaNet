# -*- coding: utf-8 -*-
"""
Завантаження та попередня обробка датасету HAM10000
"""

import os
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


LABEL_MAP = {
    'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3,
    'mel': 4,  'nv': 5,  'vasc': 6
}
IDX_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
NUM_CLASSES = 7


def load_ham10000(data_dir: str, image_size: int = 64,
                  max_samples: int = None, callback=None) -> dict:
    """
    Завантажує датасет HAM10000.
    
    Args:
        data_dir:    Шлях до папки з датасетом
        image_size:  Розмір зображення (image_size x image_size)
        max_samples: Максимальна кількість зображень (None = всі)
        callback:    Функція зворотного виклику для прогресу (msg, pct)
    
    Returns:
        dict з 'X', 'y', 'df_meta', 'label_encoder'
    """
    if callback: callback("Пошук файлів метаданих...", 2)
    
    # Пошук CSV (у вибраній папці та батьківських до 3 рівнів вгору)
    meta_csv = _find_metadata_csv(data_dir)
    if meta_csv is None:
        raise FileNotFoundError(
            f"HAM10000_metadata.csv не знайдено!\n\n"
            f"Шукали у: {data_dir} та батьківських папках.\n\n"
            f"Вкажіть папку яка містить:\n"
            f"  - HAM10000_metadata.csv\n"
            f"  - HAM10000_images_part_1/ (папку з .jpg)"
        )
    
    if callback: callback(f"CSV знайдено: {os.path.basename(meta_csv)}", 3)
    df = pd.read_csv(meta_csv)
    if callback: callback(f"Завантажено метадані: {len(df)} записів", 5)
    
    # Пошук зображень у вибраній папці. Якщо в цій папці є зображення,
    # не розширюємо пошук на весь каталог з CSV, щоб не додавати інші набори.
    csv_dir = os.path.dirname(meta_csv)
    image_dirs = _find_image_dirs(data_dir)
    if not image_dirs and csv_dir != data_dir:
        for d in _find_image_dirs(csv_dir):
            if d not in image_dirs:
                image_dirs.append(d)
    if not image_dirs:
        raise FileNotFoundError(
            f"Папки із зображеннями (.jpg/.png) не знайдено!\n\n"
            f"Шукали у: {data_dir}\n"
            f"Поруч з CSV: {csv_dir}\n\n"
            f"Розпакуйте HAM10000_images_part_1 та part_2."
        )
    if callback: callback(f"Знайдено {len(image_dirs)} папки з зображеннями", 8)
    
    # Побудова мапи image_id -> шлях
    id_to_path = _build_image_index(image_dirs, callback)
    
    # Фільтрація записів для яких є зображення
    df['image_path'] = df['image_id'].map(id_to_path)
    df = df[df['image_path'].notna()].reset_index(drop=True)
    
    if len(df) == 0:
        raise ValueError("Жодного зображення не знайдено! Перевірте структуру папки.")
    
    if callback: callback(f"Доступно {len(df)} зображень", 15)
    
    # Обмеження кількості зразків (для тестування)
    if max_samples and max_samples < len(df):
        # Стратифікована вибірка без втрати стовпця dx
        per_class = max(1, max_samples // NUM_CLASSES)
        sampled_groups = []
        for _, group in df.groupby('dx'):
            sampled_groups.append(group.sample(min(len(group), per_class), random_state=42))
        df = pd.concat(sampled_groups, axis=0, ignore_index=True)
        if callback: callback(f"Обмежено до {len(df)} зображень", 18)
    
    # Завантаження та обробка зображень
    X, y, valid_indices = _load_images(df, image_size, callback)
    
    df = df.iloc[valid_indices].reset_index(drop=True)
    
    # Кодування міток
    le = LabelEncoder()
    le.classes_ = np.array(sorted(LABEL_MAP.keys()))
    y_encoded = np.array([LABEL_MAP.get(label, 0) for label in y])
    
    if callback: callback("Дані завантажено успішно!", 100)
    
    return {
        'X': X,
        'y': y_encoded,
        'y_labels': y,
        'df_meta': df,
        'label_encoder': le,
        'class_distribution': Counter(y),
        'image_size': image_size,
        'num_classes': NUM_CLASSES,
    }


def _find_metadata_csv(data_dir: str) -> str:
    """
    Пошук CSV файлу метаданих.
    Шукає у вказаній папці, батьківських папках (до 3 рівнів вгору),
    та рекурсивно у всіх підпапках.
    """
    candidates = [
        'ham10000_metadata.csv',
        'hmnist_metadata.csv',
        'metadata.csv',
        'skin_lesion_metadata.csv',
    ]
    
    # Збираємо всі папки для пошуку:
    # 1. Сама вибрана папка
    # 2. Батьківські папки (до 3 рівнів вгору)
    search_roots = [data_dir]
    parent = data_dir
    for _ in range(3):
        parent = os.path.dirname(parent)
        if parent and parent != search_roots[-1]:
            search_roots.append(parent)
    
    # Шукаємо у кожній root рекурсивно
    for search_root in search_roots:
        for root, dirs, files in os.walk(search_root):
            for fname in files:
                if fname.lower() in candidates:
                    return os.path.join(root, fname)
            for fname in files:
                if 'metadata' in fname.lower() and fname.endswith('.csv'):
                    return os.path.join(root, fname)
            for fname in files:
                if fname.endswith('.csv') and any(
                    k in fname.lower() for k in ['ham', 'skin', 'lesion', 'derm']
                ):
                    return os.path.join(root, fname)
    return None


def _find_image_dirs(data_dir: str) -> list:
    """
    Пошук папок із зображеннями.
    Спочатку шукає у вказаній папці і лише якщо там немає зображень,
    піднімається на 1-2 рівні вище.
    """
    image_dirs = []
    seen = set()

    # Перш за все шукаємо у самій вказаній папці.
    for root, dirs, files in os.walk(data_dir):
        jpg_files = [f for f in files
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if jpg_files and root not in seen:
            image_dirs.append(root)
            seen.add(root)
    if image_dirs:
        return image_dirs

    # Якщо у самій папці зображень немає, тоді розширюємо пошук до батьківських папок.
    search_roots = [data_dir]
    parent = data_dir
    for _ in range(2):
        parent = os.path.dirname(parent)
        if parent and parent != search_roots[-1]:
            search_roots.append(parent)

    for search_root in search_roots[1:]:
        for root, dirs, files in os.walk(search_root):
            jpg_files = [f for f in files
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if jpg_files and root not in seen:
                image_dirs.append(root)
                seen.add(root)
    return image_dirs


def _build_image_index(image_dirs: list, callback=None) -> dict:
    """Побудова індексу image_id -> повний шлях."""
    id_to_path = {}
    total_dirs = len(image_dirs)
    for i, img_dir in enumerate(image_dirs):
        if callback:
            pct = 8 + int((i / max(total_dirs, 1)) * 7)
            callback(f"Індексація: {img_dir}", pct)
        for fname in os.listdir(img_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_id = os.path.splitext(fname)[0]
                id_to_path[image_id] = os.path.join(img_dir, fname)
    return id_to_path


def _load_images(df: pd.DataFrame, image_size: int,
                 callback=None) -> tuple:
    """Завантаження та ресайзинг зображень."""
    X = []
    y = []
    valid_indices = []
    total = len(df)
    
    for i, (idx, row) in enumerate(df.iterrows()):
        if callback and i % 100 == 0:
            pct = 18 + int((i / max(total, 1)) * 75)
            callback(f"Завантаження зображень: {i}/{total}", pct)
        
        try:
            img = Image.open(row['image_path']).convert('RGB')
            img = img.resize((image_size, image_size), Image.LANCZOS)
            arr = np.array(img, dtype=np.float32) / 255.0
            X.append(arr)
            y.append(row['dx'])
            valid_indices.append(i)
        except Exception:
            continue
    
    return np.array(X), np.array(y), valid_indices


def augment_image(img_array: np.ndarray) -> np.ndarray:
    """
    Аугментація одного зображення (numpy array HxWxC, значення 0-1).
    Застосовує випадкові трансформації.
    """
    img = Image.fromarray((img_array * 255).astype(np.uint8))
    
    # Випадковий горизонтальний відзеркальний відбиток
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    
    # Випадковий вертикальний відзеркальний відбиток
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    
    # Випадкове обертання
    angle = random.uniform(-30, 30)
    img = img.rotate(angle, fillcolor=(128, 128, 128))
    
    # Яскравість
    if random.random() > 0.4:
        factor = random.uniform(0.7, 1.4)
        img = ImageEnhance.Brightness(img).enhance(factor)
    
    # Контрастність
    if random.random() > 0.4:
        factor = random.uniform(0.7, 1.4)
        img = ImageEnhance.Contrast(img).enhance(factor)
    
    # Насиченість
    if random.random() > 0.4:
        factor = random.uniform(0.7, 1.4)
        img = ImageEnhance.Color(img).enhance(factor)
    
    # Легке розмиття
    if random.random() > 0.7:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    
    return np.array(img, dtype=np.float32) / 255.0


def prepare_datasets(data: dict, image_size: int = 64,
                     test_size: float = 0.2, val_size: float = 0.2,
                     augmentation: bool = True,
                     external_test_dir: str = None, callback=None,
                     cnn_fast: bool = False) -> dict:
    """
    Розбиває дані на train/val/test, застосовує аугментацію.
    """
    X, y = data['X'], data['y']
    
    if callback: callback("Розбиття на train/val/test...", 5)
    
    # Якщо вказано зовнішній тестовий датасет — завантажуємо його і
    # вимагаємо, щоб він не перетинався з основним набором.
    if external_test_dir:
        if callback: callback(f"Завантаження зовнішнього тестового датасету...", 6)
        test_data = load_ham10000(
            external_test_dir,
            image_size=image_size,
            callback=lambda msg, pct: callback(msg, pct) if callback else None
        )
        X_test, y_test = test_data['X'], test_data['y']

        # Перевіряємо на перетин шляхів до зображень (якщо є метадані)
        meta_main = set()
        meta_test = set()
        if 'df_meta' in data and 'image_path' in data['df_meta'].columns:
            meta_main = set(data['df_meta']['image_path'].astype(str).tolist())
        if 'df_meta' in test_data and 'image_path' in test_data['df_meta'].columns:
            meta_test = set(test_data['df_meta']['image_path'].astype(str).tolist())
        if meta_main and meta_test and (meta_main & meta_test):
            raise ValueError("Зовнішній тестовий набір перетинається з тренувальними даними — використайте інший датасет.")

        # Використовуємо весь локальний набір для train+val
        X_trainval, y_trainval = X, y
    else:
        # Спочатку відкидаємо тестову вибірку (підтримка test_size=0)
        if test_size is None or test_size <= 0:
            X_trainval = X
            y_trainval = y
            X_test = np.empty((0,) + X.shape[1:], dtype=X.dtype)
            y_test = np.array([], dtype=y.dtype)
        else:
            X_trainval, X_test, y_trainval, y_test = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=42
            )
    
    # Потім відокремлюємо валідаційну
    # val_size задається як частка від всього набору (зручний інтерфейс),
    # тому перераховуємо у відношення до train+val якщо тест виділений локально.
    if external_test_dir:
        # Тут val_size інтерпретуємо відносно всього локального набору X
        val_ratio = val_size
    else:
        val_ratio = val_size / (1 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_ratio,
        stratify=y_trainval, random_state=42
    )
    
    if callback: callback(
        f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}", 10
    )
    
    # Ваги класів — з оригінального (незбалансованого) train, щоб MLP
    # враховував реальний дисбаланс на тесті після аугментації
    class_weights = _compute_class_weights(y_train)

    # Аугментація тренувальних даних для балансування класів
    if augmentation:
        if callback: callback("Аугментація тренувальних даних...", 15)
        if cnn_fast:
            X_train, y_train = _balance_with_augmentation_cnn_fast(X_train, y_train)
        else:
            X_train, y_train = _balance_with_augmentation(X_train, y_train, callback)
        if callback: callback(f"Після аугментації: {len(X_train)} зображень", 50)
    
    # Нормалізація (per-channel mean/std)
    if callback: callback("Нормалізація даних...", 55)
    mean = X_train.mean(axis=(0, 1, 2), keepdims=True)
    std  = X_train.std(axis=(0, 1, 2), keepdims=True) + 1e-7
    
    X_train = (X_train - mean) / std
    X_val   = (X_val   - mean) / std
    X_test  = (X_test  - mean) / std
    
    if callback: callback("Підготовка даних завершена", 100)
    
    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val':   X_val,   'y_val':   y_val,
        'X_test':  X_test,  'y_test':  y_test,
        'mean': mean, 'std': std,
        'class_weights': class_weights,
    }


def _balance_with_augmentation(X, y, callback=None):
    """Балансування класів через аугментацію (рідкісні класи — сильніше)."""
    class_counts = Counter(y)
    max_cnt = max(class_counts.values())
    rare_labels = {0, 1, 3, 6}  # akiec, bcc, df, vasc

    X_aug_list = [X]
    y_aug_list = [y]

    for cls, count in class_counts.items():
        if cls in rare_labels:
            target_count = int(max_cnt * 1.28)
        else:
            target_count = int(max_cnt * 1.05)
        if count < target_count:
            cls_idx = np.where(y == cls)[0]
            needed = target_count - count

            new_X = []
            for _ in range(needed):
                idx = cls_idx[np.random.randint(len(cls_idx))]
                aug = augment_image(X[idx])
                new_X.append(aug)

            X_aug_list.append(np.array(new_X))
            y_aug_list.append(np.full(needed, cls, dtype=y.dtype))
    
    X_balanced = np.concatenate(X_aug_list, axis=0)
    y_balanced = np.concatenate(y_aug_list, axis=0)
    
    # Перемішування
    shuffle_idx = np.random.permutation(len(X_balanced))
    return X_balanced[shuffle_idx], y_balanced[shuffle_idx]


def _balance_with_augmentation_cnn_fast(X, y, max_total=5500, cap_per_class=900):
    """
    Легке балансування для CNN: ~5–6k зображень замість 20k+.
    Зберігає якість для диплому, але навчання в рази швидше на CPU/GPU.
    """
    class_counts = Counter(y)
    median_cnt = int(np.median(list(class_counts.values())))
    target_base = min(cap_per_class, max(median_cnt, int(median_cnt * 1.12)))

    X_aug_list = [X]
    y_aug_list = [y]

    for cls, count in class_counts.items():
        target = min(cap_per_class, max(count, target_base))
        if count < target:
            cls_idx = np.where(y == cls)[0]
            needed = target - count
            new_X = []
            for _ in range(needed):
                idx = cls_idx[np.random.randint(len(cls_idx))]
                new_X.append(augment_image(X[idx]))
            X_aug_list.append(np.array(new_X))
            y_aug_list.append(np.full(needed, cls, dtype=y.dtype))

    X_balanced = np.concatenate(X_aug_list, axis=0)
    y_balanced = np.concatenate(y_aug_list, axis=0)

    if len(X_balanced) > max_total:
        idx_parts = []
        per_cls = max_total // NUM_CLASSES
        for cls in range(NUM_CLASSES):
            cls_idx = np.where(y_balanced == cls)[0]
            if len(cls_idx) == 0:
                continue
            take = min(len(cls_idx), per_cls)
            chosen = np.random.choice(cls_idx, take, replace=False)
            idx_parts.append(chosen)
        if idx_parts:
            keep = np.concatenate(idx_parts)
            np.random.shuffle(keep)
            X_balanced = X_balanced[keep]
            y_balanced = y_balanced[keep]

    shuffle_idx = np.random.permutation(len(X_balanced))
    return X_balanced[shuffle_idx], y_balanced[shuffle_idx]


def _compute_class_weights(y):
    """Ваги класів (inverse frequency), посилені для рідкісних класів."""
    counts = Counter(y)
    total = len(y)
    weights = {}
    for cls, cnt in counts.items():
        w = total / (NUM_CLASSES * cnt)
        boost = 2.6 if cls in {0, 1, 3, 6} else 1.6
        weights[cls] = float(w ** 0.42) * boost
    return weights


def preprocess_single_image(img_path: str, image_size: int,
                             mean, std) -> np.ndarray:
    """Попередня обробка одного зображення для передбачення."""
    img = Image.open(img_path).convert('RGB')
    img = img.resize((image_size, image_size), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - mean) / (std + 1e-7)
    return arr
