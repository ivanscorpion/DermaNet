# -*- coding: utf-8 -*-
"""Фабрика моделей DermaNet."""

from model.cnn_model import SkinLesionCNN


def is_transfer_model(model_type: str) -> bool:
    if not model_type:
        return False
    t = model_type.lower()
    return any(k in t for k in (
        'resnet', 'transfer', 'перенесення', 'cnn resnet', 'рекомендовано',
    ))


def create_skin_model(image_size=64, num_classes=7, model_type=None):
    """
    Рекомендовано для диплому: CNN ResNet18 (transfer learning).
    Класичний пайплайн (ознаки + MLP) — для порівняльного експерименту.
    """
    model_type = model_type or "CNN ResNet18 (transfer learning — рекомендовано)"
    if is_transfer_model(model_type):
        from model.deep_cnn import TransferSkinModel
        return TransferSkinModel(
            image_size=image_size,
            num_classes=num_classes,
            model_type=model_type,
        )
    return SkinLesionCNN(
        image_size=image_size,
        num_classes=num_classes,
        model_type=model_type,
    )


def load_skin_model(path: str):
    """Завантаження класичної або CNN-моделі за метаданими .pkl."""
    import joblib
    meta = joblib.load(path)
    if meta.get('backend') == 'resnet18':
        from model.deep_cnn import TransferSkinModel
        return TransferSkinModel.load(path)
    return SkinLesionCNN.load(path)
