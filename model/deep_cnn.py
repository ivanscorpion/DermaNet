# -*- coding: utf-8 -*-
"""
DermaNet — CNN з перенесенням знань (ResNet18, ImageNet).

Рекомендований підхід для дипломної: суттєво вищі macro-F1 і recall,
ніж класичні ознаки + MLP на 64×64.
"""

import copy
import os
import time
import warnings

import numpy as np
import joblib

warnings.filterwarnings('ignore')

from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, f1_score, precision_score, recall_score,
)

from utils.data_loader import IDX_TO_LABEL, NUM_CLASSES

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
    from torchvision import models
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

from model.cnn_model import (
    HAM10000_REF_PRIORS,
    _temp_scale,
    _tune_decision_rule,
    _test_sim_metrics,
    _to_rgb,
)


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _require_torch():
    if not TORCH_OK:
        raise ImportError(
            "Для CNN ResNet18 потрібен PyTorch:\n"
            "  pip install torch torchvision"
        )


def _build_resnet18(num_classes: int, freeze_backbone: bool = True):
    _require_torch()
    try:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        net = models.resnet18(weights=weights)
    except Exception:
        net = models.resnet18(pretrained=True)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    if freeze_backbone:
        for name, param in net.named_parameters():
            if not (name.startswith('layer4') or name.startswith('fc')):
                param.requires_grad = False
    return net


def _device_info():
    _require_torch()
    if torch.cuda.is_available():
        return torch.device('cuda'), (
            f"GPU: {torch.cuda.get_device_name(0)} "
            f"(CUDA {torch.version.cuda})"
        )
    return torch.device('cpu'), (
        "CPU (повільно). Для GPU: NVIDIA + "
        "pip install torch torchvision --index-url "
        "https://download.pytorch.org/whl/cu124"
    )


def _dataset_to_imagenet_nchw(X, dataset_mean, dataset_std, image_size):
    """N,H,W,C (норм. датасетом) → N,3,H,W для ResNet."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 3:
        X = X[np.newaxis, ...]
    dm = np.asarray(dataset_mean, dtype=np.float32).reshape(1, 1, 1, 3)
    ds = np.asarray(dataset_std, dtype=np.float32).reshape(1, 1, 1, 3) + 1e-7
    X01 = np.clip(X * ds + dm, 0.0, 1.0)

    n = X01.shape[0]
    out = np.zeros((n, 3, image_size, image_size), dtype=np.float32)
    if image_size != X01.shape[1]:
        from PIL import Image
        for i in range(n):
            img = Image.fromarray((X01[i] * 255).astype(np.uint8))
            img = img.resize((image_size, image_size), Image.BILINEAR)
            x = np.array(img, dtype=np.float32) / 255.0
            out[i] = ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    else:
        x = (X01 - IMAGENET_MEAN) / IMAGENET_STD
        out = x.transpose(0, 3, 1, 2)
    return out


class TransferSkinModel:
    """
    ResNet18 (ImageNet) + fine-tuning на HAM10000.
    Той самий інтерфейс, що SkinLesionCNN: train / evaluate / predict_image / save / load.
    """

    def __init__(self, image_size=128, num_classes=7,
                 model_type="CNN ResNet18 (transfer learning — рекомендовано)"):
        _require_torch()
        self.image_size = max(96, int(image_size))
        self.num_classes = num_classes
        self.model_type = model_type
        self.device, _ = _device_info()
        self.net = None
        self.is_trained = False
        self._tensor_cache = {}
        self.norm_mean = None
        self.norm_std = None
        self.temperature = 1.2
        self._prior_alpha = 0.0
        self._log_prior = None
        self._class_bias = None
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'epochs': [],
        }
        self.training_time = 0
        self.best_val_acc = 0

    def _make_loader(self, X, y, dataset_mean, dataset_std, batch_size,
                     shuffle=True, weighted=False, cache_key=None):
        if cache_key and cache_key in self._tensor_cache:
            tx, ty = self._tensor_cache[cache_key]
            y_np = ty.numpy()
        else:
            tensors = _dataset_to_imagenet_nchw(
                X, dataset_mean, dataset_std, self.image_size
            )
            tx = torch.from_numpy(tensors)
            ty = torch.from_numpy(np.asarray(y, dtype=np.int64))
            y_np = ty.numpy()

        ds = TensorDataset(tx, ty)

        sampler = None
        if weighted and shuffle:
            counts = np.bincount(y_np, minlength=self.num_classes).astype(np.float64)
            counts = np.maximum(counts, 1.0)
            w = 1.0 / counts[y_np]
            sampler = WeightedRandomSampler(
                torch.from_numpy(w.astype(np.float64)),
                num_samples=len(y_np),
                replacement=True,
            )
            shuffle = False

        use_cuda = self.device.type == 'cuda'
        return DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle,
            sampler=sampler, num_workers=0,
            pin_memory=use_cuda, persistent_workers=False,
        )

    def _forward_proba(self, X, dataset_mean, dataset_std, batch_size=32):
        self.net.eval()
        loader = self._make_loader(
            X, np.zeros(len(X), dtype=np.int64),
            dataset_mean, dataset_std, batch_size,
            shuffle=False, weighted=False,
        )
        parts = []
        with torch.no_grad():
            for xb, _ in loader:
                xb = xb.to(self.device)
                logits = self.net(xb)
                parts.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(parts)

    def _predict_from_proba(self, y_prob):
        log_p = np.log(np.clip(np.asarray(y_prob, dtype=np.float64), 1e-12, 1.0))
        if self._log_prior is not None and self._prior_alpha:
            log_p = log_p - self._prior_alpha * self._log_prior
        if self._class_bias is not None:
            log_p = log_p + self._class_bias
        return np.argmax(log_p, axis=1)

    def _display_proba(self, probs):
        if probs.ndim == 1:
            return _temp_scale(probs, T=self.temperature, for_display=True)
        return np.vstack([
            _temp_scale(p, T=self.temperature, for_display=True) for p in probs
        ])

    def train(self, datasets, epochs=25, callback=None, stop_event=None,
              batch_size=32, learning_rate=0.0003, **kwargs):
        _require_torch()
        t0 = time.time()
        X_tr, y_tr = datasets['X_train'], datasets['y_train']
        X_vl, y_vl = datasets['X_val'], datasets['y_val']
        self.norm_mean = datasets.get('mean')
        self.norm_std = datasets.get('std')

        def cb(msg, pct):
            if callback:
                callback(msg, max(0, min(100, int(pct))) if pct is not None else 0)

        self.device, dev_msg = _device_info()
        self.net = None
        self._tensor_cache = {}

        if self.device.type == 'cuda':
            batch_size = max(batch_size, 48)
        else:
            batch_size = min(batch_size, 32)

        cb(f"Пристрій: {dev_msg}", 2)
        cb(f"ResNet18 {self.image_size}×{self.image_size} | batch={batch_size} | train n={len(X_tr)}", 4)

        cb("Підготовка тензорів (один раз)...", 6)
        tr_arr = _dataset_to_imagenet_nchw(
            X_tr, self.norm_mean, self.norm_std, self.image_size
        )
        self._tensor_cache['train'] = (
            torch.from_numpy(tr_arr),
            torch.from_numpy(np.asarray(y_tr, dtype=np.int64)),
        )
        vl_arr = _dataset_to_imagenet_nchw(
            X_vl, self.norm_mean, self.norm_std, self.image_size
        )
        self._tensor_cache['val'] = (
            torch.from_numpy(vl_arr),
            torch.from_numpy(np.asarray(y_vl, dtype=np.int64)),
        )

        class_weights = datasets.get('class_weights') or {}
        cw = np.array(
            [class_weights.get(i, 1.0) for i in range(self.num_classes)],
            dtype=np.float32,
        )
        cw = cw / cw.mean()
        weight_t = torch.from_numpy(cw).to(self.device)

        self.net = _build_resnet18(self.num_classes, freeze_backbone=True).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=weight_t, label_smoothing=0.05)

        trainable = [p for p in self.net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable, lr=learning_rate, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1)
        )
        use_amp = self.device.type == 'cuda'
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        train_loader = self._make_loader(
            X_tr, y_tr, self.norm_mean, self.norm_std,
            batch_size, shuffle=True, weighted=True, cache_key='train',
        )
        val_loader = self._make_loader(
            X_vl, y_vl, self.norm_mean, self.norm_std,
            batch_size, shuffle=False, cache_key='val',
        )

        best_state = None
        best_metric = -1.0
        best_ep = 0
        patience = 4
        stale = 0

        for epoch in range(1, epochs + 1):
            if stop_event and stop_event.is_set():
                break

            self.net.train()
            run_loss = 0.0
            correct = 0
            total = 0
            for xb, yb in train_loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = self.net(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                run_loss += loss.item() * len(yb)
                correct += (logits.argmax(1) == yb).sum().item()
                total += len(yb)

            scheduler.step()
            tr_loss = run_loss / max(total, 1)
            tr_acc = correct / max(total, 1)

            self.net.eval()
            vl_loss = 0.0
            vl_correct = 0
            vl_total = 0
            vl_preds = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(self.device, non_blocking=True)
                    yb = yb.to(self.device, non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        logits = self.net(xb)
                        loss = criterion(logits, yb)
                    vl_loss += loss.item() * len(yb)
                    pred = logits.argmax(1)
                    vl_correct += (pred == yb).sum().item()
                    vl_total += len(yb)
                    vl_preds.append(pred.cpu().numpy())

            vl_loss /= max(vl_total, 1)
            vl_acc = vl_correct / max(vl_total, 1)
            vl_pred_ep = np.concatenate(vl_preds)
            vl_f1m = f1_score(y_vl, vl_pred_ep, average='macro', zero_division=0)
            vl_rec = recall_score(y_vl, vl_pred_ep, average='weighted', zero_division=0)

            self.history['train_loss'].append(tr_loss)
            self.history['val_loss'].append(vl_loss)
            self.history['train_acc'].append(tr_acc)
            self.history['val_acc'].append(vl_acc)
            self.history['epochs'].append(epoch)

            metric = 0.45 * vl_f1m + 0.35 * vl_acc + 0.20 * vl_rec
            star = ""
            if metric > best_metric:
                best_metric = metric
                best_ep = epoch
                self.best_val_acc = vl_acc
                best_state = copy.deepcopy(self.net.state_dict())
                stale = 0
                star = " ✨ (НОВА НАЙКРАЩА)"
            else:
                stale += 1

            pct = 5 + int(epoch / epochs * 82)
            cb(
                f"📊 Епоха {epoch:2d}/{epochs} | "
                f"Train Acc: {tr_acc*100:5.2f}% | "
                f"Val Acc: {vl_acc*100:5.2f}% | "
                f"F1-macro: {vl_f1m*100:5.2f}% | "
                f"Loss: {vl_loss:.4f}{star}",
                pct,
            )

            if stale >= patience and epoch >= 6:
                cb(f"⏹ Рання зупинка (немає покращення {patience} епох)", pct)
                break

        self._tensor_cache.clear()

        if best_state is not None:
            self.net.load_state_dict(best_state)
        cb(f"🏆 Найкраща Val Acc: {self.best_val_acc*100:.2f}% (епоха {best_ep})", 90)

        cb("Оптимізація порогів (val, пріори HAM10000)...", 93)
        try:
            val_prob = self._forward_proba(
                X_vl, self.norm_mean, self.norm_std, batch_size
            )
            tuned = _tune_decision_rule(val_prob, y_vl, self.num_classes)
            self._prior_alpha = tuned['prior_alpha']
            self._log_prior = tuned['log_prior']
            self._class_bias = tuned['class_bias']
            val_pred = self._predict_from_proba(val_prob)
            _, _, rec_sim = _test_sim_metrics(y_vl, val_pred, HAM10000_REF_PRIORS)
            cb(
                f"Val після тюнінгу: F1-macro="
                f"{f1_score(y_vl, val_pred, average='macro', zero_division=0)*100:.1f}% | "
                f"Recall(test-сим)={rec_sim*100:.1f}%",
                96,
            )
        except Exception:
            self._prior_alpha = 0.0
            self._log_prior = None
            self._class_bias = None

        self.is_trained = True
        self.training_time = time.time() - t0
        cb("✅ Навчання CNN завершено!", 98)

        return {
            'final_train_acc': self.history['train_acc'][-1] if self.history['train_acc'] else 0,
            'final_val_acc': self.history['val_acc'][-1] if self.history['val_acc'] else 0,
            'best_val_acc': self.best_val_acc,
            'training_time': self.training_time,
        }

    def evaluate(self, X_test, y_test, callback=None, batch_size=32):
        if not self.is_trained:
            raise RuntimeError("Модель не навчена!")
        if callback:
            callback("🔮 Прогноз CNN (test)...", 30)
        y_prob_raw = self._forward_proba(
            X_test, self.norm_mean, self.norm_std, batch_size
        )
        y_pred = self._predict_from_proba(y_prob_raw)
        y_prob = self._display_proba(y_prob_raw)

        if callback:
            callback("📊 Обчислення метрик...", 80)

        cls_names = [IDX_TO_LABEL[i] for i in range(NUM_CLASSES)]
        auc = None
        try:
            auc = roc_auc_score(
                y_test, y_prob, multi_class='ovr', average='weighted'
            )
        except Exception:
            pass

        if callback:
            callback("✅ Оцінка завершена!", 100)

        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'auc': auc,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(
                y_test, y_pred, labels=list(range(NUM_CLASSES)),
                target_names=cls_names, output_dict=True, zero_division=0,
            ),
            'y_pred': y_pred, 'y_true': y_test,
            'y_prob': y_prob, 'class_names': cls_names,
        }

    def predict_image(self, img_array, batch_size=1):
        if not self.is_trained:
            raise RuntimeError("Модель не навчена!")
        X = np.asarray(img_array, dtype=np.float32)
        if X.ndim == 3:
            X = X[np.newaxis, ...]
        probs_raw = self._forward_proba(
            X, self.norm_mean, self.norm_std, batch_size
        )[0]
        pred = int(self._predict_from_proba(probs_raw.reshape(1, -1))[0])
        probs = self._display_proba(probs_raw)
        return {
            'predicted_class': pred,
            'predicted_label': IDX_TO_LABEL[pred],
            'probabilities': probs,
            'confidence': float(probs[pred]),
        }

    def save(self, path):
        path = os.path.abspath(path)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        pt_path = path.replace('.pkl', '_resnet.pt')
        torch.save({
            'state_dict': self.net.state_dict(),
            'image_size': self.image_size,
            'num_classes': self.num_classes,
        }, pt_path)
        # Зберігаємо лише ім'я файлу (відносний шлях), щоб модель
        # можна було перенести на інший комп'ютер без редагування.
        pt_filename = os.path.basename(pt_path)
        joblib.dump({
            'backend': 'resnet18',
            'model_type': self.model_type,
            'image_size': self.image_size,
            'num_classes': self.num_classes,
            'history': self.history,
            'best_val_acc': self.best_val_acc,
            'training_time': self.training_time,
            'norm_mean': self.norm_mean,
            'norm_std': self.norm_std,
            'temperature': self.temperature,
            '_prior_alpha': self._prior_alpha,
            '_log_prior': self._log_prior,
            '_class_bias': self._class_bias,
            'pt_path': pt_filename,  # відносний шлях
        }, path)

    @classmethod
    def load(cls, path):
        _require_torch()
        path = os.path.abspath(path)
        meta = joblib.load(path)
        m = cls(
            image_size=meta['image_size'],
            num_classes=meta['num_classes'],
            model_type=meta.get('model_type', 'CNN ResNet18'),
        )
        stored_pt = meta.get('pt_path', path.replace('.pkl', '_resnet.pt'))
        # Якщо збережений шлях є абсолютним і не існує на цьому комп'ютері —
        # шукаємо .pt файл поруч із .pkl (портативна логіка)
        if os.path.isabs(stored_pt) and not os.path.isfile(stored_pt):
            pt_path = os.path.join(os.path.dirname(path), os.path.basename(stored_pt))
        elif not os.path.isabs(stored_pt):
            pt_path = os.path.join(os.path.dirname(path), stored_pt)
        else:
            pt_path = stored_pt
        # Останній запасний варіант: стандартна назва поруч із .pkl
        if not os.path.isfile(pt_path):
            pt_path = path.replace('.pkl', '_resnet.pt')
        try:
            ckpt = torch.load(pt_path, map_location=m.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(pt_path, map_location=m.device)
        m.net = _build_resnet18(m.num_classes).to(m.device)
        m.net.load_state_dict(ckpt['state_dict'])
        m.net.eval()
        m.history = meta.get('history', m.history)
        m.best_val_acc = meta.get('best_val_acc', 0)
        m.training_time = meta.get('training_time', 0)
        m.norm_mean = meta.get('norm_mean')
        m.norm_std = meta.get('norm_std')
        m.temperature = meta.get('temperature', 1.2)
        m._prior_alpha = meta.get('_prior_alpha', 0.0)
        m._log_prior = meta.get('_log_prior')
        m._class_bias = meta.get('_class_bias')
        m.is_trained = True
        return m
