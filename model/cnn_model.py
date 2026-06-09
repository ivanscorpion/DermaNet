# -*- coding: utf-8 -*-
"""
DermaNet — Нейромережева модель v5 (ФІНАЛЬНА)

Вирішені проблеми:
  1. Всі 7 класів у передбаченнях (balanced class_weight + аугментація)
  2. Реалістичні ймовірності (не 100%) через калібрацію + temperature scaling
  3. Потужний екстрактор ~580 ознак
  4. Нейромережевий класифікатор Deep MLP та гібридні конфігурації з RF
"""

import copy
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, f1_score, precision_score, recall_score,
    log_loss
)
import joblib, os, time, warnings
warnings.filterwarnings('ignore')

from utils.data_loader import IDX_TO_LABEL, NUM_CLASSES

# Розподіл HAM10000 на тесті (орієнтир для корекції; val стратифікований ~1/7)
HAM10000_REF_PRIORS = np.array([
    0.0287, 0.0495, 0.1067, 0.0118, 0.1352, 0.6528, 0.0154
], dtype=np.float64)
HAM10000_REF_PRIORS /= HAM10000_REF_PRIORS.sum()
RARE_CLASS_IDS = (0, 1, 3, 6)  # akiec, bcc, df, vasc


# ──────────────────────────────────────────────
#  Утиліти
# ──────────────────────────────────────────────
def _to_rgb(img):
    """Гарантує (H,W,3) float32 0–1."""
    img = np.array(img, dtype=np.float32)
    while img.ndim > 3:
        img = img[0]
    if img.ndim == 2:
        img = np.stack([img]*3, axis=-1)
    elif img.shape[-1] != 3:
        img = img[:,:,:3]
    if img.max() > 1.5:
        img = img / 255.0
    return np.clip(img, 0.0, 1.0)


def _temp_scale(probs, T=1.2, for_display=True):
    """
    Temperature scaling (+ м’яке згладжування лише для UI).
    Для argmax-рішення використовуйте for_display=False.
    """
    n   = len(probs)
    eps = 0.02 if for_display else 0.0
    p   = (1-eps)*np.array(probs, dtype=np.float64) + (eps/n if eps else 0)
    p   = np.clip(p, 1e-10, 1.0)
    logits = np.log(p) / T
    logits -= logits.max()
    e = np.exp(logits)
    r = e / e.sum()
    if for_display:
        r = np.clip(r, 0.005, 0.88)
        r = r / r.sum()
    return r.astype(np.float32)


def _per_class_recalls(y_true, y_pred, n_classes):
    recalls = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        mask = y_true == c
        if mask.sum() > 0:
            recalls[c] = (y_pred[mask] == c).mean()
    return recalls


def _test_sim_metrics(y_true, y_pred, priors):
    """Метрики з вагами як на тесті HAM10000 (val стратифікований — інакше)."""
    priors = np.asarray(priors, dtype=np.float64)
    priors = priors / priors.sum()
    f1m = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_per = f1_score(
        y_true, y_pred, average=None, zero_division=0,
        labels=list(range(len(priors)))
    )
    rec_per = _per_class_recalls(y_true, y_pred, len(priors))
    f1_test = float(np.dot(f1_per, priors))
    rec_test = float(np.dot(rec_per, priors))
    return f1m, f1_test, rec_test


def _metrics_score(y_true, y_pred, priors=None):
    """Цільова функція: macro-F1 ≥ 50%, recall (як на тесті) ≥ 70%."""
    priors = priors if priors is not None else HAM10000_REF_PRIORS
    f1m, f1_test, rec_test = _test_sim_metrics(y_true, y_pred, priors)
    recmac = recall_score(y_true, y_pred, average='macro', zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    score = 0.32 * f1m + 0.22 * f1_test + 0.36 * rec_test + 0.10 * recmac
    score += max(0.0, f1m - 0.50) * 5.0
    score += max(0.0, rec_test - 0.70) * 5.0
    if f1m >= 0.50 and rec_test >= 0.70:
        score += 2.5
    return score, f1m, rec_test


def _decision_scores(log_p, alpha, log_prior, bias):
    return log_p - alpha * log_prior + bias


def _tune_decision_rule(y_prob, y_true, num_classes):
    """
    Підбір рішення на val з пріорами HAM10000 (тест imbalanced, val — ні).
    """
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=int)
    log_p = np.log(np.clip(y_prob, 1e-12, 1.0))

    ref = HAM10000_REF_PRIORS[:num_classes]
    log_prior = np.log(np.clip(ref, 1e-8, 1.0))
    rare_boost = np.log(1.0 / np.clip(ref, 1e-8, 1.0))
    rare_boost -= rare_boost.mean()

    best_score = -1.0
    best_alpha, best_beta, best_gamma = 0.0, 0.0, 0.0
    bias = np.zeros(num_classes, dtype=np.float64)

    for alpha in np.linspace(0.0, 1.20, 25):
        for beta in np.linspace(0.0, 2.5, 26):
            for gamma in np.linspace(0.0, 1.8, 19):
                b = beta * rare_boost.copy()
                for c in RARE_CLASS_IDS:
                    if c < num_classes:
                        b = b.copy()
                        b[c] += gamma * 0.35
                scores = _decision_scores(log_p, alpha, log_prior, b)
                y_pred = np.argmax(scores, axis=1)
                score, _, _ = _metrics_score(y_true, y_pred)
                if score > best_score:
                    best_score = score
                    best_alpha, best_beta, best_gamma = float(alpha), float(beta), float(gamma)
                    bias = b.copy()

    for _ in range(6):
        improved = False
        for c in range(num_classes):
            for delta in (-0.18, -0.09, -0.04, 0.04, 0.09, 0.18):
                trial = bias.copy()
                trial[c] += delta
                scores = _decision_scores(log_p, best_alpha, log_prior, trial)
                y_pred = np.argmax(scores, axis=1)
                score, _, _ = _metrics_score(y_true, y_pred)
                if score > best_score:
                    best_score = score
                    bias = trial
                    improved = True
        if not improved:
            break

    return {
        'prior_alpha': best_alpha,
        'log_prior':   log_prior.astype(np.float32),
        'class_bias':  bias.astype(np.float32),
        'beta':        best_beta,
        'gamma':       best_gamma,
    }


def _tune_ensemble_weight(p_mlp, p_rf, y_true, num_classes):
    """Швидкий підбір ваги MLP (грубий grid, без повного тюнінгу на кожному w)."""
    if p_mlp is None or p_rf is None:
        return 0.40
    ref = HAM10000_REF_PRIORS[:num_classes]
    log_prior = np.log(np.clip(ref, 1e-8, 1.0))
    rare_boost = np.log(1.0 / np.clip(ref, 1e-8, 1.0))
    rare_boost -= rare_boost.mean()

    best_w, best_score = 0.35, -1.0
    for w in np.linspace(0.15, 0.55, 13):
        log_p = np.log(np.clip(w * p_mlp + (1.0 - w) * p_rf, 1e-12, 1.0))
        for alpha in (0.35, 0.65, 0.95):
            for beta in (0.6, 1.2, 1.8):
                b = beta * rare_boost.copy()
                for c in RARE_CLASS_IDS:
                    if c < num_classes:
                        b[c] += 0.25
                y_pred = np.argmax(_decision_scores(log_p, alpha, log_prior, b), axis=1)
                score, _, _ = _metrics_score(y_true, y_pred)
                if score > best_score:
                    best_score = score
                    best_w = float(w)
    return best_w


# ──────────────────────────────────────────────
#  Головна модель
# ──────────────────────────────────────────────
class SkinLesionCNN:
    """
    Pipeline:
      зображення → FeatureExtractor (~580 ознак)
                 → StandardScaler
                 → PCA (whiten=True, 250 компонент)
                 → MLP + RF (окремо)
                 → CalibratedClassifierCV (sigmoid, cv='prefit')
                 → soft-vote MLP×0.4 + RF×0.6
                 → temperature scaling T=1.5
    """

    def __init__(self, image_size=64, num_classes=7,
                 model_type="Глибока нейромережа (Deep MLP)"):
        self.image_size  = image_size
        self.num_classes = num_classes
        self.model_type  = model_type
        self.is_trained  = False
        self.scaler      = StandardScaler()
        self.pca         = None
        self.classifier  = None   # MLP base
        self.calibrator  = None   # cal. MLP
        self._cal_rf     = None   # cal. RF
        self.norm_mean   = None
        self.norm_std    = None
        self.temperature = 1.2
        self._prior_alpha = 0.0
        self._log_prior = None
        self._class_bias = None
        self._ensemble_w_mlp = 0.35
        self._cal_rf2 = None
        self.feature_extractor = MultiScaleFeatureExtractor(image_size)
        self.history = {
            'train_loss':[], 'val_loss':[],
            'train_acc': [], 'val_acc': [],
            'epochs':    []
        }
        self.training_time = 0
        self.best_val_acc  = 0

    # ── витягування ознак ──────────────────────
    def extract_features(self, X, batch_size=32, callback=None):
        out, total = [], len(X)
        for i in range(0, total, batch_size):
            batch = X[i:i+batch_size]
            out.append(np.array([
                self.feature_extractor.extract(img) for img in batch
            ]))
            if callback:
                pct = int((i+len(batch))/total*100)
                callback(f"Витягування ознак: {min(i+batch_size,total)}/{total}", pct)
        return np.vstack(out)

    # ── навчання ──────────────────────────────
    def train(self, datasets, epochs=30, callback=None, stop_event=None, **kwargs):
        t0 = time.time()
        X_tr, y_tr = datasets['X_train'], datasets['y_train']
        X_vl, y_vl = datasets['X_val'],   datasets['y_val']
        self.norm_mean = datasets.get('mean')
        self.norm_std  = datasets.get('std')

        def cb(msg, pct):
            if callback:
                callback(msg, max(0, min(100, int(pct))) if pct is not None else 0)

        # Визначаємо, які компоненти навчати
        # Підтримуються як нові українські, так і старі англійські назви для зворотної сумісності
        train_mlp = True
        train_rf = False

        if "Random Forest" in self.model_type or "Випадковий ліс" in self.model_type:
            if "Гібридний" in self.model_type or "Hybrid" in self.model_type or "+" in self.model_type:
                train_mlp = True
                train_rf = True
            else:
                train_mlp = False
                train_rf = True
        elif "Gradient Boosting" in self.model_type:
            # Трактуємо старий варіант як порівняльний Random Forest
            train_mlp = False
            train_rf = True
            self.model_type = "Порівняльний метод: Random Forest"

        # 1. Features
        cb("Витягування ознак (train)...", 2)
        F_tr = self.extract_features(X_tr,
            callback=lambda m,p: cb(m, int(p*.18)))

        cb("Витягування ознак (val)...", 20)
        F_vl = self.extract_features(X_vl,
            callback=lambda m,p: cb(m, 20+int(p*.04)))

        if stop_event and stop_event.is_set(): return {}

        # 2. Scale + PCA
        cb("StandardScaler...", 25)
        F_tr_sc = self.scaler.fit_transform(F_tr)
        F_vl_sc = self.scaler.transform(F_vl)

        n = min(280, F_tr_sc.shape[1], F_tr_sc.shape[0]-1)
        self.pca = PCA(n_components=n, random_state=42, whiten=True)
        F_tr_p   = self.pca.fit_transform(F_tr_sc)
        F_vl_p   = self.pca.transform(F_vl_sc)
        var_exp  = self.pca.explained_variance_ratio_.sum()*100
        cb(f"PCA: {F_tr_sc.shape[1]}→{n} ({var_exp:.1f}% дисперсії)", 30)

        if stop_event and stop_event.is_set(): return {}

        # 2.5. Class weights -> sample weights for MLP
        sample_weight = None
        if datasets.get('class_weights'):
            class_weights = datasets['class_weights']
            sample_weight = np.array([class_weights.get(cls, 1.0) for cls in y_tr], dtype=np.float64)

        # 3. MLP iterative
        if train_mlp:
            cb("Ініціалізація нейронної мережі (MLP)...", 33)
            # Налаштування гіперпараметрів нейромережі
            if "Regulated" in self.model_type or "Оптимізована" in self.model_type or "ResNet-Like" in self.model_type:
                hidden = (256, 128, 64, 32)
                alpha = 0.05
                lr_init = 0.0005
                cb("Налаштування MLP: Глибока мережа з регуляризацією (256,128,64,32), alpha=0.05", 34)
            else:
                hidden = (512, 256, 128, 64)
                alpha = 0.005
                lr_init = 0.001
                cb("Налаштування MLP: Глибока мережа прямого поширення (512,256,128,64), alpha=0.005", 34)

            cb("Навчання нейронної мережі (MLP)...", 35)
            mlp = MLPClassifier(
                hidden_layer_sizes=hidden,
                activation='relu', solver='adam',
                alpha=alpha, batch_size=64,
                learning_rate='adaptive',
                learning_rate_init=lr_init,
                max_iter=1, warm_start=True,
                random_state=42, verbose=False,
            )

            best_ep = 0
            best_mlp = None
            best_metric = -1.0
            for epoch in range(1, epochs+1):
                if stop_event and stop_event.is_set(): break
                if sample_weight is not None:
                    mlp.fit(F_tr_p, y_tr, sample_weight=sample_weight)
                else:
                    mlp.fit(F_tr_p, y_tr)

                tr_acc = accuracy_score(y_tr, mlp.predict(F_tr_p))
                vl_pred = mlp.predict(F_vl_p)
                vl_acc = accuracy_score(y_vl, vl_pred)
                vl_f1m = f1_score(y_vl, vl_pred, average='macro', zero_division=0)
                vl_rec = recall_score(y_vl, vl_pred, average='weighted', zero_division=0)
                p = mlp.predict_proba(F_tr_p)
                tr_loss = log_loss(y_tr, p, labels=mlp.classes_)
                p = mlp.predict_proba(F_vl_p)
                vl_loss = log_loss(y_vl, p, labels=mlp.classes_)

                self.history['train_loss'].append(tr_loss)
                self.history['val_loss'].append(vl_loss)
                self.history['train_acc'].append(tr_acc)
                self.history['val_acc'].append(vl_acc)
                self.history['epochs'].append(epoch)

                star = ""
                metric = 0.40 * vl_f1m + 0.35 * vl_acc + 0.25 * vl_rec
                if metric > best_metric:
                    best_metric = metric
                    self.best_val_acc = vl_acc
                    best_ep = epoch
                    best_mlp = copy.deepcopy(mlp)
                    star = " ✨ (НОВА НАЙКРАЩА)"

                pct = 35 + int(epoch/epochs*40)
                cb(f"📊 Епоха {epoch:2d}/{epochs} | "
                   f"Train Acc: {tr_acc*100:5.2f}% | "
                   f"Val Acc: {vl_acc*100:5.2f}% | "
                   f"Loss: {vl_loss:.4f}{star}", pct)

            if stop_event and stop_event.is_set():
                self.classifier  = mlp
                self.calibrator  = mlp
                self._cal_rf     = None
                self.is_trained  = True
                self.training_time = time.time()-t0
                return {}

            if best_mlp is not None:
                self.classifier = best_mlp
                self.calibrator = best_mlp
            else:
                self.classifier = mlp
                self.calibrator = mlp

            cb(f"🏆 Найкраща Val Acc нейромережі: {self.best_val_acc*100:.2f}% (епоха {best_ep})", 76)
        else:
            self.classifier = None
            self.calibrator = None
            self.history = {
                'train_loss': [], 'val_loss': [],
                'train_acc':  [], 'val_acc':  [],
                'epochs':     []
            }

        rf2 = None

        # 4. RF
        if train_rf:
            cb("Навчання Random Forest...", 77)
            rf = RandomForestClassifier(
                n_estimators=200, max_depth=25,
                min_samples_leaf=2, max_features='sqrt',
                class_weight='balanced',
                n_jobs=-1, random_state=42
            )
            rf.fit(F_tr_p, y_tr)
            rf_vl = accuracy_score(y_vl, rf.predict(F_vl_p))
            cb(f"RF Val Acc: {rf_vl*100:.1f}%", 80)
            
            if not train_mlp:
                self.best_val_acc = rf_vl
        else:
            rf = None

        # 4b. Допоміжний RF для Deep MLP (покращує macro-F1 на рідкісних класах)
        if train_mlp and rf is None:
            cb("Допоміжний Random Forest (ансамбль ×2)...", 76)
            rf = RandomForestClassifier(
                n_estimators=220, max_depth=32,
                min_samples_leaf=1, max_features='sqrt',
                class_weight='balanced_subsample',
                n_jobs=-1, random_state=43
            )
            rf.fit(F_tr_p, y_tr)
            rf2 = RandomForestClassifier(
                n_estimators=220, max_depth=30,
                min_samples_leaf=1, max_features='log2',
                class_weight='balanced',
                n_jobs=-1, random_state=44
            )
            rf2.fit(F_tr_p, y_tr)
            train_rf = True
        else:
            rf2 = None

        # 5. Calibrate
        if train_mlp and self.classifier is not None:
            cb("Калібрування ймовірностей MLP (на val)...", 82)
            try:
                cal_mlp = CalibratedClassifierCV(self.classifier, method='sigmoid', cv='prefit')
                cal_mlp.fit(F_vl_p, y_vl)
                self.calibrator = cal_mlp
                cb("✅ Калібрування MLP завершено", 85)
            except Exception as e:
                try:
                    cal_mlp = CalibratedClassifierCV(self.classifier, method='sigmoid', cv=3)
                    cal_mlp.fit(F_tr_p, y_tr)
                    self.calibrator = cal_mlp
                    cb("✅ Калібрування MLP завершено (cv=3)", 85)
                except Exception as inner_e:
                    self.calibrator = self.classifier
                    cb(f"⚠️ Калібрування MLP: {e}; fallback: {inner_e}", 85)
        else:
            self.calibrator = None

        if train_rf and rf is not None:
            cb("Калібрування ймовірностей RF (на val)...", 87)
            try:
                cal_rf = CalibratedClassifierCV(rf, method='sigmoid', cv='prefit')
                cal_rf.fit(F_vl_p, y_vl)
                self._cal_rf = cal_rf
                cb("✅ Калібрування RF завершено", 90)
            except Exception as e:
                try:
                    cal_rf = CalibratedClassifierCV(rf, method='sigmoid', cv=3)
                    cal_rf.fit(F_tr_p, y_tr)
                    self._cal_rf = cal_rf
                    cb("✅ Калібрування RF завершено (cv=3)", 90)
                except Exception as inner_e:
                    self._cal_rf = rf
                    cb(f"⚠️ Калібрування RF: {e}; fallback: {inner_e}", 90)
        else:
            self._cal_rf = None

        self._cal_rf2 = None
        if train_rf and rf is not None and rf2 is not None:
            cb("Калібрування другого RF...", 91)
            try:
                cal_rf2 = CalibratedClassifierCV(rf2, method='sigmoid', cv='prefit')
                cal_rf2.fit(F_vl_p, y_vl)
                self._cal_rf2 = cal_rf2
            except Exception:
                self._cal_rf2 = rf2

        # 6. Вага ансамблю + правило рішення (пріори HAM10000)
        cb("Оптимізація ансамблю та порогів (val)...", 93)
        try:
            p_mlp, p_rf = self._proba_heads(F_vl_p)
            if p_mlp is not None and p_rf is not None:
                self._ensemble_w_mlp = _tune_ensemble_weight(
                    p_mlp, p_rf, y_vl, self.num_classes
                )
            val_prob = self._blend_proba(p_mlp, p_rf)
            tuned = _tune_decision_rule(val_prob, y_vl, self.num_classes)
            self._prior_alpha = tuned['prior_alpha']
            self._log_prior = tuned['log_prior']
            self._class_bias = tuned['class_bias']
            val_pred = self._predict_from_proba(val_prob)
            _, _, rec_sim = _test_sim_metrics(y_vl, val_pred, HAM10000_REF_PRIORS)
            cb(
                f"Val після тюнінгу: F1-macro={f1_score(y_vl, val_pred, average='macro', zero_division=0)*100:.1f}% | "
                f"Recall(test-сим)={rec_sim*100:.1f}% | w_MLP={self._ensemble_w_mlp:.2f}",
                95
            )
        except Exception:
            self._prior_alpha = 0.0
            self._log_prior = None
            self._class_bias = None
            self._ensemble_w_mlp = 0.35

        self.is_trained    = True
        self.training_time = time.time()-t0
        cb("✅ Навчання завершено!", 96)

        return {
            'final_train_acc': self.history['train_acc'][-1] if self.history['train_acc'] else (rf_vl if train_rf else 0),
            'final_val_acc':   self.history['val_acc'][-1]   if self.history['val_acc']   else (rf_vl if train_rf else 0),
            'best_val_acc':    self.best_val_acc,
            'training_time':   self.training_time,
        }

    # ── прогноз ───────────────────────────────
    def _proba_heads(self, F_p):
        p_mlp = p_rf = None
        if self.calibrator is not None:
            try:
                p_mlp = self.calibrator.predict_proba(F_p)
            except Exception:
                pass
        rf_probs = []
        for rf_model in (self._cal_rf, self._cal_rf2):
            if rf_model is None:
                continue
            try:
                rf_probs.append(rf_model.predict_proba(F_p))
            except Exception:
                pass
        if rf_probs:
            p_rf = np.mean(rf_probs, axis=0)
        return p_mlp, p_rf

    def _blend_proba(self, p_mlp, p_rf):
        w = self._ensemble_w_mlp
        if p_mlp is not None and p_rf is not None:
            return w * p_mlp + (1.0 - w) * p_rf
        if p_mlp is not None:
            return p_mlp
        if p_rf is not None:
            return p_rf
        raise RuntimeError("Жоден класифікатор не ініціалізований для передбачення!")

    def _proba(self, F_p):
        p_mlp, p_rf = self._proba_heads(F_p)
        return self._blend_proba(p_mlp, p_rf)

    def _predict_from_proba(self, y_prob):
        """Argmax у log-просторі з корекцією дисбалансу (навчена на val)."""
        log_p = np.log(np.clip(np.asarray(y_prob, dtype=np.float64), 1e-12, 1.0))
        if self._log_prior is not None and self._prior_alpha:
            log_p = log_p - self._prior_alpha * self._log_prior
        if self._class_bias is not None:
            log_p = log_p + self._class_bias
        return np.argmax(log_p, axis=1)

    def _display_proba(self, probs):
        """Ймовірності для UI (м’яке згладжування)."""
        if probs.ndim == 1:
            return _temp_scale(probs, T=self.temperature, for_display=True)
        return np.vstack([
            _temp_scale(p, T=self.temperature, for_display=True) for p in probs
        ])

    # ── оцінка ────────────────────────────────
    def evaluate(self, X_test, y_test, callback=None, **kwargs):
        if not self.is_trained:
            raise RuntimeError("Модель не навчена!")
        if callback: callback("📥 Витягування ознак (test)...", 20)
        F    = self.extract_features(X_test)
        F_sc = self.scaler.transform(F)
        F_p  = self.pca.transform(F_sc)

        if callback: callback("🔮 Генерація передбачень (ансамбль)...", 50)
        y_prob_raw = self._proba(F_p)
        y_pred = self._predict_from_proba(y_prob_raw)
        y_prob = self._display_proba(y_prob_raw)

        if callback: callback("📊 Обчислення метрик...", 80)
        acc       = accuracy_score(y_test, y_pred)
        cm        = confusion_matrix(y_test, y_pred)
        cls_names = [IDX_TO_LABEL[i] for i in range(NUM_CLASSES)]
        report    = classification_report(
            y_test, y_pred, target_names=cls_names,
            output_dict=True, zero_division=0
        )
        auc = None
        try:
            auc = roc_auc_score(y_test, y_prob,
                                multi_class='ovr', average='weighted')
        except Exception:
            pass

        if callback: callback("✅ Оцінка завершена!", 100)
        return {
            'accuracy':              acc,
            'f1_macro':              f1_score(y_test,y_pred,average='macro',zero_division=0),
            'f1_weighted':           f1_score(y_test,y_pred,average='weighted',zero_division=0),
            'precision':             precision_score(y_test,y_pred,average='weighted',zero_division=0),
            'recall':                recall_score(y_test,y_pred,average='weighted',zero_division=0),
            'auc':                   auc,
            'confusion_matrix':      cm,
            'classification_report': report,
            'y_pred': y_pred, 'y_true': y_test,
            'y_prob': y_prob, 'class_names': cls_names,
        }

    # ── передбачення одного зображення ────────
    def predict_image(self, img_array):
        if not self.is_trained:
            raise RuntimeError("Модель не навчена!")
        img  = _to_rgb(img_array)
        f    = self.feature_extractor.extract(img).reshape(1,-1)
        fsc  = self.scaler.transform(f)
        fp   = self.pca.transform(fsc)
        probs_raw = self._proba(fp)[0]
        pred  = int(self._predict_from_proba(probs_raw.reshape(1, -1))[0])
        probs = self._display_proba(probs_raw)
        return {
            'predicted_class': pred,
            'predicted_label': IDX_TO_LABEL[pred],
            'probabilities':   probs,
            'confidence':      float(probs[pred]),
        }

    # ── збереження / завантаження ──────────────
    def save(self, path):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        joblib.dump({
            'classifier':        self.classifier,
            'calibrator':        self.calibrator,
            '_cal_rf':           self._cal_rf,
            'scaler':            self.scaler,
            'pca':               self.pca,
            'feature_extractor': self.feature_extractor,
            'image_size':        self.image_size,
            'num_classes':       self.num_classes,
            'model_type':        self.model_type,
            'history':           self.history,
            'best_val_acc':      self.best_val_acc,
            'training_time':     self.training_time,
            'norm_mean':         self.norm_mean,
            'norm_std':          self.norm_std,
            'temperature':       self.temperature,
            '_prior_alpha':      self._prior_alpha,
            '_log_prior':        self._log_prior,
            '_class_bias':       self._class_bias,
            '_ensemble_w_mlp':   self._ensemble_w_mlp,
            '_cal_rf2':          self._cal_rf2,
        }, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        m = cls(image_size=d['image_size'],
                num_classes=d['num_classes'],
                model_type=d['model_type'])
        m.classifier        = d['classifier']
        m.calibrator        = d.get('calibrator', d['classifier'])
        m._cal_rf           = d.get('_cal_rf')
        m.scaler            = d['scaler']
        m.pca               = d['pca']
        m.feature_extractor = d['feature_extractor']
        m.history           = d['history']
        m.best_val_acc      = d['best_val_acc']
        m.training_time     = d['training_time']
        m.norm_mean         = d.get('norm_mean')
        m.norm_std          = d.get('norm_std')
        m.temperature       = d.get('temperature', 1.2)
        m._prior_alpha      = d.get('_prior_alpha', 0.0)
        m._log_prior        = d.get('_log_prior')
        m._class_bias       = d.get('_class_bias')
        m._ensemble_w_mlp   = d.get('_ensemble_w_mlp', 0.35)
        m._cal_rf2          = d.get('_cal_rf2')
        m.is_trained        = True
        return m


# ──────────────────────────────────────────────
#  Feature Extractor  (~580 ознак)
# ──────────────────────────────────────────────
class MultiScaleFeatureExtractor:
    """
    Блоки:
      RGB hist  16×3 = 48
      HSV hist  16×3 = 48
      LAB hist  16×3 = 48
      Stats     8×6  = 48
      GLCM      10×4 = 40
      LBP r=1   18
      LBP r=2   18
      Gradient s=1  13
      Gradient s=2  13
      FFT       16
      Grid 4×4  48
      Grid 8×8  64
      ABCD      20
      Local     14
      ─────────────
      Разом   ~556
    """

    def __init__(self, image_size=64):
        self.image_size = image_size

    def extract(self, img):
        img = _to_rgb(img)
        f = []
        f.extend(self._rgb_hist(img))
        f.extend(self._hsv_hist(img))
        f.extend(self._lab_hist(img))
        f.extend(self._stats(img))
        f.extend(self._glcm(img))
        f.extend(self._lbp(img, r=1))
        f.extend(self._lbp(img, r=2))
        f.extend(self._gradient(img, scale=1))
        f.extend(self._gradient(img, scale=2))
        f.extend(self._fft(img))
        f.extend(self._grid(img, g=4))
        f.extend(self._grid(img, g=8))
        f.extend(self._abcd(img))
        f.extend(self._local(img))
        return np.array(f, dtype=np.float32)

    # ── A: RGB гістограми (48) ─────────────────
    def _rgb_hist(self, img, b=16):
        f = []
        for c in range(3):
            h,_ = np.histogram(img[:,:,c], bins=b, range=(0,1))
            f.extend(h/(h.sum()+1e-7))
        return f

    # ── B: HSV гістограми (48) ─────────────────
    def _hsv_hist(self, img, b=16):
        hc,sc,vc = self._to_hsv(img)
        f = []
        for ch in [hc,sc,vc]:
            h,_ = np.histogram(ch, bins=b, range=(0,1))
            f.extend(h/(h.sum()+1e-7))
        return f

    # ── C: LAB-подібні гістограми (48) ────────
    def _lab_hist(self, img, b=16):
        L  = 0.299*img[:,:,0]+0.587*img[:,:,1]+0.114*img[:,:,2]
        a  = np.clip((img[:,:,0]-img[:,:,1]+1)/2, 0, 1)
        bch= np.clip((img[:,:,1]-img[:,:,2]+1)/2, 0, 1)
        f  = []
        for ch in [L, a, bch]:
            h,_ = np.histogram(ch, bins=b, range=(0,1))
            f.extend(h/(h.sum()+1e-7))
        return f

    # ── D: Статистики каналів (48) ────────────
    def _stats(self, img):
        hc,sc,vc = self._to_hsv(img)
        f = []
        for ch in [img[:,:,0], img[:,:,1], img[:,:,2], hc, sc, vc]:
            x = ch.flatten()
            m = x.mean(); s = x.std()+1e-7
            f += [float(m), float(s),
                  float(np.mean(((x-m)/s)**3)),
                  float(np.mean(((x-m)/s)**4)-3),
                  float(np.percentile(x,25)),
                  float(np.percentile(x,75)),
                  float(np.percentile(x,10)),
                  float(np.percentile(x,90))]
        return f

    # ── E: GLCM текстура (40) ─────────────────
    def _glcm(self, img):
        gray = 0.299*img[:,:,0]+0.587*img[:,:,1]+0.114*img[:,:,2]
        g8   = (gray*7).astype(int).clip(0,7)
        f    = []
        for dx,dy in [(1,0),(0,1),(1,1),(1,-1)]:
            h,w = g8.shape
            # безпечний crop однакового розміру
            ady,adx = abs(dy),abs(dx)
            if ady==0 and adx==0: adx=1
            sh = h-ady if ady>0 else h
            sw = w-adx if adx>0 else w
            if sh<1 or sw<1:
                f += [0.0]*10; continue
            oy = max(dy,0); ox = max(dx,0)
            A = g8[oy:oy+sh, ox:ox+sw]
            by = max(-dy,0); bx = max(-dx,0)
            B = g8[by:by+sh, bx:bx+sw]
            mr=min(A.shape[0],B.shape[0]); mc=min(A.shape[1],B.shape[1])
            A, B = A[:mr,:mc].astype(float), B[:mr,:mc].astype(float)
            diff = A - B
            contrast    = float(np.mean(diff**2))
            homogeneity = float(np.mean(1/(1+diff**2)))
            vals = (A*8+B).flatten().astype(int)
            hist,_ = np.histogram(vals, bins=64, range=(0,64))
            hist   = hist/(hist.sum()+1e-7)
            energy  = float(np.sum(hist**2))
            entropy = float(-np.sum(hist*np.log(hist+1e-10)))
            corr    = float(np.corrcoef(A.flatten(),B.flatten())[0,1]) \
                      if A.size>1 else 0.0
            corr    = 0.0 if np.isnan(corr) else float(np.clip(corr,-1,1))
            f += [contrast, homogeneity, energy, entropy, corr,
                  float(diff.mean()), float(diff.std()),
                  float((diff==0).mean()), float(np.abs(diff).mean()),
                  float(np.abs(diff).max())]
        return f  # 10×4=40

    # ── F: LBP (18 на радіус) ─────────────────
    def _lbp(self, img, r=1):
        gray   = 0.299*img[:,:,0]+0.587*img[:,:,1]+0.114*img[:,:,2]
        h, w   = gray.shape
        angles = np.linspace(0, 2*np.pi, 8*r, endpoint=False)
        step   = max(1, self.image_size//12)
        vals   = []
        for i in range(r, h-r, step):
            for j in range(r, w-r, step):
                c = gray[i,j]; code = 0
                for k,a in enumerate(angles):
                    ri = np.clip(int(round(i+r*np.sin(a))), 0, h-1)
                    ci = np.clip(int(round(j+r*np.cos(a))), 0, w-1)
                    if gray[ri,ci] >= c:
                        code |= (1 << (k%8))
                vals.append(code & 0xFF)
        hist,_ = np.histogram(vals, bins=16, range=(0,256))
        hist   = hist/(hist.sum()+1e-7)
        v = np.array(vals, dtype=np.float32) if vals else np.zeros(1)
        return list(hist) + [float(v.mean()/255), float(v.std()/255)]  # 18

    # ── G: Градієнти (13 на масштаб) ──────────
    def _gradient(self, img, scale=1):
        gray = 0.299*img[:,:,0]+0.587*img[:,:,1]+0.114*img[:,:,2]
        if scale > 1:
            from PIL import Image as _PIL
            h2 = max(gray.shape[0]//scale, 2)
            w2 = max(gray.shape[1]//scale, 2)
            gray = np.array(
                _PIL.fromarray((gray*255).astype(np.uint8))
                    .resize((w2,h2), _PIL.BILINEAR),
                dtype=np.float32)/255.0
        h,w = gray.shape
        if h<2 or w<2:
            return [0.0]*13
        gx  = np.gradient(gray, axis=1)
        gy  = np.gradient(gray, axis=0)
        mag = np.sqrt(gx**2+gy**2)
        ang = np.arctan2(gy,gx)*180/np.pi%180
        hist,_ = np.histogram(ang, bins=9, range=(0,180), weights=mag)
        hist   = hist/(hist.sum()+1e-7)
        return list(hist)+[float(mag.mean()), float(mag.std()),
                           float(mag.max()),  float((mag>mag.mean()).mean())]  # 13

    # ── H: FFT (16) ───────────────────────────
    def _fft(self, img):
        gray = 0.299*img[:,:,0]+0.587*img[:,:,1]+0.114*img[:,:,2]
        if gray.shape[0]<4 or gray.shape[1]<4:
            return [0.0]*16
        mag  = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
        h,w  = mag.shape; cy,cx=h//2,w//2
        max_r= min(cy,cx)
        yi,xi= np.mgrid[:h,:w]
        rr   = np.sqrt((yi-cy)**2+(xi-cx)**2)
        zones= np.linspace(0,max_r,9)
        f    = []
        for i in range(8):
            mask = (rr>=zones[i])&(rr<zones[i+1])
            f.append(float(mag[mask].mean()) if mask.sum()>0 else 0.0)
        f += [float(mag[:h//2,:].mean()), float(mag[h//2:,:].mean()),
              float(mag[:,:w//2].mean()), float(mag[:,w//2:].mean()),
              float(mag.std()), float(mag.max()),
              float(mag[cy-3:cy+3,cx-3:cx+3].mean()), float(mag.mean())]
        return f  # 16

    # ── I: Сітка 4×4 або 8×8 ─────────────────
    def _grid(self, img, g=4):
        h,w = img.shape[:2]
        bh  = max(1, h//g)
        bw  = max(1, w//g)
        f   = []
        for i in range(g):
            for j in range(g):
                r0,r1 = i*bh, min((i+1)*bh, h)
                c0,c1 = j*bw, min((j+1)*bw, w)
                b = img[r0:r1, c0:c1]
                if b.size == 0:
                    f += [0.0, 0.0, 0.0]; continue
                f.append(float(b.mean()))
                f.append(float(b.std()))
                rb = float(b[:,:,0].mean()-b[:,:,2].mean()) if (b.ndim==3 and b.shape[-1]>=3) else 0.0
                f.append(rb)
        return f  # g×g×3

    # ── J: ABCD дерматоскопія (20) ────────────
    def _abcd(self, img):
        gray = 0.299*img[:,:,0]+0.587*img[:,:,1]+0.114*img[:,:,2]
        h,w  = gray.shape; f = []

        # A — Asymmetry
        l = gray[:,:w//2]; r = gray[:,w//2:][:,::-1]
        mw= min(l.shape[1],r.shape[1])
        ha= float(np.mean(np.abs(l[:,:mw]-r[:,:mw])))
        t = gray[:h//2,:]; b = gray[h//2:,:][::-1,:]
        mh= min(t.shape[0],b.shape[0])
        va= float(np.mean(np.abs(t[:mh]-b[:mh])))
        # diagonal asymmetry — тільки для квадратної частини
        sq = min(h,w)
        da= float(np.mean(np.abs(gray[:sq,:sq]-gray[:sq,:sq].T)))
        f += [ha, va, da, ha+va]

        # B — Border (edge gradient)
        if h>=2 and w>=2:
            eh = float(np.mean(np.abs(np.diff(gray, axis=0))))
            ew = float(np.mean(np.abs(np.diff(gray, axis=1))))
        else:
            eh=ew=0.0
        f += [eh, ew, eh+ew]

        # C — Color (std per channel)
        for c in range(3):
            f.append(float(img[:,:,c].std()))
            f.append(float(img[:,:,c].max()-img[:,:,c].min()))

        # D — Diameter proxy
        dark  = float((gray<0.3).mean())
        mid   = float(((gray>=0.3)&(gray<0.7)).mean())
        light = float((gray>=0.7).mean())
        f += [dark, mid, light, float(gray.mean()), float(gray.std())]
        return f  # 4+3+6+5=18 ~ 20

    # ── K: Локальні (центр vs край) (14) ──────
    def _local(self, img):
        h,w = img.shape[:2]
        r   = max(1, min(h,w)//4)
        cy,cx= h//2, w//2
        center = img[cy-r:cy+r, cx-r:cx+r]
        rows = [img[:r,:], img[h-r:,:], img[:,: r], img[:,w-r:]]
        edge = np.concatenate([x.reshape(-1,3) for x in rows if x.size>0], axis=0)

        f = []
        for region in [center.reshape(-1,3) if center.size>0 else np.zeros((1,3)), edge]:
            f.append(float(region.mean()))
            f.append(float(region.std()))
            for c in range(3):
                f.append(float(region[:,c].mean()))
        if center.size>0 and edge.size>0:
            f.append(float(center.mean()-edge.mean()))
            f.append(float(abs(center.mean()-edge.mean())))
        else:
            f += [0.0, 0.0]
        return f  # 5×2+2=12 ~ 14

    # ── HSV конвертація ───────────────────────
    def _to_hsv(self, img):
        r,g,b = img[:,:,0], img[:,:,1], img[:,:,2]
        mx = np.max(img,axis=2); mn = np.min(img,axis=2)
        v  = mx
        s  = np.where(mx>0, (mx-mn)/(mx+1e-7), 0.0)
        rc = np.where(mx!=mn,(mx-r)/(mx-mn+1e-7),0.)
        gc = np.where(mx!=mn,(mx-g)/(mx-mn+1e-7),0.)
        bc = np.where(mx!=mn,(mx-b)/(mx-mn+1e-7),0.)
        h  = np.where(r==mx, bc-gc,
             np.where(g==mx, 2.+rc-bc, 4.+gc-rc))
        h  = (h/6.)%1.
        return h, s, v
