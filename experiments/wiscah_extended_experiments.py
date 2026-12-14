# -*- coding: utf-8 -*-
"""Extended Q1 experiments for WISCA-H.

This module is intentionally imported *after* the original dataset script has
finished its baseline pipeline. It reuses the already-loaded dataset, spatial
split, model, explainers and baseline WISCA-H results, and adds seven experiment groups:

1. Robustness across five training seeds (baseline architecture).
2. Robustness across additional 2D neural architectures.
3. Development-selected sample weighting mechanisms.
4. Spectral-aware class prototypes that preserve the band dimension.
5. Failure-focused evaluation including misclassified test samples.
6. Normalization sensitivity: original WISCA scaling, signed min-max, and max-absolute scaling.
7. Class-specificity/centre-bias diagnostic.

The original outputs are left untouched. New files are written below
``<dataset output>/extended_experiments``.

All experiments are resumable. Environment variables can be used to reduce or
expand expensive runs without editing the scripts:

- WISCA_RUN_EXTENDED_EXPERIMENTS=0/1 (default 1)
- WISCA_TRAINING_SEEDS=42,43,44,45,46
- WISCA_ARCHITECTURES=baseline,shallow,residual
- WISCA_EXT_REFERENCE_SAMPLES=100
- WISCA_EXT_EVALUATION_SAMPLES=100
- WISCA_FAILURE_SAMPLES=100
- WISCA_REUSE_EXTENDED_MODELS=0/1 (default 1)
- WISCA_REUSE_EXTENDED_XAI=0/1 (default 1)

The robustness experiments deliberately avoid a full factorial design. Seeds are
varied for the baseline architecture, while architecture is varied at the base
seed. This controls computational cost while answering the two robustness
questions independently.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tensorflow import keras
from tensorflow.keras import layers
from tqdm.auto import tqdm


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {'0', 'false', 'no', 'off'}


def _env_int_list(name: str, default: Sequence[int]) -> list[int]:
    value = os.environ.get(name)
    if not value:
        return [int(item) for item in default]
    return [int(item.strip()) for item in value.split(',') if item.strip()]


def _env_str_list(name: str, default: Sequence[str]) -> list[str]:
    value = os.environ.get(name)
    if not value:
        return [str(item) for item in default]
    return [item.strip() for item in value.split(',') if item.strip()]


def _safe_spearman(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first).ravel()
    second = np.asarray(second).ravel()
    corr = spearmanr(first, second).correlation
    if np.isnan(corr):
        return 1.0 if np.allclose(first, second) else 0.0
    return float(corr)


def _top_fraction_jaccard(first: np.ndarray, second: np.ndarray, fraction: float = 0.10) -> float:
    first = np.asarray(first).ravel()
    second = np.asarray(second).ravel()
    count = max(1, int(np.ceil(fraction * len(first))))
    first_idx = set(np.argpartition(first, -count)[-count:].tolist())
    second_idx = set(np.argpartition(second, -count)[-count:].tolist())
    union = first_idx | second_idx
    return len(first_idx & second_idx) / len(union) if union else 1.0



def _wisca_original_scale(values: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    """Scaling implemented by the original ConsensusWISCA.py.

    Min-max scaling is fitted to abs(values), after which the original sign is
    restored. This is the primary normalization used by WISCA-H.
    """
    values = np.asarray(values, dtype=np.float32)
    signs = np.sign(values)
    absolute = np.abs(values)
    minimum = float(np.min(absolute))
    maximum = float(np.max(absolute))
    if maximum - minimum < epsilon:
        return np.zeros_like(values, dtype=np.float32)
    scaled = (absolute - minimum) / (maximum - minimum)
    return (scaled * signs).astype(np.float32)

def _signed_minmax_scale(values: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    """Signed min-max control used in the normalization-sensitivity analysis.

    This mapping preserves sign but does not preserve the absolute ranking of
    negative attributions. It is included only as a methodological control.
    """
    values = np.asarray(values, dtype=np.float32)
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if maximum - minimum < epsilon:
        return np.zeros_like(values, dtype=np.float32)
    scaled = (values - minimum) / (maximum - minimum)
    return (scaled * np.sign(values)).astype(np.float32)


def _maxabs_scale(values: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    """Scale one attribution map to [-1, 1] without changing |A| ranking."""
    values = np.asarray(values, dtype=np.float32)
    denominator = float(np.max(np.abs(values)))
    if denominator < epsilon:
        return np.zeros_like(values, dtype=np.float32)
    return (values / denominator).astype(np.float32)


def _normalize_stack(
    method_maps: Mapping[str, np.ndarray],
    mode: str = 'wisca_original',
) -> Dict[str, np.ndarray]:
    if mode == 'wisca_original':
        scale = _wisca_original_scale
    elif mode == 'signed_minmax':
        scale = _signed_minmax_scale
    elif mode == 'maxabs':
        scale = _maxabs_scale
    else:
        raise ValueError(f'Unknown normalization mode: {mode}')
    normalized: Dict[str, np.ndarray] = {}
    for name, values in method_maps.items():
        values = np.asarray(values, dtype=np.float32)
        out = np.empty_like(values)
        for index in range(len(values)):
            out[index] = scale(values[index])
        normalized[name] = out
    return normalized


def _bootstrap_mean_ci(values: np.ndarray, repetitions: int = 5000, seed: int = 42) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    means = np.empty(repetitions, dtype=float)
    for index in range(repetitions):
        sample = rng.choice(values, size=len(values), replace=True)
        means[index] = sample.mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _select_balanced(labels: np.ndarray, eligible_indices: np.ndarray, requested: int, n_classes: int, seed: int) -> np.ndarray:
    labels = np.asarray(labels)
    eligible_indices = np.asarray(eligible_indices, dtype=np.int64)
    rng = np.random.default_rng(seed)
    by_class = {
        class_id: eligible_indices[labels[eligible_indices] == class_id]
        for class_id in range(n_classes)
    }
    by_class = {key: value for key, value in by_class.items() if len(value)}
    target = min(int(requested), sum(len(value) for value in by_class.values()))
    allocation = {key: 0 for key in by_class}
    remaining = target
    while remaining > 0:
        candidates = [key for key, values in by_class.items() if allocation[key] < len(values)]
        if not candidates:
            break
        minimum = min(allocation[key] for key in candidates)
        least = [key for key in candidates if allocation[key] == minimum]
        for key in rng.permutation(least):
            if remaining == 0:
                break
            if allocation[key] < len(by_class[key]):
                allocation[key] += 1
                remaining -= 1
    selected: list[int] = []
    for class_id, count in allocation.items():
        if count:
            selected.extend(rng.choice(by_class[class_id], size=count, replace=False).tolist())
    return np.asarray(selected, dtype=np.int64)


def _predictive_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
    predictions = np.argmax(probabilities, axis=1)
    n_classes = probabilities.shape[1]
    valid_auc_classes = [
        class_id for class_id in range(n_classes)
        if np.any(y_true == class_id) and np.any(y_true != class_id)
    ]
    auc_values = []
    auc_weights = []
    for class_id in valid_auc_classes:
        auc_values.append(roc_auc_score((y_true == class_id).astype(np.int32), probabilities[:, class_id]))
        auc_weights.append(np.sum(y_true == class_id))
    auc_macro = float(np.mean(auc_values)) if auc_values else np.nan
    auc_weighted = float(np.average(auc_values, weights=auc_weights)) if auc_values else np.nan
    rows = [
        ('Accuracy', accuracy_score(y_true, predictions)),
        ('ROC AUC macro', auc_macro),
        ('ROC AUC weighted', auc_weighted),
        ('Macro F1-score', f1_score(y_true, predictions, average='macro', zero_division=0)),
        ('Weighted F1-score', f1_score(y_true, predictions, average='weighted', zero_division=0)),
        ('Macro precision', precision_score(y_true, predictions, average='macro', zero_division=0)),
        ('Weighted precision', precision_score(y_true, predictions, average='weighted', zero_division=0)),
        ('Macro recall', recall_score(y_true, predictions, average='macro', zero_division=0)),
        ('Weighted recall', recall_score(y_true, predictions, average='weighted', zero_division=0)),
    ]
    return pd.DataFrame(rows, columns=['Metric', 'Value'])


# ---------------------------------------------------------------------------
# Alternative neural architectures
# ---------------------------------------------------------------------------


def _compile_model(model: keras.Model, learning_rate: float) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


def build_shallow_cnn(patch_size: int, n_bands: int, n_classes: int, learning_rate: float, name: str) -> keras.Model:
    inputs = keras.Input((patch_size, patch_size, n_bands), name='hyperspectral_patch')
    x = layers.Conv2D(32, 3, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.20)(x)
    x = layers.Conv2D(64, 3, padding='same', use_bias=False, name='last_conv')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.35)(x)
    logits = layers.Dense(n_classes, name='logits')(x)
    probabilities = layers.Activation('softmax', name='probabilities')(logits)
    return _compile_model(keras.Model(inputs, probabilities, name=name), learning_rate)


def _residual_block(x, filters: int, projection: bool = False):
    shortcut = x
    x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if projection or int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv2D(filters, 1, padding='same', use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([x, shortcut])
    return layers.Activation('relu')(x)


def build_residual_cnn(patch_size: int, n_bands: int, n_classes: int, learning_rate: float, name: str) -> keras.Model:
    inputs = keras.Input((patch_size, patch_size, n_bands), name='hyperspectral_patch')
    x = layers.Conv2D(32, 3, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = _residual_block(x, 32)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.20)(x)
    x = _residual_block(x, 64, projection=True)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Conv2D(128, 3, padding='same', use_bias=False, name='last_conv')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.40)(x)
    logits = layers.Dense(n_classes, name='logits')(x)
    probabilities = layers.Activation('softmax', name='probabilities')(logits)
    return _compile_model(keras.Model(inputs, probabilities, name=name), learning_rate)


def _build_architecture(g: dict, architecture: str, seed: int) -> keras.Model:
    keras.utils.set_random_seed(seed)
    architecture = architecture.lower()
    if architecture == 'baseline':
        return g['build_cnn_2d'](g['PATCH_SIZE'], g['N_BANDS'], g['N_CLASSES'], g['LEARNING_RATE'])
    if architecture == 'shallow':
        return build_shallow_cnn(
            g['PATCH_SIZE'], g['N_BANDS'], g['N_CLASSES'], g['LEARNING_RATE'],
            name=f"{g['DATASET_KEY']}_ShallowCNN_seed{seed}",
        )
    if architecture == 'residual':
        return build_residual_cnn(
            g['PATCH_SIZE'], g['N_BANDS'], g['N_CLASSES'], g['LEARNING_RATE'],
            name=f"{g['DATASET_KEY']}_ResidualCNN_seed{seed}",
        )
    raise ValueError(f'Unsupported architecture: {architecture}')


# ---------------------------------------------------------------------------
# Model context and XAI extraction
# ---------------------------------------------------------------------------


def _make_non_augmented_sequence(g: dict, coordinates: np.ndarray, labels: np.ndarray):
    return g['PatchSequence'](
        g['padded_normalized_cube'], coordinates, labels, g['PATCH_SIZE'], g['BATCH_SIZE'],
        shuffle=False, augment=False,
    )


def _make_training_sequence(g: dict):
    return g['PatchSequence'](
        g['padded_normalized_cube'], g['train_coordinates'], g['y_train'], g['PATCH_SIZE'], g['BATCH_SIZE'],
        shuffle=True, augment=True,
    )


def _train_or_load_model(g: dict, architecture: str, seed: int, run_dir: Path, reuse: bool) -> tuple[keras.Model, Optional[dict]]:
    model_path = run_dir / 'best_model.keras'
    history_path = run_dir / 'training_history.csv'
    if reuse and model_path.exists():
        model = keras.models.load_model(model_path)
        history = pd.read_csv(history_path).to_dict('list') if history_path.exists() else None
        return model, history

    rerun_only = _env_bool('WISCA_RERUN_ONLY', False)
    if rerun_only:
        raise FileNotFoundError(
            f'Reuse-only mode requires the already-trained extended model: {model_path}'
        )

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    np.random.seed(seed)
    model = _build_architecture(g, architecture, seed)
    train_sequence = _make_training_sequence(g)
    validation_sequence = _make_non_augmented_sequence(g, g['validation_coordinates'], g['y_validation'])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        keras.callbacks.ModelCheckpoint(model_path, monitor='val_loss', save_best_only=True, verbose=1),
    ]
    result = model.fit(
        train_sequence,
        validation_data=validation_sequence,
        epochs=g['MAX_EPOCHS'],
        class_weight=g['class_weights'],
        callbacks=callbacks,
        verbose=1,
    )
    history = result.history
    pd.DataFrame(history).to_csv(history_path, index_label='epoch_index')
    model = keras.models.load_model(model_path)

    epochs = np.arange(1, len(history['loss']) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history['loss'], label='Training')
    axes[0].plot(epochs, history['val_loss'], label='Validation')
    axes[0].set(title='Loss', xlabel='Epoch', ylabel='Loss')
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, history['accuracy'], label='Training')
    axes[1].plot(epochs, history['val_accuracy'], label='Validation')
    axes[1].set(title='Accuracy', xlabel='Epoch', ylabel='Accuracy')
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(run_dir / 'learning_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    return model, history


@contextmanager
def _temporary_model_context(g: dict, model: keras.Model):
    keys = ['model', 'logit_model', 'gradcam_model', 'shap_explainer']
    original = {key: g.get(key) for key in keys}
    try:
        g['model'] = model
        g['logit_model'] = keras.Model(model.inputs, model.get_layer('logits').output, name='extended_logit_model')
        g['gradcam_model'] = keras.Model(
            model.inputs,
            [model.get_layer('last_conv').output, model.get_layer('logits').output],
            name='extended_gradcam_model',
        )
        background_rng = np.random.default_rng(g['SEED'])
        background_indices = background_rng.choice(
            len(g['train_coordinates']),
            size=min(g['SHAP_BACKGROUND_SIZE'], len(g['train_coordinates'])),
            replace=False,
        )
        background = g['extract_patches'](
            g['padded_normalized_cube'], g['train_coordinates'][background_indices], g['PATCH_SIZE'],
        )
        g['shap_explainer'] = g['shap'].GradientExplainer(g['logit_model'], background)
        yield
    finally:
        for key, value in original.items():
            if value is None and key in g:
                del g[key]
            else:
                g[key] = value


def _compute_local_signed_maps(g: dict, patches: np.ndarray, predicted_classes: np.ndarray, seed_offset: int, cache_path: Optional[Path] = None, reuse: bool = True, sample_ids: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    if sample_ids is None:
        sample_ids = np.arange(len(patches), dtype=np.int64)
    sample_ids = np.asarray(sample_ids).astype(str)
    if cache_path is not None and reuse and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if np.array_equal(cached['sample_ids'].astype(str), sample_ids.astype(str)):
            return {
                'Saliency': cached['saliency'].astype(np.float32),
                'SmoothGrad': cached['smoothgrad'].astype(np.float32),
                'Integrated Gradients': cached['integrated_gradients'].astype(np.float32),
                'SHAP': cached['shap'].astype(np.float32),
                'Grad-CAM': cached['gradcam'].astype(np.float32),
                'LIME': cached['lime'].astype(np.float32),
            }

    n = len(patches)
    h = g['PATCH_SIZE']
    maps = {
        'Saliency': np.empty((n, h, h), dtype=np.float32),
        'SmoothGrad': np.empty((n, h, h), dtype=np.float32),
        'Integrated Gradients': np.empty((n, h, h), dtype=np.float32),
        'SHAP': np.empty((n, h, h), dtype=np.float32),
        'Grad-CAM': np.empty((n, h, h), dtype=np.float32),
        'LIME': np.empty((n, h, h), dtype=np.float32),
    }

    for index in tqdm(range(n), desc='Extended XAI: gradients/Grad-CAM/LIME', leave=False):
        image = patches[index]
        target = int(predicted_classes[index])
        rng = np.random.default_rng(seed_offset + index)
        saliency = g['compute_saliency'](image, target)
        smoothgrad = g['compute_smoothgrad'](
            image, target, g['SMOOTHGRAD_SAMPLES'], g['SMOOTHGRAD_NOISE_STD'], rng,
        )
        integrated = g['compute_integrated_gradients'](
            image, target, g['INTEGRATED_GRADIENTS_STEPS'],
        )
        maps['Saliency'][index] = np.sum(saliency, axis=-1)
        maps['SmoothGrad'][index] = np.sum(smoothgrad, axis=-1)
        maps['Integrated Gradients'][index] = np.sum(integrated, axis=-1)
        maps['Grad-CAM'][index] = g['compute_gradcam'](image, target)
        maps['LIME'][index] = g['compute_lime'](
            image, target, g['LIME_NUM_SAMPLES'], random_seed=seed_offset + index,
        )

    shap_chunks = []
    for start in tqdm(range(0, n, g['SHAP_BATCH_SIZE']), desc='Extended XAI: SHAP', leave=False):
        end = min(start + g['SHAP_BATCH_SIZE'], n)
        values = g['shap_explainer'].shap_values(patches[start:end])
        selected = g['select_target_shap_values'](values, predicted_classes[start:end], g['N_CLASSES'])
        shap_chunks.append(np.sum(selected, axis=-1).astype(np.float32))
    maps['SHAP'] = np.concatenate(shap_chunks, axis=0) if shap_chunks else maps['SHAP']

    if cache_path is not None:
        np.savez_compressed(
            cache_path,
            sample_ids=sample_ids,
            saliency=maps['Saliency'],
            smoothgrad=maps['SmoothGrad'],
            integrated_gradients=maps['Integrated Gradients'],
            shap=maps['SHAP'],
            gradcam=maps['Grad-CAM'],
            lime=maps['LIME'],
        )
    return maps


# ---------------------------------------------------------------------------
# Weighting mechanisms
# ---------------------------------------------------------------------------


def _confidence_margin(probabilities: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    sample_indices = np.arange(len(probabilities))
    top = probabilities[sample_indices, predictions]
    alternatives = probabilities.copy()
    alternatives[sample_indices, predictions] = -np.inf
    second = np.max(alternatives, axis=1)
    return np.clip(top - second, 0.0, 1.0).astype(np.float32)


def _predictive_certainty(probabilities: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), epsilon, 1.0)
    entropy = -np.sum(probabilities * np.log(probabilities), axis=1)
    maximum = math.log(probabilities.shape[1]) if probabilities.shape[1] > 1 else 1.0
    certainty = 1.0 - entropy / max(maximum, epsilon)
    return np.clip(certainty, 0.0, 1.0).astype(np.float32)


def _explainer_agreement(normalized_maps: Mapping[str, np.ndarray]) -> np.ndarray:
    names = list(normalized_maps)
    n = len(next(iter(normalized_maps.values())))
    scores = np.zeros(n, dtype=np.float32)
    pairs = list(itertools.combinations(names, 2))
    for index in range(n):
        values = []
        for first, second in pairs:
            corr = _safe_spearman(normalized_maps[first][index], normalized_maps[second][index])
            values.append((corr + 1.0) / 2.0)
        scores[index] = float(np.mean(values)) if values else 1.0
    return np.clip(scores, 0.0, 1.0)


def _prototype_similarity(local_maps: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    local_maps = np.asarray(local_maps, dtype=np.float32)
    predictions = np.asarray(predictions, dtype=np.int64)
    scores = np.full(len(local_maps), 0.5, dtype=np.float32)
    for class_id in np.unique(predictions):
        indices = np.flatnonzero(predictions == class_id)
        if len(indices) < 2:
            continue
        class_sum = np.sum(local_maps[indices], axis=0)
        for index in indices:
            leave_one_out = (class_sum - local_maps[index]) / float(len(indices) - 1)
            corr = _safe_spearman(local_maps[index], leave_one_out)
            scores[index] = (corr + 1.0) / 2.0
    return np.clip(scores, 0.0, 1.0)


def _weight_candidates(method_maps: Mapping[str, np.ndarray], probabilities: np.ndarray, predictions: np.ndarray, epsilon: float = 1e-6, normalization_mode: str = 'wisca_original'):
    normalized = _normalize_stack(method_maps, mode=normalization_mode)
    local_mean = np.mean(np.stack([normalized[name] for name in normalized], axis=0), axis=0).astype(np.float32)
    margin = _confidence_margin(probabilities, predictions)
    certainty = _predictive_certainty(probabilities)
    agreement = _explainer_agreement(normalized)
    similarity = _prototype_similarity(local_mean, predictions)
    hybrid = np.power(
        np.maximum(margin, epsilon)
        * np.maximum(certainty, epsilon)
        * np.maximum(agreement, epsilon)
        * np.maximum(similarity, epsilon),
        0.25,
    ).astype(np.float32)
    candidates = {
        'uniform': np.ones(len(predictions), dtype=np.float32),
        'confidence_margin': margin,
        'predictive_certainty': certainty,
        'explainer_agreement': agreement,
        'prototype_similarity': similarity,
        'hybrid': hybrid,
    }
    return local_mean, normalized, candidates


def _aggregate_class_maps(local_maps: np.ndarray, predictions: np.ndarray, weights: np.ndarray, n_classes: int, epsilon: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    map_shape = local_maps.shape[1:]
    class_maps = np.full((n_classes,) + map_shape, np.nan, dtype=np.float32)
    counts = np.zeros(n_classes, dtype=np.int32)
    for class_id in np.unique(predictions):
        class_id = int(class_id)
        indices = np.flatnonzero(predictions == class_id)
        class_weights = np.maximum(np.asarray(weights[indices], dtype=np.float32), epsilon)
        weight_sum = float(np.sum(class_weights))
        class_maps[class_id] = np.tensordot(class_weights, local_maps[indices], axes=(0, 0)) / max(weight_sum, epsilon)
        counts[class_id] = len(indices)
    return class_maps.astype(np.float32), counts


def _deleted_batch(patch: np.ndarray, importance: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    importance = np.asarray(importance)
    order = np.argsort(importance.ravel())[::-1]
    batch = np.repeat(patch[None, ...], len(fractions), axis=0)
    for idx, fraction in enumerate(fractions):
        count = max(1, int(np.ceil(float(fraction) * importance.size)))
        rows, columns = np.unravel_index(order[:count], importance.shape)
        batch[idx, rows, columns, :] = 0.0
    return batch


def _random_aopc(model: keras.Model, patches: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray, fractions: np.ndarray, repeats: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    output = np.zeros(len(patches), dtype=np.float32)
    n_spatial = patches.shape[1] * patches.shape[2]
    for sample_index in range(len(patches)):
        target = int(predictions[sample_index])
        original = float(probabilities[sample_index, target])
        repeat_values = []
        for _ in range(repeats):
            order = rng.permutation(n_spatial)
            batch = np.repeat(patches[sample_index][None, ...], len(fractions), axis=0)
            for fi, fraction in enumerate(fractions):
                count = max(1, int(np.ceil(float(fraction) * n_spatial)))
                rows, cols = np.unravel_index(order[:count], patches.shape[1:3])
                batch[fi, rows, cols, :] = 0.0
            perturbed = model.predict(batch, verbose=0)[:, target]
            repeat_values.append(float(np.mean(original - perturbed)))
        output[sample_index] = float(np.mean(repeat_values))
    return output


def _evaluate_maps(model: keras.Model, patches: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray, maps_by_method: Mapping[str, np.ndarray], fractions: np.ndarray, random_repeats: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    random_aopc = _random_aopc(model, patches, predictions, probabilities, fractions, random_repeats, seed)
    rows = []
    for method_name, maps in maps_by_method.items():
        for index in tqdm(range(len(patches)), desc=f'Deletion: {method_name}', leave=False):
            target = int(predictions[index])
            original = float(probabilities[index, target])
            batch = _deleted_batch(patches[index], np.abs(maps[index]), fractions)
            perturbed = model.predict(batch, verbose=0)[:, target]
            aopc = float(np.mean(original - perturbed))
            rows.append({
                'sample_index': index,
                'method': method_name,
                'aopc': aopc,
                'random_aopc': float(random_aopc[index]),
                'random_adjusted_aopc': aopc - float(random_aopc[index]),
                'predicted_class': target,
                'predicted_probability': original,
            })
    by_sample = pd.DataFrame(rows)
    summary_rows = []
    for method_name, group in by_sample.groupby('method'):
        low, high = _bootstrap_mean_ci(group['random_adjusted_aopc'].to_numpy(), seed=seed)
        summary_rows.append({
            'method': method_name,
            'n_samples': len(group),
            'aopc_mean': float(group['aopc'].mean()),
            'random_aopc_mean': float(group['random_aopc'].mean()),
            'random_adjusted_aopc_mean': float(group['random_adjusted_aopc'].mean()),
            'random_adjusted_aopc_ci95_low': low,
            'random_adjusted_aopc_ci95_high': high,
        })
    return by_sample, pd.DataFrame(summary_rows)


def _select_weighting_on_development(g: dict, model: keras.Model, local_reference: np.ndarray, reference_predictions: np.ndarray, candidate_weights: Mapping[str, np.ndarray], calibration_patches: np.ndarray, calibration_predictions: np.ndarray, calibration_probabilities: np.ndarray, output_dir: Path, seed: int) -> tuple[str, Dict[str, np.ndarray], pd.DataFrame]:
    class_maps: Dict[str, np.ndarray] = {}
    for name, weights in candidate_weights.items():
        class_maps[name], _ = _aggregate_class_maps(local_reference, reference_predictions, weights, g['N_CLASSES'])

    valid = np.asarray([
        np.isfinite(class_maps['uniform'][int(class_id)]).all()
        for class_id in calibration_predictions
    ], dtype=bool)
    calibration_patches = calibration_patches[valid]
    calibration_predictions = calibration_predictions[valid]
    calibration_probabilities = calibration_probabilities[valid]

    if len(calibration_patches) == 0:
        selected = 'confidence_margin'
        empty = pd.DataFrame(columns=['weighting', 'n_samples', 'aopc_mean', 'random_aopc_mean', 'random_adjusted_aopc_mean'])
        return selected, class_maps, empty

    random_aopc = _random_aopc(
        model, calibration_patches, calibration_predictions, calibration_probabilities,
        g['DELETION_FRACTIONS'], g['RANDOM_BASELINE_REPEATS'], seed + 900_000,
    )
    records = []
    for name, maps in class_maps.items():
        aopcs = []
        for index in range(len(calibration_patches)):
            target = int(calibration_predictions[index])
            original = float(calibration_probabilities[index, target])
            batch = _deleted_batch(calibration_patches[index], np.abs(maps[target]), g['DELETION_FRACTIONS'])
            perturbed = model.predict(batch, verbose=0)[:, target]
            aopcs.append(float(np.mean(original - perturbed)))
        aopcs = np.asarray(aopcs, dtype=float)
        records.append({
            'weighting': name,
            'n_samples': len(aopcs),
            'aopc_mean': float(aopcs.mean()),
            'random_aopc_mean': float(random_aopc.mean()),
            'random_adjusted_aopc_mean': float(np.mean(aopcs - random_aopc)),
        })
    scores = pd.DataFrame(records).sort_values('random_adjusted_aopc_mean', ascending=False).reset_index(drop=True)
    scores.to_csv(output_dir / 'weighting_selection_scores.csv', index=False)
    selected = str(scores.iloc[0]['weighting'])
    with open(output_dir / 'selected_weighting.json', 'w', encoding='utf-8') as handle:
        json.dump({'selected_weighting': selected, 'selection_metric': 'validation random-adjusted AOPC'}, handle, indent=2)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(scores['weighting'], scores['random_adjusted_aopc_mean'])
    axis.set_ylabel('Validation random-adjusted AOPC')
    axis.set_xlabel('Weighting')
    axis.set_title('Development selection of sample weighting')
    axis.tick_params(axis='x', rotation=30)
    axis.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'weighting_selection_validation.png', dpi=300, bbox_inches='tight')
    plt.close()
    return selected, class_maps, scores


# ---------------------------------------------------------------------------
# Robustness experiment for one model configuration
# ---------------------------------------------------------------------------


def _reference_and_evaluation_for_model(g: dict, model: keras.Model, seed: int, n_reference: int, n_evaluation: int):
    train_sequence = _make_non_augmented_sequence(g, g['train_coordinates'], g['y_train'])
    validation_sequence = _make_non_augmented_sequence(g, g['validation_coordinates'], g['y_validation'])
    test_sequence = _make_non_augmented_sequence(g, g['test_coordinates'], g['y_test'])
    train_prob = model.predict(train_sequence, verbose=0)
    val_prob = model.predict(validation_sequence, verbose=0)
    test_prob = model.predict(test_sequence, verbose=0)
    train_pred = np.argmax(train_prob, axis=1)
    val_pred = np.argmax(val_prob, axis=1)
    test_pred = np.argmax(test_prob, axis=1)

    correct_val_all = np.flatnonzero(val_pred == g['y_validation'])
    calibration_indices = _select_balanced(
        g['y_validation'], correct_val_all, g['N_CONSENSUS_CALIBRATION_SAMPLES'],
        g['N_CLASSES'], seed + 10,
    )
    calibration_set = set(calibration_indices.tolist())
    correct_val = np.asarray(
        [idx for idx in correct_val_all if int(idx) not in calibration_set],
        dtype=np.int64,
    )
    reference_val = _select_balanced(
        g['y_validation'], correct_val, n_reference, g['N_CLASSES'], seed + 11
    )
    needed = max(0, n_reference - len(reference_val))
    reference_train = np.asarray([], dtype=np.int64)
    if needed:
        correct_train = np.flatnonzero(train_pred == g['y_train'])
        reference_train = _select_balanced(g['y_train'], correct_train, needed, g['N_CLASSES'], seed + 12)

    ref_coordinates = np.concatenate([
        g['validation_coordinates'][reference_val],
        g['train_coordinates'][reference_train],
    ], axis=0)
    ref_prob = np.concatenate([val_prob[reference_val], train_prob[reference_train]], axis=0)
    ref_pred = np.concatenate([val_pred[reference_val], train_pred[reference_train]], axis=0)
    ref_labels = np.concatenate([g['y_validation'][reference_val], g['y_train'][reference_train]], axis=0)
    ref_source = np.asarray(['validation'] * len(reference_val) + ['training'] * len(reference_train))
    ref_source_index = np.concatenate([reference_val, reference_train])
    ref_patches = g['extract_patches'](g['padded_normalized_cube'], ref_coordinates, g['PATCH_SIZE'])

    correct_test = np.flatnonzero(test_pred == g['y_test'])
    eval_idx = _select_balanced(g['y_test'], correct_test, n_evaluation, g['N_CLASSES'], seed + 13)
    eval_coordinates = g['test_coordinates'][eval_idx]
    eval_patches = g['extract_patches'](g['padded_normalized_cube'], eval_coordinates, g['PATCH_SIZE'])
    eval_prob = test_prob[eval_idx]
    eval_pred = test_pred[eval_idx]
    eval_labels = g['y_test'][eval_idx]

    if len(calibration_indices):
        cal_patches = g['extract_patches'](
            g['padded_normalized_cube'], g['validation_coordinates'][calibration_indices], g['PATCH_SIZE'],
        )
        cal_prob = val_prob[calibration_indices]
        cal_pred = val_pred[calibration_indices]
    else:
        cal_patches = np.empty((0,) + ref_patches.shape[1:], dtype=np.float32)
        cal_prob = np.empty((0, g['N_CLASSES']), dtype=np.float32)
        cal_pred = np.empty((0,), dtype=np.int64)

    return {
        'train_probabilities': train_prob,
        'validation_probabilities': val_prob,
        'test_probabilities': test_prob,
        'test_predictions': test_pred,
        'reference_coordinates': ref_coordinates,
        'reference_patches': ref_patches,
        'reference_probabilities': ref_prob,
        'reference_predictions': ref_pred,
        'reference_labels': ref_labels,
        'reference_source': ref_source,
        'reference_source_index': ref_source_index,
        'evaluation_indices': eval_idx,
        'evaluation_coordinates': eval_coordinates,
        'evaluation_patches': eval_patches,
        'evaluation_probabilities': eval_prob,
        'evaluation_predictions': eval_pred,
        'evaluation_labels': eval_labels,
        'calibration_indices': calibration_indices,
        'calibration_patches': cal_patches,
        'calibration_probabilities': cal_prob,
        'calibration_predictions': cal_pred,
    }


def _save_confusion_figure(g: dict, y_true: np.ndarray, probabilities: np.ndarray, path: Path):
    predictions = np.argmax(probabilities, axis=1)
    matrix = confusion_matrix(y_true, predictions, labels=np.arange(g['N_CLASSES']))
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(matrix, cmap='Blues')
    axis.set_title('Confusion matrix')
    axis.set_xlabel('Predicted class')
    axis.set_ylabel('True class')
    axis.set_xticks(np.arange(g['N_CLASSES']))
    axis.set_yticks(np.arange(g['N_CLASSES']))
    axis.set_xticklabels(g['MODEL_CLASS_NAMES'], rotation=45, ha='right', fontsize=7)
    axis.set_yticklabels(g['MODEL_CLASS_NAMES'], fontsize=7)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


def _run_model_configuration(g: dict, architecture: str, seed: int, run_dir: Path, model: Optional[keras.Model], n_reference: int, n_evaluation: int, reuse_models: bool, reuse_xai: bool) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    if model is None:
        model, _ = _train_or_load_model(g, architecture, seed, run_dir, reuse_models)
    data = _reference_and_evaluation_for_model(g, model, seed, n_reference, n_evaluation)

    summary_lines = []
    model.summary(print_fn=lambda line: summary_lines.append(line))
    (run_dir / 'model_summary.txt').write_text('\n'.join(summary_lines), encoding='utf-8')

    run_manifest = {
        'dataset': g['DATASET_KEY'],
        'architecture': architecture,
        'training_seed': int(seed),
        'reference_samples': int(len(data['reference_patches'])),
        'evaluation_samples': int(len(data['evaluation_patches'])),
        'calibration_samples': int(len(data['calibration_patches'])),
        'stability_repetitions_main_protocol': int(g['STABILITY_PERTURBATIONS']),
    }
    (run_dir / 'run_manifest.json').write_text(
        json.dumps(run_manifest, indent=2), encoding='utf-8'
    )

    predictive = _predictive_metrics(g['y_test'], data['test_probabilities'])
    predictive.insert(0, 'architecture', architecture)
    predictive.insert(1, 'seed', seed)
    predictive.to_csv(run_dir / 'predictive_metrics.csv', index=False)
    _save_confusion_figure(g, g['y_test'], data['test_probabilities'], run_dir / 'confusion_matrix.png')

    reference_metadata = pd.DataFrame({
        'source_partition': data['reference_source'],
        'source_index': data['reference_source_index'],
        'row': data['reference_coordinates'][:, 0],
        'column': data['reference_coordinates'][:, 1],
        'true_class': data['reference_labels'],
        'predicted_class': data['reference_predictions'],
        'predicted_probability': data['reference_probabilities'][np.arange(len(data['reference_predictions'])), data['reference_predictions']],
    })
    reference_metadata.to_csv(run_dir / 'reference_samples.csv', index=False)
    pd.DataFrame({
        'validation_index': data['calibration_indices'],
        'row': g['validation_coordinates'][data['calibration_indices'], 0] if len(data['calibration_indices']) else [],
        'column': g['validation_coordinates'][data['calibration_indices'], 1] if len(data['calibration_indices']) else [],
        'true_class': g['y_validation'][data['calibration_indices']] if len(data['calibration_indices']) else [],
        'predicted_class': data['calibration_predictions'],
    }).to_csv(run_dir / 'weighting_calibration_samples.csv', index=False)
    pd.DataFrame({
        'test_index': data['evaluation_indices'],
        'row': data['evaluation_coordinates'][:, 0],
        'column': data['evaluation_coordinates'][:, 1],
        'true_class': data['evaluation_labels'],
        'predicted_class': data['evaluation_predictions'],
        'predicted_probability': data['evaluation_probabilities'][np.arange(len(data['evaluation_predictions'])), data['evaluation_predictions']],
    }).to_csv(run_dir / 'evaluation_samples.csv', index=False)

    with _temporary_model_context(g, model):
        reference_cache_ids = np.asarray([
            f'{partition}_{int(index)}'
            for partition, index in zip(data['reference_source'], data['reference_source_index'])
        ])
        ref_maps = _compute_local_signed_maps(
            g, data['reference_patches'], data['reference_predictions'], seed * 100_000 + 10_000,
            cache_path=run_dir / 'reference_local_explanations.npz', reuse=reuse_xai,
            sample_ids=reference_cache_ids,
        )
        eval_maps = _compute_local_signed_maps(
            g, data['evaluation_patches'], data['evaluation_predictions'], seed * 100_000 + 20_000,
            cache_path=run_dir / 'evaluation_local_explanations.npz', reuse=reuse_xai,
            sample_ids=data['evaluation_indices'],
        )

        local_ref, normalized_ref, candidates = _weight_candidates(
            ref_maps, data['reference_probabilities'], data['reference_predictions'],
        )
        local_eval, _, _ = _weight_candidates(
            eval_maps, data['evaluation_probabilities'], data['evaluation_predictions'],
        )
        selected, candidate_class_maps, selection_scores = _select_weighting_on_development(
            g, model, local_ref, data['reference_predictions'], candidates,
            data['calibration_patches'], data['calibration_predictions'], data['calibration_probabilities'],
            run_dir, seed,
        )

        confidence_maps = candidate_class_maps['confidence_margin']
        uniform_maps = candidate_class_maps['uniform']
        selected_maps = candidate_class_maps[selected]
        eval_class_uniform = uniform_maps[data['evaluation_predictions']]
        eval_class_confidence = confidence_maps[data['evaluation_predictions']]
        eval_class_selected = selected_maps[data['evaluation_predictions']]
        valid = (
            np.isfinite(eval_class_uniform.reshape(len(eval_class_uniform), -1)).all(axis=1)
            & np.isfinite(eval_class_confidence.reshape(len(eval_class_confidence), -1)).all(axis=1)
            & np.isfinite(eval_class_selected.reshape(len(eval_class_selected), -1)).all(axis=1)
        )
        maps_by_method = {
            'Local Mean': local_eval[valid],
            'Class Mean': eval_class_uniform[valid],
            'WISCA-H confidence': eval_class_confidence[valid],
            f'WISCA-H selected ({selected})': eval_class_selected[valid],
        }
        by_sample, summary = _evaluate_maps(
            model,
            data['evaluation_patches'][valid],
            data['evaluation_predictions'][valid],
            data['evaluation_probabilities'][valid],
            maps_by_method,
            g['DELETION_FRACTIONS'],
            g['RANDOM_BASELINE_REPEATS'],
            seed + 600_000,
        )
        by_sample.insert(0, 'architecture', architecture)
        by_sample.insert(1, 'seed', seed)
        summary.insert(0, 'architecture', architecture)
        summary.insert(1, 'seed', seed)
        summary['selected_weighting'] = selected
        by_sample.to_csv(run_dir / 'mechanism_deletion_by_sample.csv', index=False)
        summary.to_csv(run_dir / 'mechanism_deletion_summary.csv', index=False)

        np.savez_compressed(
            run_dir / 'class_prototypes.npz',
            class_mean=uniform_maps,
            wisca_h_confidence=confidence_maps,
            wisca_h_selected=selected_maps,
            selected_weighting=np.asarray(selected),
        )
        weight_detail = pd.DataFrame({
            'sample_index': np.arange(len(data['reference_predictions'])),
            'predicted_class': data['reference_predictions'],
            **{name: values for name, values in candidates.items()},
        })
        weight_detail.to_csv(run_dir / 'reference_sample_weights.csv', index=False)

        figure, axis = plt.subplots(figsize=(8.5, 4.5))
        plot = summary.sort_values('random_adjusted_aopc_mean', ascending=False)
        axis.bar(plot['method'], plot['random_adjusted_aopc_mean'])
        axis.set_ylabel('Random-adjusted AOPC')
        axis.set_title(f'{architecture}, seed {seed}: transfer faithfulness')
        axis.tick_params(axis='x', rotation=25)
        axis.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(run_dir / 'mechanism_transfer_faithfulness.png', dpi=300, bbox_inches='tight')
        plt.close()

    return {
        'architecture': architecture,
        'seed': seed,
        'predictive_metrics': predictive,
        'mechanism_summary': summary,
        'class_prototypes': {
            'class_mean': uniform_maps,
            'wisca_h_confidence': confidence_maps,
            'wisca_h_selected': selected_maps,
        },
        'selected_weighting': selected,
        'selection_scores': selection_scores,
    }


# ---------------------------------------------------------------------------
# Main-model adaptive weighting, spectral prototypes, and failure analysis
# ---------------------------------------------------------------------------


def _run_main_weighting_experiment(g: dict, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_maps = g['reference_signed_maps']
    local_ref, normalized_ref, candidates = _weight_candidates(
        reference_maps, g['reference_probabilities'], g['reference_predictions'],
    )
    selected, candidate_class_maps, selection_scores = _select_weighting_on_development(
        g, g['model'], local_ref, g['reference_predictions'], candidates,
        g['calibration_patches'], g['calibration_predictions'],
        g['validation_probabilities'][g['calibration_indices']], output_dir, g['SEED'],
    )

    local_eval = g['wisca_h_results']['local_scaled_mean'].astype(np.float32)
    eval_predictions = g['evaluation_predictions']
    valid = np.asarray([
        np.isfinite(candidate_class_maps['uniform'][int(class_id)]).all()
        for class_id in eval_predictions
    ], dtype=bool)
    maps = {'Local Mean': local_eval[valid]}
    for name, class_maps in candidate_class_maps.items():
        label = 'Class Mean' if name == 'uniform' else f'WISCA-H {name}'
        maps[label] = class_maps[eval_predictions[valid]]
    by_sample, summary = _evaluate_maps(
        g['model'], g['evaluation_patches'][valid], eval_predictions[valid], g['evaluation_probabilities'][valid],
        maps, g['DELETION_FRACTIONS'], g['RANDOM_BASELINE_REPEATS'], g['SEED'] + 910_000,
    )
    by_sample.to_csv(output_dir / 'weighting_test_by_sample.csv', index=False)
    summary['selected_on_development'] = summary['method'].eq(
        'Class Mean' if selected == 'uniform' else f'WISCA-H {selected}'
    )
    summary.to_csv(output_dir / 'weighting_test_summary.csv', index=False)

    weights_table = pd.DataFrame({
        'sample_id': g['reference_sample_ids'],
        'predicted_class': g['reference_predictions'],
        **{name: values for name, values in candidates.items()},
    })
    weights_table.to_csv(output_dir / 'reference_sample_weight_candidates.csv', index=False)

    figure, axis = plt.subplots(figsize=(9, 5))
    ordered = summary.sort_values('random_adjusted_aopc_mean', ascending=False)
    axis.bar(ordered['method'], ordered['random_adjusted_aopc_mean'])
    axis.set_ylabel('Test random-adjusted AOPC')
    axis.set_title(f"Weighting mechanisms (selected on development: {selected})")
    axis.tick_params(axis='x', rotation=35)
    axis.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'weighting_test_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    return {
        'selected': selected,
        'candidate_class_maps': candidate_class_maps,
        'candidates': candidates,
        'local_reference': local_ref,
        'normalized_reference': normalized_ref,
        'test_summary': summary,
    }


def _run_selected_weighting_stability(g: dict, weighting_result: dict, output_dir: Path):
    """Evaluate stability of the development-selected weighting rule.

    The random seeds mirror the main mechanism-validation experiment so that
    the perturbation protocol is directly comparable. The weighting *rule* is
    fixed after development selection; it is not re-selected on perturbations.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = weighting_result['selected']
    reference_maps = g['reference_signed_maps']
    reference_probabilities = g['reference_probabilities']
    reference_predictions = g['reference_predictions']
    reference_patches = g['reference_patches']
    reference_sample_ids = g['reference_sample_ids']
    n_repetitions = int(g['STABILITY_PERTURBATIONS'])

    original_local, _, original_candidates = _weight_candidates(
        reference_maps, reference_probabilities, reference_predictions,
    )
    original_selected_maps, original_counts = _aggregate_class_maps(
        original_local, reference_predictions, original_candidates[selected], g['N_CLASSES'],
    )

    records = []
    success_records = []
    for perturbation_index in range(n_repetitions):
        successful_indices = []
        perturbed_probabilities = []
        perturbed_method_lists = {name: [] for name in g['BASE_METHODS']}

        for sample_index in tqdm(
            range(len(reference_patches)),
            desc=f'Selected-weight stability {perturbation_index + 1}/{n_repetitions}',
            leave=False,
        ):
            patch = reference_patches[sample_index]
            target = int(reference_predictions[sample_index])
            rng = np.random.default_rng(
                g['SEED'] + 600_000 + perturbation_index * 10_000 + sample_index
            )
            accepted_patch = None
            accepted_probabilities = None
            attempts = 0
            for attempt in range(g['STABILITY_MAX_ATTEMPTS']):
                attempts = attempt + 1
                candidate = patch + rng.normal(
                    0.0, g['STABILITY_NOISE_STD'], patch.shape
                ).astype(np.float32)
                candidate_probabilities = g['model'].predict(candidate[None, ...], verbose=0)[0]
                if int(np.argmax(candidate_probabilities)) == target:
                    accepted_patch = candidate
                    accepted_probabilities = candidate_probabilities.astype(np.float32)
                    break

            success_records.append({
                'perturbation_index': perturbation_index,
                'sample_id': reference_sample_ids[sample_index],
                'class_id': target,
                'accepted': accepted_patch is not None,
                'attempts': attempts,
            })
            if accepted_patch is None:
                continue

            current = g['_single_patch_signed_maps'](
                accepted_patch,
                target,
                seed=g['SEED'] + 700_000 + perturbation_index * 10_000 + sample_index,
            )
            successful_indices.append(sample_index)
            perturbed_probabilities.append(accepted_probabilities)
            for method_name in g['BASE_METHODS']:
                perturbed_method_lists[method_name].append(current[method_name])

        if not successful_indices:
            continue

        successful_indices = np.asarray(successful_indices, dtype=np.int64)
        subset_predictions = reference_predictions[successful_indices]
        original_subset = {
            name: values[successful_indices]
            for name, values in reference_maps.items()
        }
        perturbed_subset = {
            name: np.asarray(values, dtype=np.float32)
            for name, values in perturbed_method_lists.items()
        }
        original_subset_probabilities = reference_probabilities[successful_indices]
        perturbed_probabilities = np.asarray(perturbed_probabilities, dtype=np.float32)

        original_subset_local, _, original_subset_candidates = _weight_candidates(
            original_subset, original_subset_probabilities, subset_predictions,
        )
        perturbed_local, _, perturbed_candidates = _weight_candidates(
            perturbed_subset, perturbed_probabilities, subset_predictions,
        )
        original_subset_class, subset_counts = _aggregate_class_maps(
            original_subset_local,
            subset_predictions,
            original_subset_candidates[selected],
            g['N_CLASSES'],
        )
        perturbed_class, _ = _aggregate_class_maps(
            perturbed_local,
            subset_predictions,
            perturbed_candidates[selected],
            g['N_CLASSES'],
        )

        for class_id in np.unique(subset_predictions):
            class_id = int(class_id)
            if not np.isfinite(original_subset_class[class_id]).all() or not np.isfinite(perturbed_class[class_id]).all():
                continue
            records.append({
                'perturbation_index': perturbation_index,
                'class_id': class_id,
                'class_name': g['MODEL_CLASS_NAMES'][class_id],
                'weighting': selected,
                'n_reference_used': int(subset_counts[class_id]),
                'n_reference_total_class': int(original_counts[class_id]),
                'spearman': _safe_spearman(
                    np.abs(original_subset_class[class_id]), np.abs(perturbed_class[class_id])
                ),
                'top10_jaccard': _top_fraction_jaccard(
                    np.abs(original_subset_class[class_id]),
                    np.abs(perturbed_class[class_id]),
                    g['STABILITY_TOP_FRACTION'],
                ),
            })

    detailed = pd.DataFrame(records)
    success = pd.DataFrame(success_records)
    detailed.to_csv(output_dir / 'selected_weighting_stability_detailed.csv', index=False)
    success.to_csv(output_dir / 'selected_weighting_stability_success.csv', index=False)
    if detailed.empty:
        return

    by_class = detailed.groupby(['class_id', 'class_name', 'weighting'], as_index=False).agg(
        spearman=('spearman', 'mean'),
        top10_jaccard=('top10_jaccard', 'mean'),
        perturbations=('perturbation_index', 'nunique'),
        mean_reference_used=('n_reference_used', 'mean'),
    )
    by_class.to_csv(output_dir / 'selected_weighting_stability_by_class.csv', index=False)
    spearman_low, spearman_high = _bootstrap_mean_ci(
        by_class['spearman'].to_numpy(), seed=g['SEED'] + 980_001
    )
    jaccard_low, jaccard_high = _bootstrap_mean_ci(
        by_class['top10_jaccard'].to_numpy(), seed=g['SEED'] + 980_002
    )
    summary = pd.DataFrame([{
        'weighting': selected,
        'n_classes': by_class['class_id'].nunique(),
        'stability_repetitions': n_repetitions,
        'spearman_mean': float(by_class['spearman'].mean()),
        'spearman_ci95_low': spearman_low,
        'spearman_ci95_high': spearman_high,
        'top10_jaccard_mean': float(by_class['top10_jaccard'].mean()),
        'top10_jaccard_ci95_low': jaccard_low,
        'top10_jaccard_ci95_high': jaccard_high,
    }])
    summary.to_csv(output_dir / 'selected_weighting_stability_summary.csv', index=False)

    # Combine with the main Class Mean / confidence WISCA-H summary when it is
    # available, so one publication figure shows the fair stability comparison.
    main_path = Path(g['MECHANISM_DIR']) / 'mechanism_stability_summary.csv'
    plot_rows = []
    if main_path.exists():
        main = pd.read_csv(main_path)
        for _, row in main.iterrows():
            plot_rows.append({
                'method': row['method'],
                'spearman': row['spearman_mean'],
                'top10_jaccard': row['top10_jaccard_mean'],
            })
    plot_rows.append({
        'method': f'Selected ({selected})',
        'spearman': summary.iloc[0]['spearman_mean'],
        'top10_jaccard': summary.iloc[0]['top10_jaccard_mean'],
    })
    plot_table = pd.DataFrame(plot_rows)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(plot_table['method'], plot_table['spearman'])
    axes[0].set_ylabel('Spearman')
    axes[0].set_title('Class-prototype ranking stability')
    axes[1].bar(plot_table['method'], plot_table['top10_jaccard'])
    axes[1].set_ylabel('Top-10% Jaccard')
    axes[1].set_title('Class-prototype spatial consistency')
    for axis in axes:
        axis.tick_params(axis='x', rotation=25)
        axis.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'selected_weighting_stability.png', dpi=300, bbox_inches='tight')
    plt.close()


def _run_spectral_prototypes(g: dict, weighting_result: dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    voxel_method_names = ['Saliency', 'SmoothGrad', 'Integrated Gradients', 'SHAP']
    raw = g['reference_raw_attributions']
    voxel_maps = {name: raw[name].astype(np.float32) for name in voxel_method_names}
    normalized = _normalize_stack(voxel_maps)
    local_voxel = np.mean(np.stack([normalized[name] for name in voxel_method_names], axis=0), axis=0).astype(np.float32)
    predictions = g['reference_predictions']
    candidates = weighting_result['candidates']
    selected = weighting_result['selected']
    class_uniform, counts = _aggregate_class_maps(local_voxel, predictions, candidates['uniform'], g['N_CLASSES'])
    class_confidence, _ = _aggregate_class_maps(local_voxel, predictions, candidates['confidence_margin'], g['N_CLASSES'])
    class_selected, _ = _aggregate_class_maps(local_voxel, predictions, candidates[selected], g['N_CLASSES'])

    np.savez_compressed(
        output_dir / 'spectral_class_prototypes.npz',
        method_names=np.asarray(voxel_method_names),
        class_sample_counts=counts,
        class_mean_voxel=class_uniform,
        wisca_h_confidence_voxel=class_confidence,
        wisca_h_selected_voxel=class_selected,
        selected_weighting=np.asarray(selected),
    )

    band_records = []
    top_records = []
    profile = np.full((g['N_CLASSES'], g['N_BANDS']), np.nan, dtype=np.float32)
    for class_id in range(g['N_CLASSES']):
        if counts[class_id] == 0 or not np.isfinite(class_selected[class_id]).all():
            continue
        scores = np.mean(np.abs(class_selected[class_id]), axis=(0, 1)).astype(np.float64)
        total = scores.sum()
        if total > 0:
            scores = scores / total
        profile[class_id] = scores
        order = np.argsort(scores)[::-1]
        for band_index, score in enumerate(scores):
            band_records.append({
                'class_id': class_id,
                'class_name': g['MODEL_CLASS_NAMES'][class_id],
                'band_index_zero_based': band_index,
                'band_number_one_based': band_index + 1,
                'normalized_importance': float(score),
            })
        for rank, band_index in enumerate(order[:10], start=1):
            top_records.append({
                'class_id': class_id,
                'class_name': g['MODEL_CLASS_NAMES'][class_id],
                'rank': rank,
                'band_index_zero_based': int(band_index),
                'band_number_one_based': int(band_index + 1),
                'normalized_importance': float(scores[band_index]),
            })
    pd.DataFrame(band_records).to_csv(output_dir / 'spectral_band_importance_by_class.csv', index=False)
    pd.DataFrame(top_records).to_csv(output_dir / 'spectral_top10_bands_by_class.csv', index=False)

    valid_classes = np.flatnonzero(np.isfinite(profile).any(axis=1))
    if len(valid_classes):
        figure, axis = plt.subplots(figsize=(12, max(4, 0.35 * len(valid_classes) + 2)))
        image = axis.imshow(profile[valid_classes], aspect='auto', cmap='viridis')
        axis.set_xlabel('Spectral band (zero-based index)')
        axis.set_ylabel('Class')
        axis.set_yticks(np.arange(len(valid_classes)))
        axis.set_yticklabels([g['MODEL_CLASS_NAMES'][index] for index in valid_classes])
        axis.set_title(f'Spectral-aware WISCA-H prototype ({selected} weighting)')
        figure.colorbar(image, ax=axis, label='Normalized band importance')
        plt.tight_layout()
        plt.savefig(output_dir / 'spectral_band_importance_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

    note = (
        'Spectral-aware prototypes use Saliency, SmoothGrad, Integrated Gradients, and SHAP only, '
        'because those methods produce native H x W x B attributions. Grad-CAM and LIME are spatial '
        'maps and therefore are not artificially expanded across bands.'
    )
    (output_dir / 'README_spectral_prototypes.txt').write_text(note, encoding='utf-8')


def _rgb_from_patch(g: dict, patch: np.ndarray) -> np.ndarray:
    bands = [min(max(int(index), 0), patch.shape[-1] - 1) for index in g['REQUESTED_RGB_BANDS']]
    rgb = patch[..., bands].astype(np.float32)
    low = np.percentile(rgb, 2, axis=(0, 1), keepdims=True)
    high = np.percentile(rgb, 98, axis=(0, 1), keepdims=True)
    return np.clip((rgb - low) / np.maximum(high - low, 1e-6), 0.0, 1.0)


def _run_failure_focus(g: dict, weighting_result: dict, output_dir: Path, max_failure_samples: int, reuse_xai: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    test_predictions = g['test_predictions']
    test_probabilities = g['test_probabilities']
    incorrect = np.flatnonzero(test_predictions != g['y_test'])
    failure_indices = _select_balanced(
        test_predictions, incorrect, max_failure_samples, g['N_CLASSES'], g['SEED'] + 950_000,
    ) if len(incorrect) else np.asarray([], dtype=np.int64)

    correct_indices = np.asarray(g['evaluation_indices_in_test'], dtype=np.int64)
    correct_patches = g['evaluation_patches']
    correct_predictions = g['evaluation_predictions']
    correct_probabilities = g['evaluation_probabilities']
    correct_local = g['wisca_h_results']['local_scaled_mean'].astype(np.float32)

    selected = weighting_result['selected']
    class_maps = weighting_result['candidate_class_maps']
    method_prototypes = {
        'Class Mean': class_maps['uniform'],
        'WISCA-H confidence': class_maps['confidence_margin'],
        f'WISCA-H selected ({selected})': class_maps[selected],
    }

    groups = []
    if len(correct_indices):
        groups.append(('correct', correct_indices, correct_patches, correct_predictions, correct_probabilities, correct_local))

    failure_local = None
    if len(failure_indices):
        failure_coordinates = g['test_coordinates'][failure_indices]
        failure_patches = g['extract_patches'](g['padded_normalized_cube'], failure_coordinates, g['PATCH_SIZE'])
        failure_probabilities = test_probabilities[failure_indices]
        failure_predictions = test_predictions[failure_indices]
        failure_maps = _compute_local_signed_maps(
            g, failure_patches, failure_predictions, g['SEED'] + 960_000,
            cache_path=output_dir / 'misclassified_local_explanations.npz', reuse=reuse_xai,
            sample_ids=failure_indices,
        )
        failure_local, _, _ = _weight_candidates(failure_maps, failure_probabilities, failure_predictions)
        groups.append(('misclassified', failure_indices, failure_patches, failure_predictions, failure_probabilities, failure_local))

    all_records = []
    deletion_records = []
    for group_name, original_indices, patches, predictions, probabilities, local_maps in groups:
        valid = np.asarray([
            all(np.isfinite(prototypes[int(class_id)]).all() for prototypes in method_prototypes.values())
            for class_id in predictions
        ], dtype=bool)
        if not np.any(valid):
            continue
        valid_indices = original_indices[valid]
        patches_v = patches[valid]
        predictions_v = predictions[valid]
        probabilities_v = probabilities[valid]
        local_v = local_maps[valid]
        random_aopc = _random_aopc(
            g['model'], patches_v, predictions_v, probabilities_v,
            g['DELETION_FRACTIONS'], g['RANDOM_BASELINE_REPEATS'], g['SEED'] + 970_000,
        )
        for index in range(len(patches_v)):
            test_index = int(valid_indices[index])
            predicted = int(predictions_v[index])
            true_class = int(g['y_test'][test_index])
            probs = probabilities_v[index]
            margin = float(_confidence_margin(probs[None, :], np.asarray([predicted]))[0])
            record = {
                'group': group_name,
                'test_index': test_index,
                'true_class': true_class,
                'true_class_name': g['MODEL_CLASS_NAMES'][true_class],
                'predicted_class': predicted,
                'predicted_class_name': g['MODEL_CLASS_NAMES'][predicted],
                'predicted_probability': float(probs[predicted]),
                'confidence_margin': margin,
            }
            for method_name, prototypes in method_prototypes.items():
                predicted_prototype = prototypes[predicted]
                predicted_spearman = _safe_spearman(np.abs(local_v[index]), np.abs(predicted_prototype))
                predicted_jaccard = _top_fraction_jaccard(
                    np.abs(local_v[index]), np.abs(predicted_prototype), g['STABILITY_TOP_FRACTION']
                )
                record[f'{method_name}_spearman'] = predicted_spearman
                record[f'{method_name}_top10_jaccard'] = predicted_jaccard

                # For errors, also ask whether the local explanation resembles the
                # prototype of the true class more than the prototype of the
                # predicted class. This is useful for model-auditing failure cases.
                if group_name == 'misclassified' and np.isfinite(prototypes[true_class]).all():
                    true_spearman = _safe_spearman(np.abs(local_v[index]), np.abs(prototypes[true_class]))
                    true_jaccard = _top_fraction_jaccard(
                        np.abs(local_v[index]), np.abs(prototypes[true_class]), g['STABILITY_TOP_FRACTION']
                    )
                    record[f'{method_name}_true_class_spearman'] = true_spearman
                    record[f'{method_name}_true_class_top10_jaccard'] = true_jaccard
                    record[f'{method_name}_true_minus_predicted_spearman'] = true_spearman - predicted_spearman
                    record[f'{method_name}_true_minus_predicted_jaccard'] = true_jaccard - predicted_jaccard
            all_records.append(record)

            maps_for_deletion = {'Local Mean': local_v[index]}
            maps_for_deletion.update({name: prototypes[predicted] for name, prototypes in method_prototypes.items()})
            target = predicted
            original_probability = float(probs[target])
            for method_name, importance in maps_for_deletion.items():
                batch = _deleted_batch(patches_v[index], np.abs(importance), g['DELETION_FRACTIONS'])
                perturbed = g['model'].predict(batch, verbose=0)[:, target]
                aopc = float(np.mean(original_probability - perturbed))
                deletion_records.append({
                    'group': group_name,
                    'test_index': test_index,
                    'method': method_name,
                    'aopc': aopc,
                    'random_aopc': float(random_aopc[index]),
                    'random_adjusted_aopc': aopc - float(random_aopc[index]),
                })

    details = pd.DataFrame(all_records)
    deletion = pd.DataFrame(deletion_records)
    details.to_csv(output_dir / 'failure_focus_by_sample.csv', index=False)
    deletion.to_csv(output_dir / 'failure_focus_deletion_by_sample.csv', index=False)

    if not deletion.empty:
        summary = deletion.groupby(['group', 'method'], as_index=False).agg(
            n_samples=('test_index', 'nunique'),
            aopc_mean=('aopc', 'mean'),
            random_adjusted_aopc_mean=('random_adjusted_aopc', 'mean'),
        )
        summary.to_csv(output_dir / 'failure_focus_summary.csv', index=False)
        pivot = summary.pivot(index='method', columns='group', values='random_adjusted_aopc_mean')
        axis = pivot.plot(kind='bar', figsize=(9, 5))
        axis.set_ylabel('Random-adjusted AOPC')
        axis.set_xlabel('')
        axis.set_title('Faithfulness on correct vs misclassified samples')
        axis.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'failure_focus_aopc.png', dpi=300, bbox_inches='tight')
        plt.close()

    if not details.empty:
        similarity_rows = []
        for group_name, group in details.groupby('group'):
            for method_name in method_prototypes:
                similarity_rows.append({
                    'group': group_name,
                    'method': method_name,
                    'spearman_mean': float(group[f'{method_name}_spearman'].mean()),
                    'top10_jaccard_mean': float(group[f'{method_name}_top10_jaccard'].mean()),
                })
        similarity = pd.DataFrame(similarity_rows)
        similarity.to_csv(output_dir / 'failure_focus_similarity_summary.csv', index=False)
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for axis, metric, ylabel in [
            (axes[0], 'spearman_mean', 'Spearman'),
            (axes[1], 'top10_jaccard_mean', 'Top-10% Jaccard'),
        ]:
            pivot = similarity.pivot(index='method', columns='group', values=metric)
            pivot.plot(kind='bar', ax=axis)
            axis.set_ylabel(ylabel)
            axis.set_xlabel('')
            axis.grid(axis='y', alpha=0.3)
            axis.tick_params(axis='x', rotation=25)
        axes[0].set_title('Local/prototype similarity')
        axes[1].set_title('Top-region overlap')
        axes[1].legend().remove()
        plt.tight_layout()
        plt.savefig(output_dir / 'failure_focus_similarity.png', dpi=300, bbox_inches='tight')
        plt.close()

    # Qualitative high-confidence failure cases.
    if len(failure_indices) and failure_local is not None:
        failure_confidence = test_probabilities[failure_indices, test_predictions[failure_indices]]
        order = np.argsort(failure_confidence)[::-1][:min(3, len(failure_indices))]
        figure, axes = plt.subplots(len(order), 3, figsize=(9, 3 * len(order)))
        axes = np.atleast_2d(axes)
        selected_prototypes = class_maps[selected]
        for row, local_index in enumerate(order):
            test_index = int(failure_indices[local_index])
            patch = g['extract_patches'](
                g['padded_original_cube'], g['test_coordinates'][[test_index]], g['PATCH_SIZE'],
            )[0]
            pred = int(test_predictions[test_index])
            true = int(g['y_test'][test_index])
            axes[row, 0].imshow(_rgb_from_patch(g, patch))
            axes[row, 0].set_title(
                f"True: {g['MODEL_CLASS_NAMES'][true]}\nPred: {g['MODEL_CLASS_NAMES'][pred]} ({failure_confidence[local_index]:.3f})",
                fontsize=8,
            )
            axes[row, 1].imshow(np.abs(failure_local[local_index]), cmap='magma')
            axes[row, 1].set_title('Local Mean', fontsize=9)
            axes[row, 2].imshow(np.abs(selected_prototypes[pred]), cmap='magma')
            axes[row, 2].set_title(f'Class prototype ({selected})', fontsize=9)
            for col in range(3):
                axes[row, col].axis('off')
        plt.tight_layout()
        plt.savefig(output_dir / 'failure_case_examples.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Additional paper-oriented failure figure. Keep the original three-
        # column image above for backward compatibility, and add the true-class
        # prototype so a failure can be inspected against both alternatives.
        figure, axes = plt.subplots(len(order), 4, figsize=(12, 3 * len(order)))
        axes = np.atleast_2d(axes)
        for row, local_index in enumerate(order):
            test_index = int(failure_indices[local_index])
            patch = g['extract_patches'](
                g['padded_original_cube'], g['test_coordinates'][[test_index]], g['PATCH_SIZE'],
            )[0]
            pred = int(test_predictions[test_index])
            true = int(g['y_test'][test_index])

            axes[row, 0].imshow(_rgb_from_patch(g, patch))
            axes[row, 0].set_title(
                f"True: {g['MODEL_CLASS_NAMES'][true]}\nPred: {g['MODEL_CLASS_NAMES'][pred]} ({failure_confidence[local_index]:.3f})",
                fontsize=8,
            )
            axes[row, 1].imshow(np.abs(failure_local[local_index]), cmap='magma')
            axes[row, 1].set_title('Local Mean', fontsize=9)

            pred_map = selected_prototypes[pred]
            if np.isfinite(pred_map).all():
                axes[row, 2].imshow(np.abs(pred_map), cmap='magma')
                axes[row, 2].set_title('Predicted-class prototype', fontsize=9)
            else:
                axes[row, 2].text(0.5, 0.5, 'Unavailable', ha='center', va='center')
                axes[row, 2].set_title('Predicted-class prototype', fontsize=9)

            true_map = selected_prototypes[true]
            if np.isfinite(true_map).all():
                axes[row, 3].imshow(np.abs(true_map), cmap='magma')
                axes[row, 3].set_title('True-class prototype', fontsize=9)
            else:
                axes[row, 3].text(0.5, 0.5, 'Unavailable', ha='center', va='center')
                axes[row, 3].set_title('True-class prototype', fontsize=9)

            for col in range(4):
                axes[row, col].axis('off')
        plt.tight_layout()
        plt.savefig(
            output_dir / 'failure_case_examples_true_vs_predicted.png',
            dpi=300, bbox_inches='tight',
        )
        plt.close()


# ---------------------------------------------------------------------------
# Normalization sensitivity and class-specificity diagnostics
# ---------------------------------------------------------------------------


def _run_normalization_sensitivity(g: dict, output_dir: Path):
    """Compare the primary WISCA scaling with signed-minmax and max-absolute controls.

    The primary pipeline uses min-max scaling of absolute attributions followed
    by sign restoration. The two alternative transformations are evaluated only
    as normalization-sensitivity controls on the same raw explanations and cohorts.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    modes = ['wisca_original', 'signed_minmax', 'maxabs']
    ref_maps = g['reference_signed_maps']
    eval_maps = g['signed_spatial_maps']
    ref_pred = np.asarray(g['reference_predictions'], dtype=np.int64)
    eval_pred = np.asarray(g['evaluation_predictions'], dtype=np.int64)
    ref_prob = np.asarray(g['reference_probabilities'], dtype=np.float32)
    eval_prob = np.asarray(g['evaluation_probabilities'], dtype=np.float32)

    mode_objects = {}
    for mode in modes:
        local_ref, normalized_ref, candidates = _weight_candidates(
            ref_maps, ref_prob, ref_pred, normalization_mode=mode,
        )
        local_eval, normalized_eval, _ = _weight_candidates(
            eval_maps, eval_prob, eval_pred, normalization_mode=mode,
        )
        class_mean, counts = _aggregate_class_maps(
            local_ref, ref_pred, np.ones(len(ref_pred), dtype=np.float32), g['N_CLASSES'],
        )
        confidence = _confidence_margin(ref_prob, ref_pred)
        wisca_h, _ = _aggregate_class_maps(
            local_ref, ref_pred, confidence, g['N_CLASSES'],
        )
        mode_objects[mode] = {
            'local_ref': local_ref,
            'local_eval': local_eval,
            'class_mean': class_mean,
            'wisca_h': wisca_h,
            'counts': counts,
            'normalized_ref': normalized_ref,
            'normalized_eval': normalized_eval,
        }

    valid = np.ones(len(eval_pred), dtype=bool)
    for mode in modes:
        for key in ['class_mean', 'wisca_h']:
            maps = mode_objects[mode][key][eval_pred]
            valid &= np.isfinite(maps.reshape(len(maps), -1)).all(axis=1)

    maps_by_method = {}
    for mode in modes:
        label = {
            'wisca_original': 'OriginalWISCA',
            'signed_minmax': 'SignedMinMax',
            'maxabs': 'MaxAbs',
        }[mode]
        maps_by_method[f'{label} Local Mean'] = mode_objects[mode]['local_eval'][valid]
        maps_by_method[f'{label} Class Mean'] = mode_objects[mode]['class_mean'][eval_pred[valid]]
        maps_by_method[f'{label} WISCA-H'] = mode_objects[mode]['wisca_h'][eval_pred[valid]]

    by_sample, summary = _evaluate_maps(
        g['model'],
        g['evaluation_patches'][valid],
        eval_pred[valid],
        eval_prob[valid],
        maps_by_method,
        g['DELETION_FRACTIONS'],
        g['RANDOM_BASELINE_REPEATS'],
        g['SEED'] + 980_000,
    )
    by_sample.to_csv(output_dir / 'normalization_sensitivity_by_sample.csv', index=False)
    summary.to_csv(output_dir / 'normalization_sensitivity_summary.csv', index=False)

    agreement_rows = []
    original = mode_objects['wisca_original']
    for comparison_mode, comparison_label in [
        ('signed_minmax', 'OriginalWISCA vs SignedMinMax'),
        ('maxabs', 'OriginalWISCA vs MaxAbs'),
    ]:
        other = mode_objects[comparison_mode]
        for method_key, method_label in [('class_mean', 'Class Mean'), ('wisca_h', 'WISCA-H')]:
            for class_id in range(g['N_CLASSES']):
                first = original[method_key][class_id]
                second = other[method_key][class_id]
                if not np.isfinite(first).all() or not np.isfinite(second).all():
                    continue
                agreement_rows.append({
                    'comparison': comparison_label,
                    'class_id': class_id,
                    'class_name': g['MODEL_CLASS_NAMES'][class_id],
                    'method': method_label,
                    'spearman_abs': _safe_spearman(np.abs(first), np.abs(second)),
                    'top10_jaccard': _top_fraction_jaccard(np.abs(first), np.abs(second), 0.10),
                })
    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(output_dir / 'normalization_map_agreement_by_class.csv', index=False)

    if not agreement.empty:
        agreement_summary = (
            agreement.groupby(['comparison', 'method'], as_index=False)
            .agg(
                n_classes=('class_id', 'nunique'),
                spearman_abs_mean=('spearman_abs', 'mean'),
                top10_jaccard_mean=('top10_jaccard', 'mean'),
            )
        )
        agreement_summary.to_csv(output_dir / 'normalization_map_agreement_summary.csv', index=False)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    plot = summary[summary['method'].str.contains('Class Mean|WISCA-H', regex=True)].copy()
    axes[0].bar(plot['method'], plot['random_adjusted_aopc_mean'])
    axes[0].set_ylabel('Random-adjusted AOPC')
    axes[0].tick_params(axis='x', rotation=35)
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_title('Deletion sensitivity to attribution normalization')
    if not agreement.empty:
        ag = agreement.groupby('method', as_index=False)[['spearman_abs', 'top10_jaccard']].mean()
        x = np.arange(len(ag))
        width = 0.36
        axes[1].bar(x - width/2, ag['spearman_abs'], width, label='Spearman')
        axes[1].bar(x + width/2, ag['top10_jaccard'], width, label='Top-10% Jaccard')
        axes[1].set_xticks(x, ag['method'])
        axes[1].set_ylim(0, 1.05)
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)
        axes[1].set_title('SignedMinMax vs MaxAbs class-map agreement')
    plt.tight_layout()
    plt.savefig(output_dir / 'normalization_sensitivity.png', dpi=300, bbox_inches='tight')
    plt.close()


def _outside_center_mask(shape: tuple[int, int], radius: int = 2) -> np.ndarray:
    mask = np.ones(shape, dtype=bool)
    row = shape[0] // 2
    col = shape[1] // 2
    mask[max(0, row-radius):min(shape[0], row+radius+1),
         max(0, col-radius):min(shape[1], col+radius+1)] = False
    return mask


def _run_class_specificity(g: dict, weighting_result: dict, output_dir: Path):
    """Test whether class-conditioned prototypes are distinguishable across classes.

    The analysis is deliberately small and diagnostic. It compares prototypes
    pairwise and asks whether an independent test local explanation is more
    similar to its own predicted-class prototype than to prototypes of other
    classes. Metrics are repeated after masking the central 5x5 area so that a
    generic architectural preference for the patch centre cannot by itself
    explain the result.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    class_maps_by_method = {
        'Class Mean': weighting_result['candidate_class_maps']['uniform'],
        'WISCA-H': weighting_result['candidate_class_maps']['confidence_margin'],
    }
    local_eval = np.asarray(g['wisca_h_results']['local_scaled_mean'], dtype=np.float32)
    eval_pred = np.asarray(g['evaluation_predictions'], dtype=np.int64)
    outside = _outside_center_mask(local_eval.shape[1:], radius=2)

    pair_rows = []
    retrieval_rows = []
    center_rows = []

    for method, class_maps in class_maps_by_method.items():
        valid_classes = [
            class_id for class_id in range(g['N_CLASSES'])
            if np.isfinite(class_maps[class_id]).all()
        ]
        # Pairwise prototype similarity.
        for pos, class_a in enumerate(valid_classes):
            map_a = np.abs(class_maps[class_a])
            top_count = max(1, int(np.ceil(0.10 * map_a.size)))
            top_indices = np.argpartition(map_a.ravel(), -top_count)[-top_count:]
            rr, cc = np.unravel_index(top_indices, map_a.shape)
            center = np.zeros(map_a.shape, dtype=bool)
            r0, c0 = map_a.shape[0]//2, map_a.shape[1]//2
            center[max(0,r0-2):min(map_a.shape[0],r0+3), max(0,c0-2):min(map_a.shape[1],c0+3)] = True
            center_rows.append({
                'method': method,
                'class_id': class_a,
                'class_name': g['MODEL_CLASS_NAMES'][class_a],
                'top10_fraction_inside_center5x5': float(np.mean(center[rr, cc])),
            })
            for class_b in valid_classes[pos+1:]:
                map_b = np.abs(class_maps[class_b])
                pair_rows.append({
                    'method': method,
                    'class_a': class_a,
                    'class_b': class_b,
                    'class_a_name': g['MODEL_CLASS_NAMES'][class_a],
                    'class_b_name': g['MODEL_CLASS_NAMES'][class_b],
                    'spearman_full': _safe_spearman(map_a, map_b),
                    'jaccard_full': _top_fraction_jaccard(map_a, map_b, 0.10),
                    'spearman_outside_center': _safe_spearman(map_a[outside], map_b[outside]),
                    'jaccard_outside_center': _top_fraction_jaccard(map_a[outside], map_b[outside], 0.10),
                })

        # Independent test local-to-prototype retrieval.
        for sample_index, own_class in enumerate(eval_pred):
            own_class = int(own_class)
            if own_class not in valid_classes:
                continue
            local = np.abs(local_eval[sample_index])
            full_scores = {}
            masked_scores = {}
            full_jaccard = {}
            masked_jaccard = {}
            for class_id in valid_classes:
                proto = np.abs(class_maps[class_id])
                full_scores[class_id] = _safe_spearman(local, proto)
                masked_scores[class_id] = _safe_spearman(local[outside], proto[outside])
                full_jaccard[class_id] = _top_fraction_jaccard(local, proto, 0.10)
                masked_jaccard[class_id] = _top_fraction_jaccard(local[outside], proto[outside], 0.10)
            others = [c for c in valid_classes if c != own_class]
            if not others:
                continue
            best_other = max(others, key=lambda c: full_scores[c])
            best_other_masked = max(others, key=lambda c: masked_scores[c])
            predicted_by_similarity = max(valid_classes, key=lambda c: full_scores[c])
            predicted_by_similarity_masked = max(valid_classes, key=lambda c: masked_scores[c])
            predicted_by_jaccard = max(valid_classes, key=lambda c: full_jaccard[c])
            predicted_by_jaccard_masked = max(valid_classes, key=lambda c: masked_jaccard[c])
            retrieval_rows.append({
                'method': method,
                'sample_index': sample_index,
                'own_class': own_class,
                'own_class_name': g['MODEL_CLASS_NAMES'][own_class],
                'own_spearman': full_scores[own_class],
                'mean_other_spearman': float(np.mean([full_scores[c] for c in others])),
                'best_other_spearman': full_scores[best_other],
                'own_minus_best_other_spearman': full_scores[own_class] - full_scores[best_other],
                'spearman_retrieval_correct': int(predicted_by_similarity == own_class),
                'own_spearman_outside_center': masked_scores[own_class],
                'best_other_spearman_outside_center': masked_scores[best_other_masked],
                'own_minus_best_other_spearman_outside_center': masked_scores[own_class] - masked_scores[best_other_masked],
                'spearman_retrieval_correct_outside_center': int(predicted_by_similarity_masked == own_class),
                'own_jaccard': full_jaccard[own_class],
                'mean_other_jaccard': float(np.mean([full_jaccard[c] for c in others])),
                'best_other_jaccard': max(full_jaccard[c] for c in others),
                'jaccard_retrieval_correct': int(predicted_by_jaccard == own_class),
                'own_jaccard_outside_center': masked_jaccard[own_class],
                'best_other_jaccard_outside_center': max(masked_jaccard[c] for c in others),
                'jaccard_retrieval_correct_outside_center': int(predicted_by_jaccard_masked == own_class),
            })

    pair = pd.DataFrame(pair_rows)
    retrieval = pd.DataFrame(retrieval_rows)
    center = pd.DataFrame(center_rows)
    pair.to_csv(output_dir / 'prototype_pairwise_similarity.csv', index=False)
    retrieval.to_csv(output_dir / 'local_to_prototype_specificity.csv', index=False)
    center.to_csv(output_dir / 'prototype_center_concentration.csv', index=False)

    summary_rows = []
    for method in class_maps_by_method:
        p = pair[pair['method'] == method]
        r = retrieval[retrieval['method'] == method]
        c = center[center['method'] == method]
        if r.empty:
            continue
        summary_rows.append({
            'method': method,
            'n_classes': int(len(set(r['own_class']))),
            'n_test_samples': int(len(r)),
            'mean_interclass_spearman': float(p['spearman_full'].mean()) if not p.empty else np.nan,
            'mean_interclass_spearman_outside_center': float(p['spearman_outside_center'].mean()) if not p.empty else np.nan,
            'mean_interclass_jaccard': float(p['jaccard_full'].mean()) if not p.empty else np.nan,
            'mean_interclass_jaccard_outside_center': float(p['jaccard_outside_center'].mean()) if not p.empty else np.nan,
            'mean_own_spearman': float(r['own_spearman'].mean()),
            'mean_best_other_spearman': float(r['best_other_spearman'].mean()),
            'mean_own_minus_best_other_spearman': float(r['own_minus_best_other_spearman'].mean()),
            'spearman_prototype_retrieval_accuracy': float(r['spearman_retrieval_correct'].mean()),
            'mean_own_spearman_outside_center': float(r['own_spearman_outside_center'].mean()),
            'mean_best_other_spearman_outside_center': float(r['best_other_spearman_outside_center'].mean()),
            'mean_own_minus_best_other_spearman_outside_center': float(r['own_minus_best_other_spearman_outside_center'].mean()),
            'spearman_retrieval_accuracy_outside_center': float(r['spearman_retrieval_correct_outside_center'].mean()),
            'mean_own_jaccard': float(r['own_jaccard'].mean()),
            'mean_best_other_jaccard': float(r['best_other_jaccard'].mean()),
            'jaccard_prototype_retrieval_accuracy': float(r['jaccard_retrieval_correct'].mean()),
            'jaccard_retrieval_accuracy_outside_center': float(r['jaccard_retrieval_correct_outside_center'].mean()),
            'mean_top10_fraction_inside_center5x5': float(c['top10_fraction_inside_center5x5'].mean()) if not c.empty else np.nan,
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / 'class_specificity_summary.csv', index=False)

    # Figure: WISCA-H inter-class matrix + own-vs-other test comparison.
    wisca_maps = class_maps_by_method['WISCA-H']
    valid_classes = [c for c in range(g['N_CLASSES']) if np.isfinite(wisca_maps[c]).all()]
    matrix = np.full((len(valid_classes), len(valid_classes)), np.nan, dtype=float)
    for i, ca in enumerate(valid_classes):
        for j, cb in enumerate(valid_classes):
            matrix[i, j] = _safe_spearman(np.abs(wisca_maps[ca]), np.abs(wisca_maps[cb]))
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    im = axes[0].imshow(matrix, vmin=-1, vmax=1, cmap='coolwarm')
    axes[0].set_title('WISCA-H prototype similarity between classes')
    axes[0].set_xticks(np.arange(len(valid_classes)))
    axes[0].set_yticks(np.arange(len(valid_classes)))
    axes[0].set_xticklabels([g['MODEL_CLASS_NAMES'][c] for c in valid_classes], rotation=90, fontsize=6)
    axes[0].set_yticklabels([g['MODEL_CLASS_NAMES'][c] for c in valid_classes], fontsize=6)
    figure.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label='Spearman')
    r = retrieval[retrieval['method'] == 'WISCA-H']
    labels = ['Own class', 'Best other', 'Own class\n(outside centre)', 'Best other\n(outside centre)']
    values = [
        r['own_spearman'].mean(), r['best_other_spearman'].mean(),
        r['own_spearman_outside_center'].mean(), r['best_other_spearman_outside_center'].mean(),
    ] if not r.empty else [np.nan]*4
    axes[1].bar(labels, values)
    axes[1].set_ylabel('Mean Spearman similarity')
    axes[1].set_title('Independent local explanations vs class prototypes')
    axes[1].grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'class_specificity.png', dpi=300, bbox_inches='tight')
    plt.close()

# ---------------------------------------------------------------------------
# Cross-run consistency inside one dataset
# ---------------------------------------------------------------------------


def _prototype_consistency(run_results: Sequence[dict], dimension: str, output_dir: Path) -> pd.DataFrame:
    rows = []
    for first, second in itertools.combinations(run_results, 2):
        first_label = str(first[dimension])
        second_label = str(second[dimension])
        first_maps = first['class_prototypes']['wisca_h_confidence']
        second_maps = second['class_prototypes']['wisca_h_confidence']
        for class_id in range(len(first_maps)):
            if not np.isfinite(first_maps[class_id]).all() or not np.isfinite(second_maps[class_id]).all():
                continue
            rows.append({
                f'{dimension}_a': first_label,
                f'{dimension}_b': second_label,
                'class_id': class_id,
                'spearman': _safe_spearman(np.abs(first_maps[class_id]), np.abs(second_maps[class_id])),
                'top10_jaccard': _top_fraction_jaccard(np.abs(first_maps[class_id]), np.abs(second_maps[class_id])),
            })
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / f'{dimension}_prototype_consistency_by_class.csv', index=False)
    if not table.empty:
        summary = pd.DataFrame([{
            'comparison_dimension': dimension,
            'n_pairs_classes': len(table),
            'spearman_mean': float(table['spearman'].mean()),
            'top10_jaccard_mean': float(table['top10_jaccard'].mean()),
        }])
        summary.to_csv(output_dir / f'{dimension}_prototype_consistency_summary.csv', index=False)
    return table


def _plot_robustness(run_results: Sequence[dict], x_name: str, output_path: Path, title: str):
    rows = []
    for result in run_results:
        macro_f1 = result['predictive_metrics'].loc[
            result['predictive_metrics']['Metric'] == 'Macro F1-score', 'Value'
        ].iloc[0]
        summary = result['mechanism_summary']
        confidence = summary.loc[summary['method'] == 'WISCA-H confidence', 'random_adjusted_aopc_mean']
        selected_label = f"WISCA-H selected ({result['selected_weighting']})"
        selected = summary.loc[summary['method'] == selected_label, 'random_adjusted_aopc_mean']
        rows.append({
            x_name: result[x_name],
            'Macro F1': float(macro_f1),
            'WISCA-H confidence AOPC': float(confidence.iloc[0]) if len(confidence) else np.nan,
            'WISCA-H selected AOPC': float(selected.iloc[0]) if len(selected) else np.nan,
        })
    table = pd.DataFrame(rows)
    table.to_csv(output_path.with_suffix('.csv'), index=False)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(table[x_name].astype(str), table['Macro F1'], marker='o')
    axes[0].set_ylabel('Macro F1')
    axes[0].set_xlabel(x_name.replace('_', ' ').title())
    axes[0].grid(alpha=0.3)
    axes[1].plot(table[x_name].astype(str), table['WISCA-H confidence AOPC'], marker='o', label='Confidence')
    axes[1].plot(table[x_name].astype(str), table['WISCA-H selected AOPC'], marker='o', label='Selected')
    axes[1].set_ylabel('Random-adjusted AOPC')
    axes[1].set_xlabel(x_name.replace('_', ' ').title())
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    figure.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def _fresh_baseline_model(g: dict) -> keras.Model:
    path = Path(g.get('model_path', ''))
    if str(path) and path.exists():
        return keras.models.load_model(path)
    return g['model']


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_extended_experiments(g: dict) -> None:
    """Run all extended experiments using the completed dataset script globals."""
    if not _env_bool('WISCA_RUN_EXTENDED_EXPERIMENTS', True):
        print('Extended WISCA-H experiments disabled by WISCA_RUN_EXTENDED_EXPERIMENTS=0.')
        return

    output_root = Path(g['OUTPUT_DIR']) / 'extended_experiments'
    output_root.mkdir(parents=True, exist_ok=True)
    seeds = _env_int_list('WISCA_TRAINING_SEEDS', [42, 43, 44, 45, 46])
    architectures = _env_str_list('WISCA_ARCHITECTURES', ['baseline', 'shallow', 'residual'])
    n_reference = int(os.environ.get('WISCA_EXT_REFERENCE_SAMPLES', g['N_EVALUATION_SAMPLES']))
    n_evaluation = int(os.environ.get('WISCA_EXT_EVALUATION_SAMPLES', g['N_EVALUATION_SAMPLES']))
    max_failure = int(os.environ.get('WISCA_FAILURE_SAMPLES', g['N_EVALUATION_SAMPLES']))
    reuse_models = _env_bool('WISCA_REUSE_EXTENDED_MODELS', True)
    reuse_xai = _env_bool('WISCA_REUSE_EXTENDED_XAI', True)

    manifest = {
        'dataset': g['DATASET_KEY'],
        'training_seeds': seeds,
        'architectures': architectures,
        'reference_samples': n_reference,
        'evaluation_samples': n_evaluation,
        'failure_samples_max': max_failure,
        'stability_perturbations': int(g['STABILITY_PERTURBATIONS']),
        'normalization': 'original_wisca_abs_minmax_signed',
        'notes': {
            'seed_experiment': 'baseline architecture across all training seeds',
            'architecture_experiment': f"architectures at seed {g['SEED']}",
            'spectral_methods': ['Saliency', 'SmoothGrad', 'Integrated Gradients', 'SHAP'],
        },
    }
    (output_root / 'extended_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    print('\n=== Extended experiment 1/7: development-selected weighting ===')
    weighting_dir = output_root / 'weighting_mechanisms'
    weighting_result = _run_main_weighting_experiment(g, weighting_dir)
    with _temporary_model_context(g, g['model']):
        _run_selected_weighting_stability(g, weighting_result, weighting_dir)

    print('\n=== Extended experiment 2/7: normalization sensitivity ===')
    with _temporary_model_context(g, g['model']):
        _run_normalization_sensitivity(g, output_root / 'normalization_sensitivity')

    print('\n=== Extended experiment 3/7: class specificity and centre-bias diagnostic ===')
    _run_class_specificity(g, weighting_result, output_root / 'class_specificity')

    print('\n=== Extended experiment 4/7: spectral-aware prototypes ===')
    _run_spectral_prototypes(g, weighting_result, output_root / 'spectral_prototypes')

    print('\n=== Extended experiment 5/7: failure-focused evaluation ===')
    with _temporary_model_context(g, g['model']):
        _run_failure_focus(g, weighting_result, output_root / 'failure_focus', max_failure, reuse_xai)

    print('\n=== Extended experiment 6/7: multiple training seeds ===')
    seed_dir = output_root / 'seed_robustness'
    seed_dir.mkdir(exist_ok=True)
    seed_results = []
    for seed in seeds:
        run_dir = seed_dir / f'seed_{seed}'
        baseline_model = _fresh_baseline_model(g) if int(seed) == int(g['SEED']) else None
        result = _run_model_configuration(
            g, 'baseline', int(seed), run_dir, baseline_model,
            n_reference, n_evaluation, reuse_models, reuse_xai,
        )
        seed_results.append(result)
    _prototype_consistency(seed_results, 'seed', seed_dir)
    _plot_robustness(seed_results, 'seed', seed_dir / 'seed_robustness_summary.png', 'WISCA-H robustness across training seeds')

    print('\n=== Extended experiment 7/7: additional neural architectures ===')
    architecture_dir = output_root / 'architecture_robustness'
    architecture_dir.mkdir(exist_ok=True)
    architecture_results = []
    for architecture in architectures:
        run_dir = architecture_dir / architecture
        baseline_model = _fresh_baseline_model(g) if architecture.lower() == 'baseline' else None
        result = _run_model_configuration(
            g, architecture, int(g['SEED']), run_dir, baseline_model,
            n_reference, n_evaluation, reuse_models, reuse_xai,
        )
        architecture_results.append(result)
    _prototype_consistency(architecture_results, 'architecture', architecture_dir)
    _plot_robustness(
        architecture_results, 'architecture', architecture_dir / 'architecture_robustness_summary.png',
        'WISCA-H robustness across neural architectures',
    )

    print('Extended WISCA-H outputs saved to:', output_root.resolve())
