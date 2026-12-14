# -*- coding: utf-8 -*-
"""Houston 2013: CNN 2D, XAI, WISCA-H and extended Q1 evaluation.

Automatically generated/adapted from the common WISCA-H pipeline.


# Indian Pines: CNN 2D, Explainable AI, WISCA, and Q1-Grade Evaluation

This notebook implements a complete and reproducible hyperspectral image classification pipeline:

1. Dataset download and robust MATLAB loading.
2. Strict spatial train/validation/test partition with patch-overlap protection.
3. CNN 2D training and predictive evaluation.
4. Local explanations using Saliency, SmoothGrad, Integrated Gradients, SHAP, Grad-CAM, and LIME.
5. WISCA spatial and voxel consensus explanations.
6. Balanced evaluation on up to **100 correctly classified test samples**.
7. Deletion AOPC and explanation-stability evaluation.
8. WISCA ablation study, removing each explainer one at a time.
9. Export of per-sample results, confidence intervals, attribution arrays, tables, and publication-ready figures.

All code comments, outputs, and figure labels are written in English.

Publication figures for stability and consistency compare only WISCA and the other consensus functions. The normalized confusion matrix is not generated.

This version adds a complete leave-one-explainer-out ablation study for WISCA-H, including per-sample exports and paired-analysis tables.

## 1. Environment and dependencies
"""

# Commented out IPython magic to ensure Python compatibility.
# Install only the packages that may be missing in a clean environment.
# %pip install -q shap lime huggingface_hub h5py statsmodels tqdm openpyxl

from __future__ import annotations

import json
import math
import os
import random
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

os.environ["MPLBACKEND"] = "Agg"

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf

from huggingface_hub import hf_hub_download, list_repo_files
from lime import lime_image
from scipy.io import loadmat
from scipy.ndimage import binary_dilation
from scipy.stats import spearmanr
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers
from tqdm.auto import tqdm

warnings.filterwarnings('ignore', category=FutureWarning)

print('TensorFlow version:', tf.__version__)
print('Available GPUs:', tf.config.list_physical_devices('GPU'))

"""## 2. Reproducible configuration

"""

DATASET_KEY = 'Houston2013'
DATASET_NAME = 'Houston 2013'
DATASET_FOLDER = 'Houston13'
DATASET_SLUG = 'houston13'
REPOSITORY_ID = 'Tanishq165/HSI_Datasets'

# Dataset source used by this script:
# https://huggingface.co/datasets/Tanishq165/HSI_Datasets/tree/main/Houston13

CLASS_NAMES = {0: 'Background / unlabeled', 1: 'Healthy grass', 2: 'Stressed grass', 3: 'Synthetic grass', 4: 'Trees', 5: 'Soil', 6: 'Water', 7: 'Residential', 8: 'Commercial', 9: 'Road', 10: 'Highway', 11: 'Railway', 12: 'Parking Lot 1', 13: 'Parking Lot 2', 14: 'Tennis Court', 15: 'Running Track'}
REQUESTED_RGB_BANDS = [60, 35, 20]

SEED = 42
PATCH_SIZE = 15
PATCH_RADIUS = PATCH_SIZE // 2
BATCH_SIZE = 64
MAX_EPOCHS = 40
LEARNING_RATE = 1e-3

# Strict spatial partition settings.
SPATIAL_BLOCK_SIZE = 5
SPATIAL_BUFFER_RADIUS = PATCH_SIZE - 1
SPATIAL_SPLIT_TRIALS = 5000
SPATIAL_FRACTION_CANDIDATES = [
    (0.20, 0.16),
    (0.15, 0.12),
    (0.12, 0.10),
    (0.10, 0.08),
    (0.08, 0.06),
]

# Q1 evaluation settings.
N_EVALUATION_SAMPLES = 100
N_CONSENSUS_CALIBRATION_SAMPLES = 25
WISCA_H_MARGIN_POWER = 1.0
SHAP_BACKGROUND_SIZE = 30
SHAP_BATCH_SIZE = 8
SMOOTHGRAD_SAMPLES = 20
SMOOTHGRAD_NOISE_STD = 0.10
INTEGRATED_GRADIENTS_STEPS = 32
LIME_NUM_SAMPLES = 350
LIME_GRID_ROWS = 5
LIME_GRID_COLUMNS = 5

DELETION_FRACTIONS = np.array([0.01, 0.05, 0.10, 0.15, 0.20, 0.30])
DELETION_CHUNK_SIZE = 16
RANDOM_BASELINE_REPEATS = 20

STABILITY_PERTURBATIONS = int(os.environ.get('WISCA_STABILITY_PERTURBATIONS', '5'))
STABILITY_NOISE_STD = 0.05
STABILITY_MAX_ATTEMPTS = 12
STABILITY_TOP_FRACTION = 0.10

BOOTSTRAP_REPETITIONS = 5000
REUSE_EXISTING_MODEL = os.environ.get('WISCA_REUSE_MODEL', '1').strip().lower() not in {'0', 'false', 'no'}
REUSE_EXISTING_ATTRIBUTIONS = os.environ.get('WISCA_REUSE_XAI', '1').strip().lower() not in {'0', 'false', 'no'}
RESUME_STABILITY = os.environ.get('WISCA_RESUME_STABILITY', '1').strip().lower() not in {'0', 'false', 'no'}
RERUN_ONLY = os.environ.get('WISCA_RERUN_ONLY', '0').strip().lower() not in {'0', 'false', 'no'}

PROJECT_ROOT = Path(os.environ.get('WISCA_PROJECT_ROOT', Path.cwd()))
DATA_DIR = PROJECT_ROOT / 'data' / DATASET_SLUG
OUTPUT_DIR = PROJECT_ROOT / 'results' / DATASET_KEY / 'consensus_100'
FIGURE_DIR = OUTPUT_DIR / 'figures'

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

assert PATCH_SIZE % 2 == 1, 'PATCH_SIZE must be odd.'

print('Project root:', PROJECT_ROOT.resolve())
print('Output directory:', OUTPUT_DIR.resolve())

"""## 3. Dataset download

"""

def choose_repository_file(paths: Sequence[str], kind: str) -> str:
    '''Select the most likely data or ground-truth MATLAB file.'''
    mat_paths = [path for path in paths if path.lower().endswith('.mat')]
    if not mat_paths:
        raise FileNotFoundError('No MATLAB files were found in the dataset folder.')

    def score(path: str) -> Tuple[int, str]:
        name = Path(path).stem.lower()
        if kind == 'ground_truth':
            value = 0
            value += 10 if 'gt' in name else 0
            value += 8 if 'ground' in name else 0
            value += 3 if 'truth' in name else 0
            return value, path

        value = 0
        value += 10 if 'data' in name else 0
        value += 8 if 'corrected' in name else 0
        value -= 20 if ('gt' in name or 'ground' in name or 'truth' in name) else 0
        return value, path

    ranked = sorted(mat_paths, key=score, reverse=True)
    selected = ranked[0]
    if score(selected)[0] <= 0:
        raise RuntimeError(
            f'Could not identify a {kind} file unambiguously. Candidates: {mat_paths}'
        )
    return selected


repository_files = list_repo_files(
    repo_id=REPOSITORY_ID,
    repo_type='dataset',
)

folder_files = [
    path for path in repository_files
    if path.startswith(DATASET_FOLDER + '/')
]

data_repository_path = choose_repository_file(folder_files, 'data')
ground_truth_repository_path = choose_repository_file(folder_files, 'ground_truth')

data_path = Path(hf_hub_download(
    repo_id=REPOSITORY_ID,
    filename=data_repository_path,
    repo_type='dataset',
    local_dir=DATA_DIR,
))

ground_truth_path = Path(hf_hub_download(
    repo_id=REPOSITORY_ID,
    filename=ground_truth_repository_path,
    repo_type='dataset',
    local_dir=DATA_DIR,
))

print('Data file:', data_repository_path)
print('Ground-truth file:', ground_truth_repository_path)
print('Local data path:', data_path)
print('Local ground-truth path:', ground_truth_path)

"""## 4. Robust MATLAB loading and cube alignment

"""

import itertools


def extract_scipy_array(mat_dictionary: Mapping[str, object], ndim: int) -> np.ndarray:
    '''Extract the first user array with the requested dimensionality.'''
    candidates = []
    for key, value in mat_dictionary.items():
        if key.startswith('__') or not isinstance(value, np.ndarray):
            continue
        squeezed = np.squeeze(value)
        if squeezed.ndim == ndim:
            candidates.append((key, squeezed))

    if not candidates:
        raise ValueError(f'No {ndim}-dimensional array was found in the MATLAB file.')

    key, array = max(candidates, key=lambda item: item[1].size)
    print(f'Loaded MATLAB variable: {key}, shape={array.shape}')
    return array


def load_mat_array(path: Path, ndim: int) -> np.ndarray:
    '''Load classic MATLAB files and MATLAB v7.3/HDF5 files.'''
    try:
        return extract_scipy_array(loadmat(path), ndim)
    except (NotImplementedError, ValueError, OSError):
        candidates: List[Tuple[str, np.ndarray]] = []
        with h5py.File(path, 'r') as handle:
            def visitor(name: str, obj: object) -> None:
                if isinstance(obj, h5py.Dataset):
                    array = np.squeeze(np.asarray(obj))
                    if array.ndim == ndim:
                        candidates.append((name, array))
            handle.visititems(visitor)

        if not candidates:
            raise ValueError(f'No {ndim}-dimensional HDF5 dataset was found in {path}.')

        name, array = max(candidates, key=lambda item: item[1].size)
        array = np.transpose(array, axes=tuple(reversed(range(array.ndim))))
        print(f'Loaded HDF5 variable: {name}, shape={array.shape}')
        return array


def align_cube_and_ground_truth(
    cube: np.ndarray,
    ground_truth: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    '''Find compatible spatial orientations for the cube and label image.'''
    cube = np.squeeze(cube)
    ground_truth = np.squeeze(ground_truth)

    for candidate_ground_truth in (ground_truth, ground_truth.T):
        for permutation in itertools.permutations(range(3)):
            candidate_cube = np.transpose(cube, permutation)
            if candidate_cube.shape[:2] == candidate_ground_truth.shape:
                return candidate_cube, candidate_ground_truth

    raise ValueError(
        'The hyperspectral cube and ground-truth image could not be aligned. '
        f'Cube shape={cube.shape}, ground-truth shape={ground_truth.shape}.'
    )


hyperspectral_cube = load_mat_array(data_path, ndim=3)
ground_truth = load_mat_array(ground_truth_path, ndim=2)

hyperspectral_cube, ground_truth = align_cube_and_ground_truth(
    hyperspectral_cube,
    ground_truth,
)

hyperspectral_cube = hyperspectral_cube.astype(np.float32)
ground_truth = ground_truth.astype(np.int32)

IMAGE_HEIGHT, IMAGE_WIDTH, N_BANDS = hyperspectral_cube.shape

print('Hyperspectral cube shape:', hyperspectral_cube.shape)
print('Ground-truth shape:', ground_truth.shape)

"""## 5. Dataset inspection and visualization

"""

labels, counts = np.unique(ground_truth, return_counts=True)

class_table = pd.DataFrame({
    'Original label': labels,
    'Class name': [CLASS_NAMES.get(int(label), f'Class {label}') for label in labels],
    'Pixel count': counts,
})

print(class_table)

valid_labels = np.array(sorted(int(label) for label in labels if label != 0))
N_CLASSES = len(valid_labels)

expected_labels = np.arange(1, N_CLASSES + 1)
if not np.array_equal(valid_labels, expected_labels):
    raise ValueError(
        'The notebook expects consecutive non-background labels 1..N_CLASSES. '
        f'Observed labels: {valid_labels.tolist()}'
    )

MODEL_CLASS_NAMES = [CLASS_NAMES[index] for index in range(1, N_CLASSES + 1)]

print('Number of classes:', N_CLASSES)
print('Class names:', MODEL_CLASS_NAMES)

def percentile_scale(image: np.ndarray, low: float = 2, high: float = 98) -> np.ndarray:
    '''Scale each image channel independently to the [0, 1] range.'''
    image = image.astype(np.float32)
    result = np.zeros_like(image, dtype=np.float32)

    for channel in range(image.shape[-1]):
        band = image[..., channel]
        minimum, maximum = np.percentile(band, [low, high])
        result[..., channel] = np.clip(
            (band - minimum) / (maximum - minimum + 1e-8),
            0,
            1,
        )
    return result


rgb_bands = [min(max(int(band), 0), N_BANDS - 1) for band in REQUESTED_RGB_BANDS]
false_color_image = percentile_scale(hyperspectral_cube[:, :, rgb_bands])

figure, axes = plt.subplots(1, 2, figsize=(15, 6))

axes[0].imshow(false_color_image)
axes[0].set_title(f'{DATASET_NAME}: false-color HSI\nBands {rgb_bands}')
axes[0].axis('off')

label_image = axes[1].imshow(
    ground_truth,
    cmap='turbo',
    vmin=0,
    vmax=int(ground_truth.max()),
    interpolation='nearest',
)
axes[1].set_title('Ground-truth map')
axes[1].axis('off')

colorbar = figure.colorbar(label_image, ax=axes[1], fraction=0.046, pad=0.04)
colorbar.set_ticks(range(int(ground_truth.max()) + 1))
colorbar.set_ticklabels([
    CLASS_NAMES.get(index, f'Class {index}')
    for index in range(int(ground_truth.max()) + 1)
])

plt.tight_layout()
plt.savefig(FIGURE_DIR / 'dataset_overview.png', dpi=300, bbox_inches='tight')
#plt.show()

"""## 6. Strict spatial partition

"""

labeled_coordinates = np.argwhere(ground_truth != 0).astype(np.int32)
model_labels = (
    ground_truth[labeled_coordinates[:, 0], labeled_coordinates[:, 1]] - 1
).astype(np.int32)

print('Total labeled samples:', len(labeled_coordinates))

def spatial_group_ids(
    coordinates: np.ndarray,
    image_width: int,
    block_size: int,
) -> np.ndarray:
    blocks_per_row = int(np.ceil(image_width / block_size))
    return (
        (coordinates[:, 0] // block_size) * blocks_per_row
        + (coordinates[:, 1] // block_size)
    ).astype(np.int64)


def class_distribution(labels_array: np.ndarray, n_classes: int) -> np.ndarray:
    class_counts = np.bincount(labels_array, minlength=n_classes).astype(np.float64)
    total = class_counts.sum()
    return class_counts / total if total > 0 else class_counts


def dilated_mask_from_coordinates(
    coordinates: np.ndarray,
    image_shape: Tuple[int, int],
    radius: int,
) -> np.ndarray:
    mask = np.zeros(image_shape, dtype=bool)
    if len(coordinates):
        mask[coordinates[:, 0], coordinates[:, 1]] = True
    return binary_dilation(
        mask,
        structure=np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool),
    )


def remove_overlapping_centers(
    source_coordinates: np.ndarray,
    holdout_coordinates: np.ndarray,
    image_shape: Tuple[int, int],
    radius: int,
) -> np.ndarray:
    exclusion_mask = dilated_mask_from_coordinates(
        holdout_coordinates,
        image_shape,
        radius,
    )
    return ~exclusion_mask[
        source_coordinates[:, 0],
        source_coordinates[:, 1],
    ]


def select_protected_class_cores(
    coordinates: np.ndarray,
    labels_array: np.ndarray,
    n_classes: int,
    core_radius: int = 1,
) -> np.ndarray:
    '''Protect a compact spatial training core for every class.'''
    protected_indices: List[int] = []

    for class_index in range(n_classes):
        class_indices = np.flatnonzero(labels_array == class_index)
        class_coordinates = coordinates[class_indices]
        if len(class_coordinates) == 0:
            raise RuntimeError(f'Class {class_index} has no labeled samples.')

        centroid = class_coordinates.mean(axis=0)
        squared_distances = np.sum((class_coordinates - centroid) ** 2, axis=1)
        center = class_coordinates[np.argmin(squared_distances)]

        core_mask = (
            (np.abs(class_coordinates[:, 0] - center[0]) <= core_radius)
            & (np.abs(class_coordinates[:, 1] - center[1]) <= core_radius)
        )
        selected = class_indices[core_mask]
        if len(selected) == 0:
            selected = np.array([class_indices[np.argmin(squared_distances)]])
        protected_indices.extend(selected.tolist())

    return np.unique(np.asarray(protected_indices, dtype=np.int64))


def create_strict_spatial_split(
    coordinates: np.ndarray,
    labels_array: np.ndarray,
    image_shape: Tuple[int, int],
    n_classes: int,
    block_size: int,
    buffer_radius: int,
    fraction_candidates: Sequence[Tuple[float, float]],
    n_trials: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    '''Create a buffer-aware spatial split while retaining every class in training.'''
    group_ids = spatial_group_ids(coordinates, image_shape[1], block_size)
    unique_groups = np.unique(group_ids)

    protected_indices = select_protected_class_cores(
        coordinates,
        labels_array,
        n_classes,
        core_radius=1,
    )
    protected_coordinates = coordinates[protected_indices]

    forbidden_holdout_mask = dilated_mask_from_coordinates(
        protected_coordinates,
        image_shape,
        buffer_radius,
    )
    allowed_for_holdout = ~forbidden_holdout_mask[
        coordinates[:, 0], coordinates[:, 1]
    ]

    eligible_groups = []
    for group_id in unique_groups:
        group_mask = group_ids == group_id
        if np.all(allowed_for_holdout[group_mask]):
            eligible_groups.append(int(group_id))

    eligible_groups = np.asarray(eligible_groups, dtype=np.int64)
    if len(eligible_groups) < 2:
        raise RuntimeError('Too few spatial blocks are eligible for validation and test.')

    eligible_counts = np.asarray([
        np.sum(group_ids == group_id) for group_id in eligible_groups
    ])
    global_distribution = class_distribution(labels_array, n_classes)
    required_training_classes = set(range(n_classes))
    random_generator = np.random.default_rng(seed)

    for test_fraction, validation_fraction in fraction_candidates:
        target_test = len(coordinates) * test_fraction
        target_validation = len(coordinates) * validation_fraction
        best_candidate = None
        best_score = np.inf

        for _ in range(n_trials):
            order = random_generator.permutation(len(eligible_groups))
            shuffled_groups = eligible_groups[order]
            shuffled_counts = eligible_counts[order]

            cumulative_counts = np.cumsum(shuffled_counts)
            test_end = int(np.argmin(np.abs(cumulative_counts - target_test))) + 1
            remaining_counts = shuffled_counts[test_end:]
            if len(remaining_counts) == 0:
                continue

            cumulative_validation = np.cumsum(remaining_counts)
            validation_size = int(
                np.argmin(np.abs(cumulative_validation - target_validation))
            ) + 1

            test_groups = shuffled_groups[:test_end]
            validation_groups = shuffled_groups[
                test_end:test_end + validation_size
            ]

            test_mask = np.isin(group_ids, test_groups)
            validation_mask = np.isin(group_ids, validation_groups)
            training_mask = ~(test_mask | validation_mask)

            training_coordinates_initial = coordinates[training_mask]
            training_labels_initial = labels_array[training_mask]
            validation_coordinates_initial = coordinates[validation_mask]
            validation_labels_initial = labels_array[validation_mask]
            test_coordinates = coordinates[test_mask]
            test_labels = labels_array[test_mask]

            if min(
                len(training_coordinates_initial),
                len(validation_coordinates_initial),
                len(test_coordinates),
            ) == 0:
                continue

            keep_validation = remove_overlapping_centers(
                validation_coordinates_initial,
                test_coordinates,
                image_shape,
                buffer_radius,
            )
            validation_coordinates = validation_coordinates_initial[keep_validation]
            validation_labels = validation_labels_initial[keep_validation]
            if len(validation_coordinates) == 0:
                continue

            holdout_coordinates = np.vstack([
                validation_coordinates,
                test_coordinates,
            ])
            keep_training = remove_overlapping_centers(
                training_coordinates_initial,
                holdout_coordinates,
                image_shape,
                buffer_radius,
            )
            training_coordinates = training_coordinates_initial[keep_training]
            training_labels = training_labels_initial[keep_training]
            if len(training_coordinates) == 0:
                continue

            if set(np.unique(training_labels).tolist()) != required_training_classes:
                continue

            training_distribution = class_distribution(training_labels, n_classes)
            validation_distribution = class_distribution(validation_labels, n_classes)
            test_distribution = class_distribution(test_labels, n_classes)

            distribution_error = sum([
                np.mean(np.abs(training_distribution - global_distribution)),
                np.mean(np.abs(validation_distribution - global_distribution)),
                np.mean(np.abs(test_distribution - global_distribution)),
            ])

            final_total = (
                len(training_coordinates)
                + len(validation_coordinates)
                + len(test_coordinates)
            )
            actual_validation_fraction = len(validation_coordinates) / final_total
            actual_test_fraction = len(test_coordinates) / final_total
            fraction_error = (
                abs(actual_validation_fraction - validation_fraction)
                + abs(actual_test_fraction - test_fraction)
            )

            missing_validation = n_classes - len(np.unique(validation_labels))
            missing_test = n_classes - len(np.unique(test_labels))
            retained_penalty = 1.0 - final_total / len(coordinates)

            score = (
                distribution_error
                + 2.0 * fraction_error
                + 0.5 * missing_validation
                + 1.0 * missing_test
                + 0.5 * retained_penalty
            )

            if score < best_score:
                best_score = score
                best_candidate = (
                    training_coordinates,
                    training_labels,
                    validation_coordinates,
                    validation_labels,
                    test_coordinates,
                    test_labels,
                    test_fraction,
                    validation_fraction,
                )

        if best_candidate is not None:
            return best_candidate

    raise RuntimeError(
        'No strict spatial split could be created. Consider reducing PATCH_SIZE '
        'or adding smaller holdout fractions.'
    )

(
    train_coordinates,
    y_train,
    validation_coordinates,
    y_validation,
    test_coordinates,
    y_test,
    requested_test_fraction,
    requested_validation_fraction,
) = create_strict_spatial_split(
    labeled_coordinates,
    model_labels,
    image_shape=ground_truth.shape,
    n_classes=N_CLASSES,
    block_size=SPATIAL_BLOCK_SIZE,
    buffer_radius=SPATIAL_BUFFER_RADIUS,
    fraction_candidates=SPATIAL_FRACTION_CANDIDATES,
    n_trials=SPATIAL_SPLIT_TRIALS,
    seed=SEED,
)

final_sample_count = (
    len(train_coordinates) + len(validation_coordinates) + len(test_coordinates)
)

print('Training samples:', len(train_coordinates))
print('Validation samples:', len(validation_coordinates))
print('Test samples:', len(test_coordinates))
print('Actual training fraction:', len(train_coordinates) / final_sample_count)
print('Actual validation fraction:', len(validation_coordinates) / final_sample_count)
print('Actual test fraction:', len(test_coordinates) / final_sample_count)

for partition_name, partition_labels in [
    ('Training', y_train),
    ('Validation', y_validation),
    ('Test', y_test),
]:
    missing = sorted(set(range(N_CLASSES)) - set(np.unique(partition_labels).tolist()))
    print(
        f'{partition_name}: {len(np.unique(partition_labels))}/{N_CLASSES} classes present'
    )
    if missing:
        print('  Missing class indices:', missing)

partition_map = np.full(ground_truth.shape, -1, dtype=np.int8)
partition_map[train_coordinates[:, 0], train_coordinates[:, 1]] = 0
partition_map[validation_coordinates[:, 0], validation_coordinates[:, 1]] = 1
partition_map[test_coordinates[:, 0], test_coordinates[:, 1]] = 2

masked_partition_map = np.ma.masked_where(partition_map < 0, partition_map)

plt.figure(figsize=(8, 7))
image = plt.imshow(
    masked_partition_map,
    cmap='viridis',
    vmin=0,
    vmax=2,
    interpolation='nearest',
)
colorbar = plt.colorbar(image, ticks=[0, 1, 2], fraction=0.046, pad=0.04)
colorbar.ax.set_yticklabels(['Training', 'Validation', 'Test'])
plt.title(
    'Strict spatial partition\n'
    f'Block size={SPATIAL_BLOCK_SIZE}, buffer radius={SPATIAL_BUFFER_RADIUS}'
)
plt.xlabel('Column')
plt.ylabel('Row')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'spatial_partition.png', dpi=300, bbox_inches='tight')
#plt.show()

"""## 7. Training-only normalization and patch generator

"""

training_center_spectra = hyperspectral_cube[
    train_coordinates[:, 0],
    train_coordinates[:, 1],
    :,
]

band_mean = training_center_spectra.mean(axis=0).astype(np.float32)
band_standard_deviation = training_center_spectra.std(axis=0).astype(np.float32)
band_standard_deviation[band_standard_deviation < 1e-6] = 1.0

normalized_cube = (
    (hyperspectral_cube - band_mean.reshape(1, 1, -1))
    / band_standard_deviation.reshape(1, 1, -1)
).astype(np.float32)

padded_normalized_cube = np.pad(
    normalized_cube,
    ((PATCH_RADIUS, PATCH_RADIUS), (PATCH_RADIUS, PATCH_RADIUS), (0, 0)),
    mode='reflect',
)

padded_original_cube = np.pad(
    hyperspectral_cube,
    ((PATCH_RADIUS, PATCH_RADIUS), (PATCH_RADIUS, PATCH_RADIUS), (0, 0)),
    mode='reflect',
)

print('Normalized cube shape:', normalized_cube.shape)

def extract_patches(
    padded_cube: np.ndarray,
    coordinates: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    patches = np.empty(
        (len(coordinates), patch_size, patch_size, padded_cube.shape[-1]),
        dtype=np.float32,
    )
    for index, (row, column) in enumerate(coordinates):
        patches[index] = padded_cube[
            row:row + patch_size,
            column:column + patch_size,
            :,
        ]
    return patches


class PatchSequence(keras.utils.Sequence):
    '''Memory-efficient Keras sequence for hyperspectral patches.'''

    def __init__(
        self,
        padded_cube: np.ndarray,
        coordinates: np.ndarray,
        labels_array: np.ndarray,
        patch_size: int,
        batch_size: int,
        shuffle: bool,
        augment: bool,
    ) -> None:
        super().__init__()
        self.padded_cube = padded_cube
        self.coordinates = np.asarray(coordinates, dtype=np.int32)
        self.labels_array = np.asarray(labels_array, dtype=np.int32)
        self.patch_size = int(patch_size)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.augment = bool(augment)
        self.indices = np.arange(len(self.coordinates))
        self.on_epoch_end()

    def __len__(self) -> int:
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, batch_index: int) -> Tuple[np.ndarray, np.ndarray]:
        start = batch_index * self.batch_size
        end = min((batch_index + 1) * self.batch_size, len(self.indices))
        batch_indices = self.indices[start:end]

        batch_coordinates = self.coordinates[batch_indices]
        batch_labels = self.labels_array[batch_indices]
        batch_patches = extract_patches(
            self.padded_cube,
            batch_coordinates,
            self.patch_size,
        )

        if self.augment:
            for index in range(len(batch_patches)):
                patch = batch_patches[index]
                if np.random.rand() < 0.5:
                    patch = np.flip(patch, axis=0)
                if np.random.rand() < 0.5:
                    patch = np.flip(patch, axis=1)
                patch = np.rot90(patch, k=np.random.randint(0, 4), axes=(0, 1))
                batch_patches[index] = patch

        return batch_patches, batch_labels

    def on_epoch_end(self) -> None:
        if self.shuffle:
            np.random.shuffle(self.indices)


train_sequence = PatchSequence(
    padded_normalized_cube,
    train_coordinates,
    y_train,
    PATCH_SIZE,
    BATCH_SIZE,
    shuffle=True,
    augment=True,
)

validation_sequence = PatchSequence(
    padded_normalized_cube,
    validation_coordinates,
    y_validation,
    PATCH_SIZE,
    BATCH_SIZE,
    shuffle=False,
    augment=False,
)

test_sequence = PatchSequence(
    padded_normalized_cube,
    test_coordinates,
    y_test,
    PATCH_SIZE,
    BATCH_SIZE,
    shuffle=False,
    augment=False,
)

print('Example batch shape:', train_sequence[0][0].shape)

"""## 8. CNN 2D model

"""

training_classes = np.unique(y_train)
if set(training_classes.tolist()) != set(range(N_CLASSES)):
    raise RuntimeError('Every class must be represented in the training partition.')

class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=training_classes,
    y=y_train,
)
class_weights = {
    int(class_index): float(weight)
    for class_index, weight in zip(training_classes, class_weights_array)
}

print('Class weights:')
for class_index, weight in sorted(class_weights.items()):
    print(f'  {class_index}: {MODEL_CLASS_NAMES[class_index]} -> {weight:.4f}')

def build_cnn_2d(
    patch_size: int,
    n_bands: int,
    n_classes: int,
    learning_rate: float,
) -> keras.Model:
    inputs = keras.Input(
        shape=(patch_size, patch_size, n_bands),
        name='hyperspectral_patch',
    )

    x = layers.Conv2D(32, 3, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(32, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.20)(x)

    x = layers.Conv2D(64, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(64, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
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

    model = keras.Model(inputs, probabilities, name=f'{DATASET_KEY}_CNN2D')
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


model_path = OUTPUT_DIR / 'best_model.keras'

if REUSE_EXISTING_MODEL and model_path.exists():
    model = keras.models.load_model(model_path)
    training_history = None
    print('Loaded existing model:', model_path)
elif RERUN_ONLY:
    raise FileNotFoundError(
        f'Reuse-only mode requires the already-trained model: {model_path}'
    )
else:
    model = build_cnn_2d(
        PATCH_SIZE,
        N_BANDS,
        N_CLASSES,
        LEARNING_RATE,
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1,
        ),
    ]

    training_history = model.fit(
        train_sequence,
        validation_data=validation_sequence,
        epochs=MAX_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    model = keras.models.load_model(model_path)

if training_history is not None:
    history = training_history.history
    epochs = np.arange(1, len(history['loss']) + 1)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history['loss'], label='Training')
    axes[0].plot(epochs, history['val_loss'], label='Validation')
    axes[0].set_title('Loss curve')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history['accuracy'], label='Training')
    axes[1].plot(epochs, history['val_accuracy'], label='Validation')
    axes[1].set_title('Accuracy curve')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'learning_curves.png', dpi=300, bbox_inches='tight')
    #plt.show()

"""## 9. Predictive evaluation

"""

test_probabilities = model.predict(test_sequence, verbose=1)
test_predictions = np.argmax(test_probabilities, axis=1)

precision_macro = precision_score(y_test, test_predictions, average='macro', zero_division=0)
recall_macro = recall_score(y_test, test_predictions, average='macro', zero_division=0)
f1_macro = f1_score(y_test, test_predictions, average='macro', zero_division=0)

precision_weighted = precision_score(
    y_test, test_predictions, average='weighted', zero_division=0
)
recall_weighted = recall_score(
    y_test, test_predictions, average='weighted', zero_division=0
)
f1_weighted = f1_score(
    y_test, test_predictions, average='weighted', zero_division=0
)

valid_auc_classes = [
    class_index for class_index in range(N_CLASSES)
    if np.any(y_test == class_index) and np.any(y_test != class_index)
]

class_auc = {
    class_index: roc_auc_score(
        (y_test == class_index).astype(np.int32),
        test_probabilities[:, class_index],
    )
    for class_index in valid_auc_classes
}

auc_macro = float(np.mean(list(class_auc.values()))) if class_auc else np.nan
class_support = np.asarray([
    np.sum(y_test == class_index) for class_index in valid_auc_classes
])
auc_weighted = (
    float(np.average(
        [class_auc[class_index] for class_index in valid_auc_classes],
        weights=class_support,
    ))
    if class_auc else np.nan
)

predictive_metrics = pd.DataFrame({
    'Metric': [
        'ROC AUC macro',
        'ROC AUC weighted',
        'Macro F1-score',
        'Weighted F1-score',
        'Macro precision',
        'Weighted precision',
        'Macro recall',
        'Weighted recall',
    ],
    'Value': [
        auc_macro,
        auc_weighted,
        f1_macro,
        f1_weighted,
        precision_macro,
        precision_weighted,
        recall_macro,
        recall_weighted,
    ],
})

#print(predictive_metrics.style.format({'Value': '{:.4f}'}))
pd.set_option('display.float_format', '{:.4f}'.format)
print(predictive_metrics)
predictive_metrics.to_csv(OUTPUT_DIR / 'predictive_metrics.csv', index=False)

report = classification_report(
    y_test,
    test_predictions,
    labels=np.arange(N_CLASSES),
    target_names=MODEL_CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)
report_table = pd.DataFrame(report).transpose()
print(report_table)
report_table.to_csv(OUTPUT_DIR / 'classification_report.csv')

confusion = confusion_matrix(
    y_test,
    test_predictions,
    labels=np.arange(N_CLASSES),
)

figure, axis = plt.subplots(figsize=(12, 10))
display_object = ConfusionMatrixDisplay(
    confusion_matrix=confusion,
    display_labels=MODEL_CLASS_NAMES,
)
display_object.plot(
    ax=axis,
    cmap='Blues',
    values_format='d',
    xticks_rotation=45,
    colorbar=False,
)
axis.set_title('Confusion matrix')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
#plt.show()

y_test_binary = label_binarize(y_test, classes=np.arange(N_CLASSES))
false_positive_rate: Dict[object, np.ndarray] = {}
true_positive_rate: Dict[object, np.ndarray] = {}
roc_auc_values: Dict[object, float] = {}
valid_roc_classes: List[int] = []

for class_index in range(N_CLASSES):
    binary_target = y_test_binary[:, class_index]
    if np.unique(binary_target).size < 2:
        continue
    false_positive_rate[class_index], true_positive_rate[class_index], _ = roc_curve(
        binary_target,
        test_probabilities[:, class_index],
    )
    roc_auc_values[class_index] = auc(
        false_positive_rate[class_index],
        true_positive_rate[class_index],
    )
    valid_roc_classes.append(class_index)

if valid_roc_classes:
    valid_binary_targets = y_test_binary[:, valid_roc_classes]
    valid_probabilities = test_probabilities[:, valid_roc_classes]

    false_positive_rate['micro'], true_positive_rate['micro'], _ = roc_curve(
        valid_binary_targets.ravel(),
        valid_probabilities.ravel(),
    )
    roc_auc_values['micro'] = auc(
        false_positive_rate['micro'],
        true_positive_rate['micro'],
    )

    all_false_positive_rates = np.unique(np.concatenate([
        false_positive_rate[class_index]
        for class_index in valid_roc_classes
    ]))
    mean_true_positive_rate = np.zeros_like(all_false_positive_rates)
    for class_index in valid_roc_classes:
        mean_true_positive_rate += np.interp(
            all_false_positive_rates,
            false_positive_rate[class_index],
            true_positive_rate[class_index],
        )
    mean_true_positive_rate /= len(valid_roc_classes)

    false_positive_rate['macro'] = all_false_positive_rates
    true_positive_rate['macro'] = mean_true_positive_rate
    roc_auc_values['macro'] = auc(
        false_positive_rate['macro'],
        true_positive_rate['macro'],
    )

    plt.figure(figsize=(11, 8))
    plt.plot(
        false_positive_rate['macro'],
        true_positive_rate['macro'],
        linewidth=3,
        label=f"Macro-average (AUC={roc_auc_values['macro']:.3f})",
    )
    plt.plot(
        false_positive_rate['micro'],
        true_positive_rate['micro'],
        linestyle='--',
        linewidth=3,
        label=f"Micro-average (AUC={roc_auc_values['micro']:.3f})",
    )

    for class_index in valid_roc_classes:
        plt.plot(
            false_positive_rate[class_index],
            true_positive_rate[class_index],
            linewidth=1.2,
            label=(
                f'{MODEL_CLASS_NAMES[class_index]} '
                f'(AUC={roc_auc_values[class_index]:.3f})'
            ),
        )

    plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.title('Multiclass ROC curves')
    plt.grid(alpha=0.3)
    plt.legend(loc='lower right', fontsize=7)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'roc_curves.png', dpi=300, bbox_inches='tight')
    #plt.show()

"""## 10. Balanced selection of 100 correctly classified samples

"""

def balanced_stratified_selection(
    labels_array: np.ndarray,
    eligible_indices: np.ndarray,
    requested_size: int,
    n_classes: int,
    seed: int,
) -> np.ndarray:
    '''Select an approximately class-balanced subset without replacement.'''
    random_generator = np.random.default_rng(seed)
    available_by_class = {
        class_index: eligible_indices[labels_array[eligible_indices] == class_index]
        for class_index in range(n_classes)
    }
    available_by_class = {
        class_index: indices
        for class_index, indices in available_by_class.items()
        if len(indices) > 0
    }

    target_size = min(requested_size, sum(len(indices) for indices in available_by_class.values()))
    allocation = {class_index: 0 for class_index in available_by_class}
    remaining = target_size

    while remaining > 0:
        candidates = [
            class_index for class_index, indices in available_by_class.items()
            if allocation[class_index] < len(indices)
        ]
        if not candidates:
            break

        minimum_allocation = min(allocation[class_index] for class_index in candidates)
        least_represented = [
            class_index for class_index in candidates
            if allocation[class_index] == minimum_allocation
        ]

        for class_index in random_generator.permutation(least_represented):
            if remaining == 0:
                break
            if allocation[class_index] < len(available_by_class[class_index]):
                allocation[class_index] += 1
                remaining -= 1

    selected: List[int] = []
    for class_index, sample_count in allocation.items():
        if sample_count == 0:
            continue
        selected.extend(random_generator.choice(
            available_by_class[class_index],
            size=sample_count,
            replace=False,
        ).tolist())

    selected_array = np.asarray(selected, dtype=np.int64)
    random_generator.shuffle(selected_array)
    return selected_array


correctly_classified_test_indices = np.flatnonzero(test_predictions == y_test)
evaluation_indices_in_test = balanced_stratified_selection(
    y_test,
    correctly_classified_test_indices,
    requested_size=N_EVALUATION_SAMPLES,
    n_classes=N_CLASSES,
    seed=SEED,
)

if len(evaluation_indices_in_test) < N_EVALUATION_SAMPLES:
    print(
        f'Warning: only {len(evaluation_indices_in_test)} correctly classified '
        f'test samples were available (requested {N_EVALUATION_SAMPLES}).'
    )

evaluation_coordinates = test_coordinates[evaluation_indices_in_test]
evaluation_labels = y_test[evaluation_indices_in_test]
evaluation_probabilities = test_probabilities[evaluation_indices_in_test]
evaluation_predictions = test_predictions[evaluation_indices_in_test]

evaluation_patches = extract_patches(
    padded_normalized_cube,
    evaluation_coordinates,
    PATCH_SIZE,
)
evaluation_original_patches = extract_patches(
    padded_original_cube,
    evaluation_coordinates,
    PATCH_SIZE,
)

sample_ids = np.asarray([
    f'{DATASET_KEY}_{index:04d}' for index in range(len(evaluation_indices_in_test))
])

evaluation_metadata = pd.DataFrame({
    'dataset': DATASET_KEY,
    'sample_id': sample_ids,
    'test_index': evaluation_indices_in_test,
    'row': evaluation_coordinates[:, 0],
    'column': evaluation_coordinates[:, 1],
    'true_class_index': evaluation_labels,
    'true_class_name': [MODEL_CLASS_NAMES[index] for index in evaluation_labels],
    'predicted_class_index': evaluation_predictions,
    'predicted_class_name': [MODEL_CLASS_NAMES[index] for index in evaluation_predictions],
    'predicted_probability': evaluation_probabilities[
        np.arange(len(evaluation_predictions)),
        evaluation_predictions,
    ],
})

print(evaluation_metadata.head())
print(
    evaluation_metadata.groupby(['true_class_index', 'true_class_name'])
    .size()
    .rename('sample_count')
    .reset_index()
)

evaluation_metadata.to_csv(OUTPUT_DIR / 'evaluation_samples.csv', index=False)

"""## 11. Explainability methods

"""

logit_model = keras.Model(
    model.inputs,
    model.get_layer('logits').output,
    name='logit_model',
)

gradcam_model = keras.Model(
    model.inputs,
    [model.get_layer('last_conv').output, model.get_layer('logits').output],
    name='gradcam_model',
)


def compute_saliency(
    image: np.ndarray,
    target_class: int,
) -> np.ndarray:
    input_tensor = tf.convert_to_tensor(image[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(input_tensor)
        logits = logit_model(input_tensor, training=False)
        target_score = logits[:, target_class]
    gradients = tape.gradient(target_score, input_tensor)
    return gradients[0].numpy().astype(np.float32)


def compute_smoothgrad(
    image: np.ndarray,
    target_class: int,
    n_samples: int,
    noise_std: float,
    random_generator: np.random.Generator,
) -> np.ndarray:
    accumulated = np.zeros_like(image, dtype=np.float32)
    for _ in range(n_samples):
        noise = random_generator.normal(0.0, noise_std, image.shape).astype(np.float32)
        accumulated += compute_saliency(image + noise, target_class)
    return accumulated / float(n_samples)


def compute_integrated_gradients(
    image: np.ndarray,
    target_class: int,
    steps: int,
    baseline: Optional[np.ndarray] = None,
    interpolation_batch_size: int = 16,
) -> np.ndarray:
    image_tensor = tf.convert_to_tensor(image, dtype=tf.float32)
    baseline_tensor = (
        tf.zeros_like(image_tensor)
        if baseline is None
        else tf.convert_to_tensor(baseline, dtype=tf.float32)
    )

    alpha_values = tf.linspace(0.0, 1.0, steps + 1)
    gradient_batches = []

    for start in range(0, len(alpha_values), interpolation_batch_size):
        alpha_batch = alpha_values[start:start + interpolation_batch_size]
        interpolated = (
            baseline_tensor[None, ...]
            + tf.reshape(alpha_batch, (-1, 1, 1, 1))
            * (image_tensor[None, ...] - baseline_tensor[None, ...])
        )
        with tf.GradientTape() as tape:
            tape.watch(interpolated)
            logits = logit_model(interpolated, training=False)
            target_scores = logits[:, target_class]
        gradient_batches.append(tape.gradient(target_scores, interpolated))

    gradients = tf.concat(gradient_batches, axis=0)
    trapezoidal_gradients = (gradients[:-1] + gradients[1:]) / 2.0
    average_gradient = tf.reduce_mean(trapezoidal_gradients, axis=0)
    attribution = (image_tensor - baseline_tensor) * average_gradient
    return attribution.numpy().astype(np.float32)


def compute_gradcam(
    image: np.ndarray,
    target_class: int,
) -> np.ndarray:
    input_tensor = tf.convert_to_tensor(image[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        activations, logits = gradcam_model(input_tensor, training=False)
        target_score = logits[:, target_class]
    gradients = tape.gradient(target_score, activations)
    channel_weights = tf.reduce_mean(gradients, axis=(1, 2))[0]
    heatmap = tf.reduce_sum(activations[0] * channel_weights[None, None, :], axis=-1)
    heatmap = tf.nn.relu(heatmap)
    heatmap = tf.image.resize(
        heatmap[..., None],
        (image.shape[0], image.shape[1]),
        method='bilinear',
    )[..., 0]
    heatmap = heatmap.numpy().astype(np.float32)
    maximum = heatmap.max()
    return heatmap / maximum if maximum > 0 else heatmap


def create_grid_segmentation(
    image: np.ndarray,
    rows: int,
    columns: int,
) -> np.ndarray:
    height, width = image.shape[:2]
    row_limits = np.linspace(0, height, rows + 1, dtype=int)
    column_limits = np.linspace(0, width, columns + 1, dtype=int)
    segmentation = np.zeros((height, width), dtype=np.int32)
    segment_id = 0
    for row_index in range(rows):
        for column_index in range(columns):
            segmentation[
                row_limits[row_index]:row_limits[row_index + 1],
                column_limits[column_index]:column_limits[column_index + 1],
            ] = segment_id
            segment_id += 1
    return segmentation


lime_explainer = lime_image.LimeImageExplainer(random_state=SEED)


def lime_classifier(images: np.ndarray) -> np.ndarray:
    return model.predict(np.asarray(images, dtype=np.float32), batch_size=128, verbose=0)


def compute_lime(
    image: np.ndarray,
    target_class: int,
    n_samples: int,
    random_seed: int,
) -> np.ndarray:
    segmentation = create_grid_segmentation(
        image,
        LIME_GRID_ROWS,
        LIME_GRID_COLUMNS,
    )
    explanation = lime_explainer.explain_instance(
        image=image,
        classifier_fn=lime_classifier,
        labels=[int(target_class)],
        hide_color=0.0,
        num_samples=n_samples,
        segmentation_fn=lambda _: segmentation,
        random_seed=random_seed,
    )
    spatial_map = np.zeros(image.shape[:2], dtype=np.float32)
    for segment_id, weight in explanation.local_exp[int(target_class)]:
        spatial_map[segmentation == segment_id] = float(weight)
    return spatial_map


def select_target_shap_values(
    shap_values: object,
    target_classes: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    if isinstance(shap_values, list):
        result = np.empty_like(np.asarray(shap_values[0]), dtype=np.float32)
        for index, target_class in enumerate(target_classes):
            result[index] = np.asarray(shap_values[int(target_class)])[index]
        return result

    array = np.asarray(shap_values)
    if array.ndim == 5 and array.shape[-1] == n_classes:
        result = np.empty(array.shape[:-1], dtype=np.float32)
        for index, target_class in enumerate(target_classes):
            result[index] = array[index, ..., int(target_class)]
        return result

    if array.ndim == 5 and array.shape[0] == n_classes:
        result = np.empty(array.shape[1:], dtype=np.float32)
        for index, target_class in enumerate(target_classes):
            result[index] = array[int(target_class), index]
        return result

    raise ValueError(f'Unsupported SHAP output shape: {array.shape}')

attribution_file = OUTPUT_DIR / 'xai_attributions_100.npz'

attribution_cache_is_valid = False
if REUSE_EXISTING_ATTRIBUTIONS and attribution_file.exists():
    cached = np.load(attribution_file, allow_pickle=False)
    cached_sample_ids = cached['sample_ids'].astype(str)
    attribution_cache_is_valid = np.array_equal(cached_sample_ids, sample_ids.astype(str))

if attribution_cache_is_valid:
    saliency_attributions = cached['saliency'].astype(np.float32)
    smoothgrad_attributions = cached['smoothgrad'].astype(np.float32)
    integrated_gradients_attributions = cached['integrated_gradients'].astype(np.float32)
    shap_attributions = cached['shap'].astype(np.float32)
    gradcam_maps = cached['gradcam'].astype(np.float32)
    lime_maps = cached['lime'].astype(np.float32)
    print('Loaded cached attribution arrays:', attribution_file)
elif RERUN_ONLY:
    raise FileNotFoundError(
        f'Reuse-only mode requires a valid cached attribution file: {attribution_file}'
    )
else:
    n_evaluation = len(evaluation_patches)
    attribution_shape = evaluation_patches.shape

    saliency_attributions = np.empty(attribution_shape, dtype=np.float32)
    smoothgrad_attributions = np.empty(attribution_shape, dtype=np.float32)
    integrated_gradients_attributions = np.empty(attribution_shape, dtype=np.float32)
    gradcam_maps = np.empty((n_evaluation, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    lime_maps = np.empty((n_evaluation, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)

    for index in tqdm(range(n_evaluation), desc='Gradient and spatial explainers'):
        target_class = int(evaluation_predictions[index])
        image = evaluation_patches[index]
        local_random_generator = np.random.default_rng(SEED + index)

        saliency_attributions[index] = compute_saliency(image, target_class)
        smoothgrad_attributions[index] = compute_smoothgrad(
            image,
            target_class,
            SMOOTHGRAD_SAMPLES,
            SMOOTHGRAD_NOISE_STD,
            local_random_generator,
        )
        integrated_gradients_attributions[index] = compute_integrated_gradients(
            image,
            target_class,
            INTEGRATED_GRADIENTS_STEPS,
        )
        gradcam_maps[index] = compute_gradcam(image, target_class)
        lime_maps[index] = compute_lime(
            image,
            target_class,
            LIME_NUM_SAMPLES,
            random_seed=SEED + index,
        )

    background_generator = np.random.default_rng(SEED)
    background_indices = background_generator.choice(
        len(train_coordinates),
        size=min(SHAP_BACKGROUND_SIZE, len(train_coordinates)),
        replace=False,
    )
    shap_background = extract_patches(
        padded_normalized_cube,
        train_coordinates[background_indices],
        PATCH_SIZE,
    )
    shap_explainer = shap.GradientExplainer(logit_model, shap_background)

    shap_batches = []
    for start in tqdm(
        range(0, n_evaluation, SHAP_BATCH_SIZE),
        desc='SHAP',
    ):
        end = min(start + SHAP_BATCH_SIZE, n_evaluation)
        batch_values = shap_explainer.shap_values(evaluation_patches[start:end])
        shap_batches.append(select_target_shap_values(
            batch_values,
            evaluation_predictions[start:end],
            N_CLASSES,
        ))
    shap_attributions = np.concatenate(shap_batches, axis=0).astype(np.float32)

    np.savez_compressed(
        attribution_file,
        sample_ids=sample_ids.astype(str),
        saliency=saliency_attributions,
        smoothgrad=smoothgrad_attributions,
        integrated_gradients=integrated_gradients_attributions,
        shap=shap_attributions,
        gradcam=gradcam_maps,
        lime=lime_maps,
    )
    print('Saved attribution arrays:', attribution_file)

# Ensure that a SHAP explainer exists for the stability analysis.
if 'shap_explainer' not in globals():
    background_generator = np.random.default_rng(SEED)
    background_indices = background_generator.choice(
        len(train_coordinates),
        size=min(SHAP_BACKGROUND_SIZE, len(train_coordinates)),
        replace=False,
    )
    shap_background = extract_patches(
        padded_normalized_cube,
        train_coordinates[background_indices],
        PATCH_SIZE,
    )
    shap_explainer = shap.GradientExplainer(logit_model, shap_background)

"""## 12. Validation calibration for the performance-weighted consensus

"""

BASE_METHODS = ['Saliency', 'SmoothGrad', 'Integrated Gradients', 'SHAP', 'Grad-CAM', 'LIME']


# Estimate explainer-quality weights on a disjoint validation calibration set.
# These weights are never fitted on the test explanations.
validation_probabilities = model.predict(validation_sequence, verbose=0)
validation_predictions = np.argmax(validation_probabilities, axis=1)
correct_validation_indices = np.flatnonzero(validation_predictions == y_validation)
calibration_indices = balanced_stratified_selection(
    y_validation,
    correct_validation_indices,
    requested_size=N_CONSENSUS_CALIBRATION_SAMPLES,
    n_classes=N_CLASSES,
    seed=SEED + 1000,
)
calibration_coordinates = validation_coordinates[calibration_indices]
calibration_labels = y_validation[calibration_indices]
calibration_predictions = validation_predictions[calibration_indices]
calibration_patches = extract_patches(
    padded_normalized_cube,
    calibration_coordinates,
    PATCH_SIZE,
)


def calibration_deleted_batch(patch, importance_map):
    order = np.argsort(np.asarray(importance_map).ravel())[::-1]
    batch = np.repeat(patch[None, ...], len(DELETION_FRACTIONS), axis=0)
    for fraction_index, fraction in enumerate(DELETION_FRACTIONS):
        count = max(1, int(np.ceil(float(fraction) * importance_map.size)))
        rows, columns = np.unravel_index(order[:count], importance_map.shape)
        batch[fraction_index, rows, columns, :] = 0.0
    return batch


def compute_calibration_importance_maps(image, target_class, sample_seed):
    generator = np.random.default_rng(sample_seed)
    saliency = compute_saliency(image, target_class)
    smoothgrad = compute_smoothgrad(
        image, target_class, SMOOTHGRAD_SAMPLES,
        SMOOTHGRAD_NOISE_STD, generator,
    )
    integrated_gradients = compute_integrated_gradients(
        image, target_class, INTEGRATED_GRADIENTS_STEPS,
    )
    gradcam = compute_gradcam(image, target_class)
    lime_map = compute_lime(
        image, target_class, LIME_NUM_SAMPLES,
        random_seed=sample_seed,
    )
    shap_values = shap_explainer.shap_values(image[None, ...])
    shap_attribution = select_target_shap_values(
        shap_values, np.asarray([target_class]), N_CLASSES,
    )[0]
    return {
        'Saliency': np.sum(np.abs(saliency), axis=-1).astype(np.float32),
        'SmoothGrad': np.sum(np.abs(smoothgrad), axis=-1).astype(np.float32),
        'Integrated Gradients': np.sum(np.abs(integrated_gradients), axis=-1).astype(np.float32),
        'SHAP': np.sum(np.abs(shap_attribution), axis=-1).astype(np.float32),
        'Grad-CAM': np.abs(gradcam).astype(np.float32),
        'LIME': np.abs(lime_map).astype(np.float32),
    }


weight_path = OUTPUT_DIR / 'validation_explainer_weights.csv'
if REUSE_EXISTING_ATTRIBUTIONS and weight_path.exists():
    weight_table = pd.read_csv(weight_path)
    validation_explainer_weights = dict(zip(weight_table['method'], weight_table['weight']))
else:
    calibration_drops = {method_name: [] for method_name in BASE_METHODS}
    for sample_index in tqdm(range(len(calibration_patches)), desc='Validation weight calibration'):
        image = calibration_patches[sample_index]
        target_class = int(calibration_predictions[sample_index])
        original_probability = float(
            validation_probabilities[calibration_indices[sample_index], target_class]
        )
        maps = compute_calibration_importance_maps(
            image, target_class, SEED + 200_000 + sample_index,
        )
        for method_name, importance_map in maps.items():
            deleted = calibration_deleted_batch(image, importance_map)
            probabilities = model.predict(deleted, verbose=0)[:, target_class]
            calibration_drops[method_name].append(
                float(np.mean(original_probability - probabilities))
            )

    quality_scores = np.asarray([
        max(float(np.mean(calibration_drops[name])), 0.0)
        for name in BASE_METHODS
    ], dtype=np.float64)
    if quality_scores.sum() <= 1e-12:
        quality_scores = np.ones_like(quality_scores)
    quality_scores = quality_scores / quality_scores.sum()
    validation_explainer_weights = dict(zip(BASE_METHODS, quality_scores))
    weight_table = pd.DataFrame({
        'dataset': DATASET_KEY,
        'method': BASE_METHODS,
        'validation_aopc': [np.mean(calibration_drops[name]) for name in BASE_METHODS],
        'weight': [validation_explainer_weights[name] for name in BASE_METHODS],
        'n_calibration_samples': len(calibration_patches),
    })
    weight_table.to_csv(weight_path, index=False)

print(weight_table)

"""## 13. Consensus functions, WISCA, WISCA-H, and ablation study

"""

BASE_METHODS = [
    'Saliency',
    'SmoothGrad',
    'Integrated Gradients',
    'SHAP',
    'Grad-CAM',
    'LIME',
]

CONSENSUS_METHODS = [
    'Raw Mean',
    'Signed Scaled Mean',
    'Median',
    'Trimmed Mean',
    'Top-10% Voting',
    'Borda Rank',
    'Validation-Weighted Mean',
    'WISCA',
    'WISCA-H',
]

WISCA_ABLATION_METHODS = ['WISCA'] + [
    f'WISCA without {method_name}' for method_name in BASE_METHODS
]
WISCA_H_ABLATION_METHODS = ['WISCA-H'] + [
    f'WISCA-H without {method_name}' for method_name in BASE_METHODS
]


def wisca_scale(attribution: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    """Apply the scaling implemented by the original WISCA code.

    ConsensusWISCA.py fits MinMaxScaler to abs(attribution), then restores the
    original sign.  The normalization acts on attribution magnitudes and then restores the original sign.
    """
    attribution = np.asarray(attribution, dtype=np.float32)
    signs = np.sign(attribution)
    absolute = np.abs(attribution)
    minimum = float(np.min(absolute))
    maximum = float(np.max(absolute))
    if maximum - minimum < epsilon:
        return np.zeros_like(attribution, dtype=np.float32)
    scaled = (absolute - minimum) / (maximum - minimum)
    return (scaled * signs).astype(np.float32)


def wisca_classification_factor(probability: np.ndarray) -> np.ndarray:
    """Original WISCA parabolic correction factor."""
    probability = np.asarray(probability, dtype=np.float32)
    return 1.0 - 4.0 * probability * (1.0 - probability)


def normalize_method_maps(method_attributions):
    normalized = {}
    for method_name, values in method_attributions.items():
        values = np.asarray(values, dtype=np.float32)
        normalized_values = np.empty_like(values)
        for sample_index in range(len(values)):
            normalized_values[sample_index] = wisca_scale(values[sample_index])
        normalized[method_name] = normalized_values
    return normalized


def signed_rank_map(values):
    """Return percentile ranks of absolute importance with majority sign."""
    values = np.asarray(values, dtype=np.float32)
    flat = np.abs(values).reshape(values.shape[0], values.shape[1], -1)
    ranks = np.empty_like(flat)
    for method_index in range(flat.shape[0]):
        for sample_index in range(flat.shape[1]):
            order = np.argsort(flat[method_index, sample_index], kind='mergesort')
            rank = np.empty_like(order, dtype=np.float32)
            rank[order] = np.linspace(0.0, 1.0, len(order), dtype=np.float32)
            ranks[method_index, sample_index] = rank
    ranks = ranks.reshape(values.shape)
    majority_sign = np.sign(np.sum(np.sign(values), axis=0))
    return np.mean(ranks, axis=0) * majority_sign


def top_fraction_voting(values, top_fraction=0.10):
    values = np.asarray(values, dtype=np.float32)
    votes = np.zeros(values.shape[1:], dtype=np.float32)
    signed_votes = np.zeros(values.shape[1:], dtype=np.float32)
    n_pixels = values.shape[-2] * values.shape[-1]
    top_count = max(1, int(np.ceil(top_fraction * n_pixels)))
    for method_values in values:
        for sample_index in range(method_values.shape[0]):
            flat = np.abs(method_values[sample_index]).ravel()
            selected = np.argpartition(flat, -top_count)[-top_count:]
            mask = np.zeros(flat.size, dtype=np.float32)
            mask[selected] = 1.0
            mask = mask.reshape(method_values.shape[1:])
            votes[sample_index] += mask
            signed_votes[sample_index] += mask * np.sign(method_values[sample_index])
    vote_fraction = votes / float(values.shape[0])
    return vote_fraction * np.sign(signed_votes)


def compute_consensus_maps(
    method_attributions,
    explained_class_probabilities,
    validation_weights,
):
    """Compute the original local consensus functions, including WISCA."""
    method_names = list(method_attributions)
    raw_stack = np.stack([
        np.asarray(method_attributions[name], dtype=np.float32)
        for name in method_names
    ], axis=0)
    normalized = normalize_method_maps(method_attributions)
    normalized_stack = np.stack([normalized[name] for name in method_names], axis=0)

    sorted_stack = np.sort(normalized_stack, axis=0)
    trimmed = np.mean(sorted_stack[1:-1], axis=0)

    weight_vector = np.asarray([
        validation_weights.get(name, 0.0) for name in method_names
    ], dtype=np.float32)
    if weight_vector.sum() <= 1e-12:
        weight_vector = np.ones_like(weight_vector)
    weight_vector = weight_vector / weight_vector.sum()
    weight_shape = (len(method_names),) + (1,) * (normalized_stack.ndim - 1)

    n_samples = raw_stack.shape[1]
    factor_shape = (1, n_samples) + (1,) * (raw_stack.ndim - 2)
    confidence_factors = wisca_classification_factor(
        explained_class_probabilities
    ).reshape(factor_shape)

    return {
        'Raw Mean': np.mean(raw_stack, axis=0).astype(np.float32),
        'Signed Scaled Mean': np.mean(normalized_stack, axis=0).astype(np.float32),  # Local WISCA consensus (compatibility label)
        'Median': np.median(raw_stack, axis=0).astype(np.float32),
        'Trimmed Mean': trimmed.astype(np.float32),
        'Top-10% Voting': top_fraction_voting(raw_stack, 0.10).astype(np.float32),
        'Borda Rank': signed_rank_map(normalized_stack).astype(np.float32),
        'Validation-Weighted Mean': np.sum(
            normalized_stack * weight_vector.reshape(weight_shape), axis=0
        ).astype(np.float32),
        'WISCA': np.mean(
            normalized_stack * confidence_factors, axis=0
        ).astype(np.float32),
    }, normalized


def multiclass_confidence_margin(
    probabilities: np.ndarray,
    predicted_classes: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Return the top-1 versus top-2 probability margin for every patch."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    predicted_classes = np.asarray(predicted_classes, dtype=np.int64)

    if probabilities.ndim != 2:
        raise ValueError('probabilities must have shape (n_samples, n_classes).')
    if len(probabilities) != len(predicted_classes):
        raise ValueError('One predicted class is required for every probability vector.')

    sample_indices = np.arange(len(probabilities))
    predicted_probability = probabilities[sample_indices, predicted_classes]

    alternatives = probabilities.copy()
    alternatives[sample_indices, predicted_classes] = -np.inf
    runner_up_probability = np.max(alternatives, axis=1)

    margin = np.clip(
        predicted_probability - runner_up_probability,
        0.0,
        1.0,
    )

    return {
        'predicted_probability': predicted_probability.astype(np.float32),
        'runner_up_probability': runner_up_probability.astype(np.float32),
        'margin': margin.astype(np.float32),
    }


def compute_wisca_h(
    method_attributions,
    probabilities: np.ndarray,
    predicted_classes: np.ndarray,
    margin_power: float = 1.0,
    epsilon: float = 1e-12,
):
    """Compute hierarchical class-level WISCA using confidence-weighted patches.

    WISCA-H first averages the signed, normalized explainer maps inside each
    patch. It then aggregates the patch-level maps independently for each
    predicted class. A patch weight is the multiclass top-1/top-2 probability
    margin raised to ``margin_power``.
    """
    if not method_attributions:
        raise ValueError('method_attributions cannot be empty.')

    predicted_classes = np.asarray(predicted_classes, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    method_names = list(method_attributions)

    normalized = normalize_method_maps(method_attributions)
    normalized_stack = np.stack(
        [normalized[name] for name in method_names],
        axis=0,
    ).astype(np.float32)
    local_scaled_mean = np.mean(normalized_stack, axis=0).astype(np.float32)

    margin_information = multiclass_confidence_margin(
        probabilities,
        predicted_classes,
    )
    raw_reliability = np.power(
        margin_information['margin'],
        margin_power,
    ).astype(np.float32)
    # A tiny floor preserves an equal-weight fallback when all margins are zero.
    patch_reliability = np.maximum(raw_reliability, epsilon).astype(np.float32)

    n_classes = probabilities.shape[1]
    map_shape = local_scaled_mean.shape[1:]
    class_weighted_sums = np.zeros((n_classes,) + map_shape, dtype=np.float32)
    class_weight_sums = np.zeros(n_classes, dtype=np.float32)
    class_unweighted_sums = np.zeros((n_classes,) + map_shape, dtype=np.float32)
    class_sample_counts = np.zeros(n_classes, dtype=np.int32)
    class_wisca_maps = np.full((n_classes,) + map_shape, np.nan, dtype=np.float32)
    class_unweighted_maps = np.full((n_classes,) + map_shape, np.nan, dtype=np.float32)
    normalized_patch_weights = np.zeros(len(predicted_classes), dtype=np.float32)

    for class_id in np.unique(predicted_classes):
        class_id = int(class_id)
        class_indices = np.flatnonzero(predicted_classes == class_id)
        class_maps = local_scaled_mean[class_indices]
        class_weights = patch_reliability[class_indices]

        weighted_sum = np.tensordot(
            class_weights,
            class_maps,
            axes=(0, 0),
        ).astype(np.float32)
        weight_sum = float(np.sum(class_weights))

        class_weighted_sums[class_id] = weighted_sum
        class_weight_sums[class_id] = weight_sum
        class_unweighted_sums[class_id] = np.sum(class_maps, axis=0)
        class_sample_counts[class_id] = len(class_indices)
        class_wisca_maps[class_id] = weighted_sum / max(weight_sum, epsilon)
        class_unweighted_maps[class_id] = np.mean(class_maps, axis=0)
        normalized_patch_weights[class_indices] = class_weights / max(weight_sum, epsilon)

    sample_wisca_maps = class_wisca_maps[predicted_classes].astype(np.float32)
    sample_unweighted_maps = class_unweighted_maps[predicted_classes].astype(np.float32)

    return {
        'method_names': method_names,
        'normalized_attributions': normalized,
        'local_scaled_mean': local_scaled_mean,
        'predicted_probability': margin_information['predicted_probability'],
        'runner_up_probability': margin_information['runner_up_probability'],
        'confidence_margin': margin_information['margin'],
        'raw_patch_reliability': raw_reliability,
        'patch_reliability': patch_reliability,
        'normalized_patch_weights': normalized_patch_weights,
        'class_weighted_sums': class_weighted_sums,
        'class_weight_sums': class_weight_sums,
        'class_unweighted_sums': class_unweighted_sums,
        'class_sample_counts': class_sample_counts,
        'class_wisca_maps': class_wisca_maps,
        'class_unweighted_maps': class_unweighted_maps,
        'sample_wisca_maps': sample_wisca_maps,
        'sample_unweighted_maps': sample_unweighted_maps,
    }


def replace_wisca_h_patch_contribution(
    wisca_h_result: Mapping[str, np.ndarray],
    sample_index: int,
    class_id: int,
    perturbed_local_map: np.ndarray,
    perturbed_weight: float,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Replace one patch in a precomputed WISCA-H class aggregate."""
    original_weight = float(wisca_h_result['patch_reliability'][sample_index])
    original_local_map = wisca_h_result['local_scaled_mean'][sample_index]
    original_weighted_sum = wisca_h_result['class_weighted_sums'][class_id]
    original_weight_sum = float(wisca_h_result['class_weight_sums'][class_id])

    perturbed_weighted_sum = (
        original_weighted_sum
        - original_weight * original_local_map
        + perturbed_weight * perturbed_local_map
    )
    perturbed_weight_sum = original_weight_sum - original_weight + perturbed_weight
    return (
        perturbed_weighted_sum / max(perturbed_weight_sum, epsilon)
    ).astype(np.float32)


explained_class_probabilities = evaluation_probabilities[
    np.arange(len(evaluation_predictions)), evaluation_predictions,
].astype(np.float32)

signed_spatial_maps = {
    'Saliency': np.sum(saliency_attributions, axis=-1).astype(np.float32),
    'SmoothGrad': np.sum(smoothgrad_attributions, axis=-1).astype(np.float32),
    'Integrated Gradients': np.sum(integrated_gradients_attributions, axis=-1).astype(np.float32),
    'SHAP': np.sum(shap_attributions, axis=-1).astype(np.float32),
    'Grad-CAM': gradcam_maps.astype(np.float32),
    'LIME': lime_maps.astype(np.float32),
}

consensus_signed_maps, normalized_spatial_maps = compute_consensus_maps(
    signed_spatial_maps,
    explained_class_probabilities,
    validation_explainer_weights,
)
wisca_spatial = consensus_signed_maps['WISCA']

wisca_h_results = compute_wisca_h(
    signed_spatial_maps,
    evaluation_probabilities,
    evaluation_predictions,
    margin_power=WISCA_H_MARGIN_POWER,
)
wisca_h_spatial = wisca_h_results['sample_wisca_maps']
consensus_signed_maps['WISCA-H'] = wisca_h_spatial

wisca_h_weights = evaluation_metadata.copy()
wisca_h_weights['runner_up_probability'] = wisca_h_results['runner_up_probability']
wisca_h_weights['confidence_margin'] = wisca_h_results['confidence_margin']
wisca_h_weights['raw_patch_reliability'] = wisca_h_results['raw_patch_reliability']
wisca_h_weights['normalized_class_weight'] = wisca_h_results['normalized_patch_weights']
wisca_h_weights.to_csv(OUTPUT_DIR / 'wisca_h_patch_weights.csv', index=False)

# Complete leave-one-explainer-out ablation for WISCA-H. Each variant is
# recomputed from the same evaluation cohort, class assignments, and confidence
# margins, but excludes one base explainer before the local and class-level
# aggregation stages.
wisca_h_ablation_results = {'WISCA-H': wisca_h_results}
wisca_h_ablation_maps = {'WISCA-H': wisca_h_spatial}
for omitted_method in BASE_METHODS:
    remaining = {
        name: values for name, values in signed_spatial_maps.items()
        if name != omitted_method
    }
    ablation_name = f'WISCA-H without {omitted_method}'
    ablated_result = compute_wisca_h(
        remaining,
        evaluation_probabilities,
        evaluation_predictions,
        margin_power=WISCA_H_MARGIN_POWER,
    )
    wisca_h_ablation_results[ablation_name] = ablated_result
    wisca_h_ablation_maps[ablation_name] = ablated_result['sample_wisca_maps']

wisca_ablation_maps = {'WISCA': wisca_spatial}
for omitted_method in BASE_METHODS:
    remaining = {
        name: values for name, values in signed_spatial_maps.items()
        if name != omitted_method
    }
    remaining_weights = {
        name: validation_explainer_weights[name] for name in remaining
    }
    ablated_maps, _ = compute_consensus_maps(
        remaining, explained_class_probabilities, remaining_weights,
    )
    wisca_ablation_maps[f'WISCA without {omitted_method}'] = ablated_maps['WISCA']

voxel_methods = {
    'Saliency': saliency_attributions,
    'SmoothGrad': smoothgrad_attributions,
    'Integrated Gradients': integrated_gradients_attributions,
    'SHAP': shap_attributions,
}
voxel_weights = {name: validation_explainer_weights[name] for name in voxel_methods}
voxel_consensus_maps, _ = compute_consensus_maps(
    voxel_methods, explained_class_probabilities, voxel_weights,
)
wisca_voxel = voxel_consensus_maps['WISCA']
wisca_h_voxel_results = compute_wisca_h(
    voxel_methods,
    evaluation_probabilities,
    evaluation_predictions,
    margin_power=WISCA_H_MARGIN_POWER,
)
wisca_h_voxel = wisca_h_voxel_results['sample_wisca_maps']

# Absolute maps are used only to rank pixels during quantitative evaluation.
evaluation_maps = {
    'Saliency': np.sum(np.abs(saliency_attributions), axis=-1).astype(np.float32),
    'SmoothGrad': np.sum(np.abs(smoothgrad_attributions), axis=-1).astype(np.float32),
    'Integrated Gradients': np.sum(np.abs(integrated_gradients_attributions), axis=-1).astype(np.float32),
    'SHAP': np.sum(np.abs(shap_attributions), axis=-1).astype(np.float32),
    'Grad-CAM': np.abs(gradcam_maps).astype(np.float32),
    'LIME': np.abs(lime_maps).astype(np.float32),
}
evaluation_maps.update({
    name: np.abs(values).astype(np.float32)
    for name, values in consensus_signed_maps.items()
})
evaluation_maps.update({
    name: np.abs(values).astype(np.float32)
    for name, values in wisca_ablation_maps.items()
    if name != 'WISCA'
})
evaluation_maps.update({
    name: np.abs(values).astype(np.float32)
    for name, values in wisca_h_ablation_maps.items()
    if name != 'WISCA-H'
})

METHOD_ORDER = (
    BASE_METHODS
    + CONSENSUS_METHODS
    + [
        method_name for method_name in WISCA_ABLATION_METHODS
        if method_name != 'WISCA'
    ]
    + [
        method_name for method_name in WISCA_H_ABLATION_METHODS
        if method_name != 'WISCA-H'
    ]
)

print('Consensus methods:', CONSENSUS_METHODS)
print('WISCA-H ablation methods:', WISCA_H_ABLATION_METHODS)
print('Validation weights:', validation_explainer_weights)
print('WISCA-H class sample counts:', wisca_h_results['class_sample_counts'])

np.savez_compressed(
    OUTPUT_DIR / 'wisca_and_spatial_maps.npz',
    sample_ids=sample_ids.astype(str),
    wisca_spatial=wisca_spatial,
    wisca_voxel=wisca_voxel,
    wisca_h_spatial=wisca_h_spatial,
    wisca_h_voxel=wisca_h_voxel,
    wisca_h_class_maps=wisca_h_results['class_wisca_maps'],
    wisca_h_unweighted_class_maps=wisca_h_results['class_unweighted_maps'],
    wisca_h_confidence_margin=wisca_h_results['confidence_margin'],
    wisca_h_normalized_patch_weights=wisca_h_results['normalized_patch_weights'],
    **{
        'consensus_' + name.lower().replace(' ', '_').replace('-', '_'): values
        for name, values in consensus_signed_maps.items()
    },
    **{
        'wisca_h_ablation_' + name.lower().replace(' ', '_').replace('-', '_'): values
        for name, values in wisca_h_ablation_maps.items()
    },
    **{
        'map_' + method_name.lower().replace(' ', '_').replace('-', '_'):
        values
        for method_name, values in evaluation_maps.items()
    },
)

sample_index = 0
original_rgb = percentile_scale(
    evaluation_original_patches[sample_index][:, :, rgb_bands]
)

# Original patch, individual explanation methods, and WISCA-H.
figure, axes = plt.subplots(2, 4, figsize=(19, 10))
axes = axes.ravel()

axes[0].imshow(original_rgb)
axes[0].set_title(
    'Original HSI patch\n'
    f'True: {MODEL_CLASS_NAMES[evaluation_labels[sample_index]]}\n'
    f'Predicted: {MODEL_CLASS_NAMES[evaluation_predictions[sample_index]]}'
)
axes[0].axis('off')

individual_display_methods = BASE_METHODS + ['WISCA-H']
for axis, method_name in zip(axes[1:], individual_display_methods):
    if method_name in consensus_signed_maps:
        map_values = consensus_signed_maps[method_name][sample_index]
    else:
        map_values = signed_spatial_maps[method_name][sample_index]

    limit = float(np.max(np.abs(map_values)))
    if limit < 1e-12:
        limit = 1.0

    axis.imshow(original_rgb)
    axis.imshow(
        map_values,
        cmap='seismic',
        alpha=0.55,
        vmin=-limit,
        vmax=limit,
    )
    axis.set_title(method_name)
    axis.axis('off')

for axis in axes[1 + len(individual_display_methods):]:
    axis.axis('off')

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / 'explanation_comparison.png',
    dpi=300,
    bbox_inches='tight',
)
#plt.show()

# Original patch and all consensus functions, including WISCA-H.
n_panels = 1 + len(CONSENSUS_METHODS)
n_columns = 5
n_rows = int(np.ceil(n_panels / n_columns))
figure, axes = plt.subplots(n_rows, n_columns, figsize=(24, 5.5 * n_rows))
axes = np.asarray(axes).ravel()

axes[0].imshow(original_rgb)
axes[0].set_title(
    'Original HSI patch\n'
    f'True: {MODEL_CLASS_NAMES[evaluation_labels[sample_index]]}\n'
    f'Predicted: {MODEL_CLASS_NAMES[evaluation_predictions[sample_index]]}'
)
axes[0].axis('off')

for axis, method_name in zip(axes[1:], CONSENSUS_METHODS):
    map_values = consensus_signed_maps[method_name][sample_index]

    limit = float(np.max(np.abs(map_values)))
    if limit < 1e-12:
        limit = 1.0

    axis.imshow(original_rgb)
    axis.imshow(
        map_values,
        cmap='seismic',
        alpha=0.55,
        vmin=-limit,
        vmax=limit,
    )
    axis.set_title(method_name)
    axis.axis('off')

for axis in axes[n_panels:]:
    axis.axis('off')

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / 'consensus_explanation_comparison.png',
    dpi=300,
    bbox_inches='tight',
)
#plt.show()

"""## 13. Deletion faithfulness and AOPC

"""

def bootstrap_mean_confidence_interval(
    values: np.ndarray,
    repetitions: int = BOOTSTRAP_REPETITIONS,
    confidence_level: float = 0.95,
    seed: int = SEED,
) -> Tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    random_generator = np.random.default_rng(seed)
    bootstrap_means = np.empty(repetitions, dtype=np.float64)
    chunk_size = min(1000, repetitions)
    for start in range(0, repetitions, chunk_size):
        end = min(start + chunk_size, repetitions)
        sampled_indices = random_generator.integers(
            0,
            len(values),
            size=(end - start, len(values)),
        )
        bootstrap_means[start:end] = values[sampled_indices].mean(axis=1)
    alpha = 1.0 - confidence_level
    return (
        float(np.quantile(bootstrap_means, alpha / 2.0)),
        float(np.quantile(bootstrap_means, 1.0 - alpha / 2.0)),
    )


def build_deleted_batch(
    patch: np.ndarray,
    importance_map: np.ndarray,
    fractions: np.ndarray,
) -> np.ndarray:
    flat_order = np.argsort(np.asarray(importance_map).ravel())[::-1]
    n_pixels = importance_map.size
    deleted_patches = np.repeat(patch[None, ...], len(fractions), axis=0)

    for fraction_index, fraction in enumerate(fractions):
        n_deleted = max(1, int(np.ceil(float(fraction) * n_pixels)))
        selected = flat_order[:n_deleted]
        rows, columns = np.unravel_index(selected, importance_map.shape)
        # Zero in normalized space is the training-set mean spectrum.
        deleted_patches[fraction_index, rows, columns, :] = 0.0
    return deleted_patches


def evaluate_deletion_method(
    method_name: str,
    method_maps: np.ndarray,
) -> pd.DataFrame:
    records: List[dict] = []

    for chunk_start in tqdm(
        range(0, len(evaluation_patches), DELETION_CHUNK_SIZE),
        desc=f'Deletion: {method_name}',
        leave=False,
    ):
        chunk_end = min(chunk_start + DELETION_CHUNK_SIZE, len(evaluation_patches))
        batch_list = []
        metadata_list = []

        for sample_index in range(chunk_start, chunk_end):
            deleted_batch = build_deleted_batch(
                evaluation_patches[sample_index],
                method_maps[sample_index],
                DELETION_FRACTIONS,
            )
            batch_list.append(deleted_batch)
            metadata_list.extend([
                (sample_index, float(fraction))
                for fraction in DELETION_FRACTIONS
            ])

        predictions = model.predict(
            np.concatenate(batch_list, axis=0),
            batch_size=128,
            verbose=0,
        )

        for prediction, (sample_index, fraction) in zip(predictions, metadata_list):
            target_class = int(evaluation_predictions[sample_index])
            original_probability = float(explained_class_probabilities[sample_index])
            perturbed_probability = float(prediction[target_class])
            records.append({
                'dataset': DATASET_KEY,
                'sample_id': sample_ids[sample_index],
                'method': method_name,
                'deleted_fraction': fraction,
                'original_probability': original_probability,
                'perturbed_probability': perturbed_probability,
                'probability_drop': original_probability - perturbed_probability,
            })

    return pd.DataFrame(records)


def evaluate_random_deletion() -> pd.DataFrame:
    random_generator = np.random.default_rng(SEED + 10_000)
    records: List[dict] = []
    n_pixels = PATCH_SIZE * PATCH_SIZE

    for sample_index in tqdm(range(len(evaluation_patches)), desc='Random deletion baseline'):
        batches = []
        metadata = []

        for repeat_index in range(RANDOM_BASELINE_REPEATS):
            random_map = random_generator.random((PATCH_SIZE, PATCH_SIZE))
            batches.append(build_deleted_batch(
                evaluation_patches[sample_index],
                random_map,
                DELETION_FRACTIONS,
            ))
            metadata.extend([
                (repeat_index, float(fraction))
                for fraction in DELETION_FRACTIONS
            ])

        predictions = model.predict(
            np.concatenate(batches, axis=0),
            batch_size=128,
            verbose=0,
        )
        target_class = int(evaluation_predictions[sample_index])
        original_probability = float(explained_class_probabilities[sample_index])

        for prediction, (repeat_index, fraction) in zip(predictions, metadata):
            perturbed_probability = float(prediction[target_class])
            records.append({
                'dataset': DATASET_KEY,
                'sample_id': sample_ids[sample_index],
                'repeat': repeat_index,
                'deleted_fraction': fraction,
                'original_probability': original_probability,
                'perturbed_probability': perturbed_probability,
                'probability_drop': original_probability - perturbed_probability,
            })

    return pd.DataFrame(records)

deletion_detailed_path = OUTPUT_DIR / 'deletion_curves_detailed.csv'
deletion_by_sample_path = OUTPUT_DIR / 'deletion_aopc_by_sample.csv'
random_deletion_path = OUTPUT_DIR / 'random_deletion_detailed.csv'

if deletion_detailed_path.exists():
    deletion_detailed = pd.read_csv(deletion_detailed_path)
else:
    deletion_detailed = pd.DataFrame()

expected_rows_per_method = len(evaluation_patches) * len(DELETION_FRACTIONS)
complete_methods = set()
if not deletion_detailed.empty and 'method' in deletion_detailed.columns:
    method_row_counts = deletion_detailed.groupby('method').size()
    complete_methods = set(
        method_row_counts[method_row_counts >= expected_rows_per_method].index
    )
    # Remove incomplete method results before recomputing them.
    deletion_detailed = deletion_detailed[
        deletion_detailed['method'].isin(complete_methods)
    ].copy()

missing_methods = [
    method_name for method_name in METHOD_ORDER
    if method_name not in complete_methods
]

if missing_methods:
    print('Computing missing deletion methods:', missing_methods)
    new_frames = [
        evaluate_deletion_method(method_name, evaluation_maps[method_name])
        for method_name in missing_methods
    ]
    deletion_detailed = pd.concat(
        [deletion_detailed] + new_frames,
        ignore_index=True,
    )
    deletion_detailed.to_csv(deletion_detailed_path, index=False)
else:
    print('Loaded complete existing deletion results.')

if random_deletion_path.exists():
    random_deletion = pd.read_csv(random_deletion_path)
else:
    random_deletion = evaluate_random_deletion()
    random_deletion.to_csv(random_deletion_path, index=False)

random_aopc = (
    random_deletion.groupby(['dataset', 'sample_id'])['probability_drop']
    .mean()
    .rename('random_aopc')
    .reset_index()
)

deletion_by_sample = (
    deletion_detailed.groupby(['dataset', 'sample_id', 'method'])['probability_drop']
    .mean()
    .rename('aopc')
    .reset_index()
    .merge(random_aopc, on=['dataset', 'sample_id'], how='left')
)
delete_duplicate_mask = deletion_by_sample.duplicated(
    ['dataset', 'sample_id', 'method'],
    keep='last',
)
if delete_duplicate_mask.any():
    deletion_by_sample = deletion_by_sample.loc[~delete_duplicate_mask].copy()

deletion_by_sample['random_adjusted_aopc'] = (
    deletion_by_sample['aopc'] - deletion_by_sample['random_aopc']
)
deletion_by_sample.to_csv(deletion_by_sample_path, index=False)

print(deletion_by_sample.head())

deletion_summary_records = []
for method_name, group in deletion_by_sample.groupby('method'):
    aopc_low, aopc_high = bootstrap_mean_confidence_interval(group['aopc'].to_numpy())
    adjusted_low, adjusted_high = bootstrap_mean_confidence_interval(
        group['random_adjusted_aopc'].to_numpy()
    )
    deletion_summary_records.append({
        'dataset': DATASET_KEY,
        'method': method_name,
        'n_samples': group['sample_id'].nunique(),
        'aopc_mean': group['aopc'].mean(),
        'aopc_median': group['aopc'].median(),
        'aopc_std': group['aopc'].std(ddof=1),
        'aopc_ci95_low': aopc_low,
        'aopc_ci95_high': aopc_high,
        'random_adjusted_aopc_mean': group['random_adjusted_aopc'].mean(),
        'random_adjusted_aopc_ci95_low': adjusted_low,
        'random_adjusted_aopc_ci95_high': adjusted_high,
    })

deletion_summary = pd.DataFrame(deletion_summary_records)
deletion_summary.to_csv(OUTPUT_DIR / 'deletion_aopc_summary.csv', index=False)
print(deletion_summary.sort_values('aopc_mean', ascending=False))

mean_deletion_curves = (
    deletion_detailed.groupby(['method', 'deleted_fraction'])['probability_drop']
    .mean()
    .reset_index()
)

# Show only consensus functions in the deletion faithfulness curves.
plt.figure(figsize=(13, 8))
for method_name in CONSENSUS_METHODS:
    method_curve = mean_deletion_curves[
        mean_deletion_curves['method'] == method_name
    ]
    plt.plot(
        method_curve['deleted_fraction'],
        method_curve['probability_drop'],
        marker='o',
        linewidth=1.8,
        label=method_name,
    )
plt.xlabel('Deleted pixel fraction')
plt.ylabel('Mean probability drop')
plt.title('Deletion faithfulness curves for consensus functions')
plt.grid(alpha=0.3)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / 'deletion_faithfulness_curves.png',
    dpi=300,
    bbox_inches='tight',
)
#plt.show()

# Show only consensus functions in the AOPC comparison.
ordered_summary = (
    deletion_summary.set_index('method')
    .reindex(CONSENSUS_METHODS)
    .dropna(subset=['aopc_mean'])
    .reset_index()
)
errors = np.vstack([
    ordered_summary['aopc_mean'] - ordered_summary['aopc_ci95_low'],
    ordered_summary['aopc_ci95_high'] - ordered_summary['aopc_mean'],
])

plt.figure(figsize=(14, 6))
plt.bar(
    ordered_summary['method'],
    ordered_summary['aopc_mean'],
    yerr=errors,
    capsize=4,
)
plt.ylabel('Deletion AOPC')
plt.title('Deletion AOPC of consensus functions with 95% bootstrap confidence intervals')
plt.xticks(rotation=55, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / 'deletion_aopc_comparison.png',
    dpi=300,
    bbox_inches='tight',
)
#plt.show()

"""## 14. Explanation stability

"""

def spatial_maps_for_single_patch(
    image: np.ndarray,
    target_class: int,
    sample_seed: int,
    sample_index: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], float]:
    """Compute base and consensus maps for one perturbed patch.

    The perturbed WISCA-H map is obtained by replacing only the current
    patch contribution in its original class-level weighted aggregate.
    """
    local_generator = np.random.default_rng(sample_seed)
    saliency = compute_saliency(image, target_class)
    smoothgrad = compute_smoothgrad(
        image, target_class, SMOOTHGRAD_SAMPLES,
        SMOOTHGRAD_NOISE_STD, local_generator,
    )
    integrated_gradients = compute_integrated_gradients(
        image, target_class, INTEGRATED_GRADIENTS_STEPS,
    )
    gradcam = compute_gradcam(image, target_class)
    lime_map = compute_lime(
        image, target_class, LIME_NUM_SAMPLES,
        random_seed=sample_seed,
    )
    shap_values = shap_explainer.shap_values(image[None, ...])
    shap_attribution = select_target_shap_values(
        shap_values, np.asarray([target_class]), N_CLASSES,
    )[0]

    signed_maps = {
        'Saliency': np.sum(saliency, axis=-1).astype(np.float32),
        'SmoothGrad': np.sum(smoothgrad, axis=-1).astype(np.float32),
        'Integrated Gradients': np.sum(integrated_gradients, axis=-1).astype(np.float32),
        'SHAP': np.sum(shap_attribution, axis=-1).astype(np.float32),
        'Grad-CAM': gradcam.astype(np.float32),
        'LIME': lime_map.astype(np.float32),
    }
    importance_maps = {
        'Saliency': np.sum(np.abs(saliency), axis=-1).astype(np.float32),
        'SmoothGrad': np.sum(np.abs(smoothgrad), axis=-1).astype(np.float32),
        'Integrated Gradients': np.sum(np.abs(integrated_gradients), axis=-1).astype(np.float32),
        'SHAP': np.sum(np.abs(shap_attribution), axis=-1).astype(np.float32),
        'Grad-CAM': np.abs(gradcam).astype(np.float32),
        'LIME': np.abs(lime_map).astype(np.float32),
    }

    probability_vector = model.predict(image[None, ...], verbose=0)[0]
    probability = float(probability_vector[target_class])
    consensus_maps, _ = compute_consensus_maps(
        {name: values[None, ...] for name, values in signed_maps.items()},
        np.asarray([probability], dtype=np.float32),
        validation_explainer_weights,
    )
    for name, values in consensus_maps.items():
        importance_maps[name] = np.abs(values[0]).astype(np.float32)

    # Recompute the hierarchical class map after replacing this patch only.
    margin_information = multiclass_confidence_margin(
        probability_vector[None, ...],
        np.asarray([target_class], dtype=np.int64),
    )
    perturbed_weight = max(
        float(margin_information['margin'][0]) ** WISCA_H_MARGIN_POWER,
        1e-12,
    )
    class_id = int(evaluation_predictions[sample_index])

    perturbed_wisca_h = replace_wisca_h_patch_contribution(
        wisca_h_results,
        sample_index,
        class_id,
        consensus_maps['Signed Scaled Mean'][0],
        perturbed_weight,
    )
    importance_maps['WISCA-H'] = np.abs(perturbed_wisca_h).astype(np.float32)

    for omitted_method in BASE_METHODS:
        remaining = {
            name: values[None, ...] for name, values in signed_maps.items()
            if name != omitted_method
        }
        remaining_weights = {
            name: validation_explainer_weights[name] for name in remaining
        }
        ablated, _ = compute_consensus_maps(
            remaining,
            np.asarray([probability], dtype=np.float32),
            remaining_weights,
        )

        wisca_name = f'WISCA without {omitted_method}'
        importance_maps[wisca_name] = np.abs(
            ablated['WISCA'][0]
        ).astype(np.float32)

        wisca_h_name = f'WISCA-H without {omitted_method}'
        perturbed_wisca_h_ablation = replace_wisca_h_patch_contribution(
            wisca_h_ablation_results[wisca_h_name],
            sample_index,
            class_id,
            ablated['Signed Scaled Mean'][0],
            perturbed_weight,
        )
        importance_maps[wisca_h_name] = np.abs(
            perturbed_wisca_h_ablation
        ).astype(np.float32)

    return signed_maps, importance_maps, probability


def stable_spearman(first_map: np.ndarray, second_map: np.ndarray) -> float:
    first = np.asarray(first_map).ravel()
    second = np.asarray(second_map).ravel()
    correlation = spearmanr(first, second).correlation
    if np.isnan(correlation):
        return 1.0 if np.allclose(first, second) else 0.0
    return float(correlation)


def top_fraction_jaccard(first_map, second_map, top_fraction):
    first = np.asarray(first_map).ravel()
    second = np.asarray(second_map).ravel()
    top_count = max(1, int(np.ceil(top_fraction * len(first))))
    first_indices = set(np.argpartition(first, -top_count)[-top_count:].tolist())
    second_indices = set(np.argpartition(second, -top_count)[-top_count:].tolist())
    union = first_indices | second_indices
    return len(first_indices & second_indices) / len(union) if union else 1.0

stability_detailed_path = OUTPUT_DIR / 'stability_detailed.csv'

if RESUME_STABILITY and stability_detailed_path.exists():
    existing_stability = pd.read_csv(stability_detailed_path)
else:
    existing_stability = pd.DataFrame()

completed_pairs = set()
if not existing_stability.empty:
    completion_counts = (
        existing_stability.groupby(['sample_id', 'method'])['perturbation_index']
        .nunique()
    )
    completed_pairs = set(
        completion_counts[
            completion_counts >= STABILITY_PERTURBATIONS
        ].index.tolist()
    )
    keep_mask = [
        (sample_id, method_name) in completed_pairs
        for sample_id, method_name in zip(
            existing_stability['sample_id'],
            existing_stability['method'],
        )
    ]
    existing_stability = existing_stability.loc[keep_mask].copy()

stability_records = existing_stability.to_dict('records')

for sample_index in tqdm(range(len(evaluation_patches)), desc='Stability evaluation'):
    sample_id = sample_ids[sample_index]
    missing_methods = [
        method_name for method_name in METHOD_ORDER
        if (sample_id, method_name) not in completed_pairs
    ]
    if not missing_methods:
        continue

    target_class = int(evaluation_predictions[sample_index])
    original_patch = evaluation_patches[sample_index]
    accepted = 0
    attempts = 0
    random_generator = np.random.default_rng(SEED + 50_000 + sample_index)

    while accepted < STABILITY_PERTURBATIONS and attempts < STABILITY_MAX_ATTEMPTS:
        attempts += 1
        noise = random_generator.normal(
            0.0,
            STABILITY_NOISE_STD,
            original_patch.shape,
        ).astype(np.float32)
        perturbed_patch = original_patch + noise
        perturbed_probabilities = model.predict(
            perturbed_patch[None, ...],
            verbose=0,
        )[0]
        perturbed_prediction = int(np.argmax(perturbed_probabilities))

        if perturbed_prediction != target_class:
            continue

        _, perturbed_maps, perturbed_probability = spatial_maps_for_single_patch(
            perturbed_patch,
            target_class,
            sample_seed=SEED + sample_index * 100 + accepted,
            sample_index=sample_index,
        )

        for method_name in missing_methods:
            original_map = evaluation_maps[method_name][sample_index]
            perturbed_map = perturbed_maps[method_name]
            stability_records.append({
                'dataset': DATASET_KEY,
                'sample_id': sample_id,
                'method': method_name,
                'perturbation_index': accepted,
                'spearman': stable_spearman(original_map, perturbed_map),
                'top10_jaccard': top_fraction_jaccard(
                    original_map,
                    perturbed_map,
                    STABILITY_TOP_FRACTION,
                ),
                'original_probability': float(explained_class_probabilities[sample_index]),
                'perturbed_probability': perturbed_probability,
                'noise_std': STABILITY_NOISE_STD,
            })

        accepted += 1

    if accepted < STABILITY_PERTURBATIONS:
        print(
            f'Warning: sample {sample_id} produced only {accepted} stable perturbations.'
        )

    if (sample_index + 1) % 10 == 0:
        pd.DataFrame(stability_records).to_csv(stability_detailed_path, index=False)

stability_detailed = pd.DataFrame(stability_records)
stability_detailed.to_csv(stability_detailed_path, index=False)

stability_by_sample = (
    stability_detailed.groupby(['dataset', 'sample_id', 'method'])[
        ['spearman', 'top10_jaccard']
    ]
    .mean()
    .reset_index()
)
stability_by_sample.to_csv(OUTPUT_DIR / 'stability_by_sample.csv', index=False)

print(stability_by_sample.head())

stability_summary_records = []
for method_name, group in stability_by_sample.groupby('method'):
    spearman_low, spearman_high = bootstrap_mean_confidence_interval(
        group['spearman'].to_numpy()
    )
    jaccard_low, jaccard_high = bootstrap_mean_confidence_interval(
        group['top10_jaccard'].to_numpy()
    )
    stability_summary_records.append({
        'dataset': DATASET_KEY,
        'method': method_name,
        'n_samples': group['sample_id'].nunique(),
        'spearman_mean': group['spearman'].mean(),
        'spearman_median': group['spearman'].median(),
        'spearman_std': group['spearman'].std(ddof=1),
        'spearman_ci95_low': spearman_low,
        'spearman_ci95_high': spearman_high,
        'top10_jaccard_mean': group['top10_jaccard'].mean(),
        'top10_jaccard_median': group['top10_jaccard'].median(),
        'top10_jaccard_std': group['top10_jaccard'].std(ddof=1),
        'top10_jaccard_ci95_low': jaccard_low,
        'top10_jaccard_ci95_high': jaccard_high,
    })

stability_summary = pd.DataFrame(stability_summary_records)
stability_summary.to_csv(OUTPUT_DIR / 'stability_summary.csv', index=False)
print(stability_summary.sort_values('spearman_mean', ascending=False))

# Publication figures compare only WISCA and the other consensus functions.
ordered_stability = stability_summary[
    stability_summary['method'].isin(CONSENSUS_METHODS)
].copy()
ordered_stability['method'] = pd.Categorical(
    ordered_stability['method'],
    categories=CONSENSUS_METHODS,
    ordered=True,
)
ordered_stability = ordered_stability.sort_values('method')

for metric, low_column, high_column, ylabel, title, filename in [
    (
        'spearman_mean',
        'spearman_ci95_low',
        'spearman_ci95_high',
        'Mean Spearman correlation',
        'Consensus-function stability: Spearman correlation',
        'stability_spearman.png',
    ),
    (
        'top10_jaccard_mean',
        'top10_jaccard_ci95_low',
        'top10_jaccard_ci95_high',
        'Mean top-10% Jaccard index',
        'Consensus-function consistency: top-10% Jaccard index',
        'stability_jaccard.png',
    ),
]:
    errors = np.vstack([
        ordered_stability[metric] - ordered_stability[low_column],
        ordered_stability[high_column] - ordered_stability[metric],
    ])
    plt.figure(figsize=(14, 6))
    plt.bar(
        ordered_stability['method'].astype(str),
        ordered_stability[metric],
        yerr=errors,
        capsize=4,
    )
    plt.ylabel(ylabel)
    plt.title(title + ' with 95% bootstrap confidence intervals')
    plt.xticks(rotation=55, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=300, bbox_inches='tight')
    #plt.show()

"""## 15. Combined Q1 tables and WISCA/WISCA-H ablation results

"""

metrics_summary = deletion_summary.merge(
    stability_summary,
    on=['dataset', 'method', 'n_samples'],
    how='outer',
)
metrics_summary.to_csv(OUTPUT_DIR / 'xai_quantitative_metrics_summary.csv', index=False)

consensus_summary = metrics_summary[
    metrics_summary['method'].isin(CONSENSUS_METHODS)
].copy()
consensus_summary['method'] = pd.Categorical(
    consensus_summary['method'], categories=CONSENSUS_METHODS, ordered=True,
)
consensus_summary = consensus_summary.sort_values('method')
consensus_summary.to_csv(OUTPUT_DIR / 'consensus_metrics_summary.csv', index=False)

ablation_summary = metrics_summary[
    metrics_summary['method'].isin(WISCA_ABLATION_METHODS)
].copy()
ablation_summary['method'] = pd.Categorical(
    ablation_summary['method'], categories=WISCA_ABLATION_METHODS, ordered=True,
)
ablation_summary = ablation_summary.sort_values('method')
ablation_summary.to_csv(OUTPUT_DIR / 'wisca_ablation_summary.csv', index=False)

wisca_h_ablation_summary = metrics_summary[
    metrics_summary['method'].isin(WISCA_H_ABLATION_METHODS)
].copy()
wisca_h_ablation_summary['method'] = pd.Categorical(
    wisca_h_ablation_summary['method'],
    categories=WISCA_H_ABLATION_METHODS,
    ordered=True,
)
wisca_h_ablation_summary = wisca_h_ablation_summary.sort_values('method')
wisca_h_ablation_summary.to_csv(
    OUTPUT_DIR / 'wisca_h_ablation_summary.csv',
    index=False,
)

wisca_h_reference = wisca_h_ablation_summary.loc[
    wisca_h_ablation_summary['method'].astype(str) == 'WISCA-H'
].iloc[0]
wisca_h_ablation_effects = wisca_h_ablation_summary.copy()
for metric_name in [
    'aopc_mean',
    'random_adjusted_aopc_mean',
    'spearman_mean',
    'top10_jaccard_mean',
]:
    reference_value = float(wisca_h_reference[metric_name])
    wisca_h_ablation_effects[f'{metric_name}_delta_vs_full'] = (
        wisca_h_ablation_effects[metric_name] - reference_value
    )
    wisca_h_ablation_effects[f'{metric_name}_change_percent_vs_full'] = np.where(
        abs(reference_value) > 1e-12,
        100.0 * (
            wisca_h_ablation_effects[metric_name] - reference_value
        ) / abs(reference_value),
        np.nan,
    )
wisca_h_ablation_effects.to_csv(
    OUTPUT_DIR / 'wisca_h_ablation_effects.csv',
    index=False,
)

consensus_display_columns = [
    'method', 'n_samples',
    'aopc_mean', 'aopc_ci95_low', 'aopc_ci95_high',
    'random_adjusted_aopc_mean',
    'spearman_mean', 'spearman_ci95_low', 'spearman_ci95_high',
    'top10_jaccard_mean', 'top10_jaccard_ci95_low', 'top10_jaccard_ci95_high',
]
print(consensus_summary[consensus_display_columns])
print(ablation_summary)
print(wisca_h_ablation_summary)
print(wisca_h_ablation_effects)

plot_data = consensus_summary.set_index('method').loc[CONSENSUS_METHODS].reset_index()
figure, axes = plt.subplots(1, 3, figsize=(22, 7))

for axis, mean_column, low_column, high_column, ylabel, title in [
    (axes[0], 'random_adjusted_aopc_mean', 'random_adjusted_aopc_ci95_low',
     'random_adjusted_aopc_ci95_high', 'Random-adjusted AOPC', 'Faithfulness'),
    (axes[1], 'spearman_mean', 'spearman_ci95_low', 'spearman_ci95_high',
     'Spearman correlation', 'Explanation stability'),
    (axes[2], 'top10_jaccard_mean', 'top10_jaccard_ci95_low',
     'top10_jaccard_ci95_high', 'Top-10% Jaccard index', 'Top-region consistency'),
]:
    means = plot_data[mean_column].to_numpy()
    errors = np.vstack([
        means - plot_data[low_column].to_numpy(),
        plot_data[high_column].to_numpy() - means,
    ])
    axis.bar(plot_data['method'].astype(str), means, yerr=errors, capsize=4)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.tick_params(axis='x', rotation=62)
    axis.grid(axis='y', alpha=0.3)

figure.suptitle(f'{DATASET_NAME}: consensus-method comparison with 95% bootstrap intervals')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'consensus_metrics_comparison.png', dpi=300, bbox_inches='tight')
#plt.show()

# Dedicated WISCA-H leave-one-explainer-out ablation figure.
wisca_h_plot_data = (
    wisca_h_ablation_summary
    .set_index('method')
    .loc[WISCA_H_ABLATION_METHODS]
    .reset_index()
)
figure, axes = plt.subplots(1, 3, figsize=(24, 7))
for axis, mean_column, low_column, high_column, ylabel, title in [
    (
        axes[0],
        'random_adjusted_aopc_mean',
        'random_adjusted_aopc_ci95_low',
        'random_adjusted_aopc_ci95_high',
        'Random-adjusted AOPC',
        'Faithfulness',
    ),
    (
        axes[1],
        'spearman_mean',
        'spearman_ci95_low',
        'spearman_ci95_high',
        'Spearman correlation',
        'Explanation stability',
    ),
    (
        axes[2],
        'top10_jaccard_mean',
        'top10_jaccard_ci95_low',
        'top10_jaccard_ci95_high',
        'Top-10% Jaccard index',
        'Top-region consistency',
    ),
]:
    means = wisca_h_plot_data[mean_column].to_numpy()
    errors = np.vstack([
        means - wisca_h_plot_data[low_column].to_numpy(),
        wisca_h_plot_data[high_column].to_numpy() - means,
    ])
    axis.bar(
        wisca_h_plot_data['method'].astype(str),
        means,
        yerr=errors,
        capsize=4,
    )
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.tick_params(axis='x', rotation=68)
    axis.grid(axis='y', alpha=0.3)

figure.suptitle(
    f'{DATASET_NAME}: WISCA-H leave-one-explainer-out ablation with 95% intervals'
)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / 'wisca_h_ablation_metrics_comparison.png',
    dpi=300,
    bbox_inches='tight',
)
#plt.show()

merged_sample_metrics = deletion_by_sample.merge(
    stability_by_sample,
    on=['dataset', 'sample_id', 'method'],
    how='inner',
)
merged_sample_metrics.to_csv(OUTPUT_DIR / 'all_metrics_by_sample.csv', index=False)

wisca_h_ablation_by_sample = merged_sample_metrics[
    merged_sample_metrics['method'].isin(WISCA_H_ABLATION_METHODS)
].copy()
wisca_h_ablation_by_sample['method'] = pd.Categorical(
    wisca_h_ablation_by_sample['method'],
    categories=WISCA_H_ABLATION_METHODS,
    ordered=True,
)
wisca_h_ablation_by_sample = wisca_h_ablation_by_sample.sort_values(
    ['sample_id', 'method']
)
wisca_h_ablation_by_sample.to_csv(
    OUTPUT_DIR / 'wisca_h_ablation_by_sample.csv',
    index=False,
)

plt.figure(figsize=(10, 7))
for method_name in CONSENSUS_METHODS:
    method_row = metrics_summary[metrics_summary['method'] == method_name]
    if method_row.empty:
        continue
    plt.scatter(
        method_row['spearman_mean'],
        method_row['aopc_mean'],
        s=80,
        label=method_name,
    )
plt.xlabel('Mean Spearman stability')
plt.ylabel('Mean deletion AOPC')
plt.title('Consensus-function faithfulness-stability trade-off')
plt.grid(alpha=0.3)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'faithfulness_vs_stability.png', dpi=300, bbox_inches='tight')
#plt.show()

# Save the exact preprocessing state and spatial partition for reproducibility.
np.savez_compressed(
    OUTPUT_DIR / 'preprocessing_state.npz',
    band_mean=band_mean,
    band_standard_deviation=band_standard_deviation,
    train_coordinates=train_coordinates,
    y_train=y_train,
    validation_coordinates=validation_coordinates,
    y_validation=y_validation,
    test_coordinates=test_coordinates,
    y_test=y_test,
    evaluation_indices_in_test=evaluation_indices_in_test,
    evaluation_coordinates=evaluation_coordinates,
    evaluation_labels=evaluation_labels,
)

with open(OUTPUT_DIR / 'model_summary.txt', 'w', encoding='utf-8') as handle:
    model.summary(print_fn=lambda line: handle.write(line + '\n'))

print('Saved preprocessing state and model summary.')

"""## 16. Final export manifest

"""

manifest = {
    'dataset': DATASET_KEY,
    'dataset_name': DATASET_NAME,
    'evaluation_sample_count': int(len(evaluation_patches)),
    'patch_size': int(PATCH_SIZE),
    'n_bands': int(N_BANDS),
    'n_classes': int(N_CLASSES),
    'base_methods': BASE_METHODS,
    'evaluated_methods': METHOD_ORDER,
    'deletion_fractions': DELETION_FRACTIONS.tolist(),
    'stability_perturbations': int(STABILITY_PERTURBATIONS),
    'stability_noise_std': float(STABILITY_NOISE_STD),
    'seed': int(SEED),
    'wisca_h_margin_power': float(WISCA_H_MARGIN_POWER),
    'wisca_normalization': 'original_wisca_abs_minmax_signed',
    'wisca_h_weight': 'top1_minus_top2_probability_margin',
    'wisca_h_aggregation': 'confidence_weighted_class_level_patch_consensus',
    'wisca_h_ablation_methods': WISCA_H_ABLATION_METHODS,
    'wisca_h_ablation_design': 'leave_one_explainer_out_before_local_and_class_aggregation',
}

with open(OUTPUT_DIR / 'experiment_manifest.json', 'w', encoding='utf-8') as handle:
    json.dump(manifest, handle, indent=2)

print('Generated files:')
for path in sorted(OUTPUT_DIR.rglob('*')):
    if path.is_file():
        print(' ', path.relative_to(OUTPUT_DIR))

# =============================================================================
# 18. WISCA-H mechanism validation: independent reference set and fair stability
# =============================================================================
# This supplementary experiment addresses three questions separately:
#   1) What is gained by aggregating local normalized maps at class level?
#   2) What additional effect is produced by confidence-margin weighting?
#   3) Do class prototypes transfer to correctly classified test patches that did
#      not contribute to prototype construction?
#
# The validation reference cohort is disjoint from the validation samples used
# to calibrate explainer weights. The original test evaluation cohort is never
# used to construct either class prototype.

import time as _time

N_WISCA_H_REFERENCE_SAMPLES = int(os.environ.get(
    'WISCA_H_REFERENCE_SAMPLES', N_EVALUATION_SAMPLES,
))
MECHANISM_STABILITY_PERTURBATIONS = int(os.environ.get(
    'WISCA_H_MECHANISM_STABILITY_PERTURBATIONS', STABILITY_PERTURBATIONS,
))
MECHANISM_DIR = OUTPUT_DIR / 'mechanism_validation'
MECHANISM_DIR.mkdir(parents=True, exist_ok=True)

MECHANISM_LOCAL = 'Local Normalized Mean'
MECHANISM_UNWEIGHTED = 'Class Mean (reference)'
MECHANISM_WEIGHTED = 'WISCA-H (reference)'
MECHANISM_METHODS = [MECHANISM_LOCAL, MECHANISM_UNWEIGHTED, MECHANISM_WEIGHTED]

# ---- 18.1 Independent reference cohort -------------------------------------
calibration_index_set = set(np.asarray(calibration_indices, dtype=np.int64).tolist())
reference_candidate_indices = np.asarray([
    index for index in correct_validation_indices
    if int(index) not in calibration_index_set
], dtype=np.int64)

reference_indices_in_validation = balanced_stratified_selection(
    y_validation,
    reference_candidate_indices,
    requested_size=N_WISCA_H_REFERENCE_SAMPLES,
    n_classes=N_CLASSES,
    seed=SEED + 3000,
)
if len(reference_indices_in_validation) < N_WISCA_H_REFERENCE_SAMPLES:
    print(
        f'Only {len(reference_indices_in_validation)} correctly classified validation '
        f'samples remained for the reference cohort; the remainder will be '
        f'backfilled from correctly classified training samples.'
    )

reference_validation_indices = reference_indices_in_validation
reference_training_indices = np.asarray([], dtype=np.int64)

# Prefer correctly classified validation samples, then backfill from the
# spatially disjoint training partition if validation is insufficient. This
# keeps prototype construction entirely inside development data while reaching
# the requested cohort size whenever enough correctly classified samples exist.
reference_training_probabilities = None
reference_training_predictions = None
needed_reference_samples = max(
    0, N_WISCA_H_REFERENCE_SAMPLES - len(reference_validation_indices)
)
if needed_reference_samples > 0:
    reference_train_sequence = PatchSequence(
        padded_normalized_cube,
        train_coordinates,
        y_train,
        PATCH_SIZE,
        BATCH_SIZE,
        shuffle=False,
        augment=False,
    )
    reference_training_probabilities = model.predict(
        reference_train_sequence, verbose=0,
    )
    reference_training_predictions = np.argmax(
        reference_training_probabilities, axis=1,
    )
    correct_training_indices = np.flatnonzero(
        reference_training_predictions == y_train
    )
    reference_training_indices = balanced_stratified_selection(
        y_train,
        correct_training_indices,
        requested_size=needed_reference_samples,
        n_classes=N_CLASSES,
        seed=SEED + 3001,
    )

reference_coordinates_parts = [
    validation_coordinates[reference_validation_indices]
]
reference_labels_parts = [y_validation[reference_validation_indices]]
reference_probabilities_parts = [
    validation_probabilities[reference_validation_indices]
]
reference_predictions_parts = [
    validation_predictions[reference_validation_indices]
]
reference_source_parts = [
    np.asarray(['validation'] * len(reference_validation_indices), dtype=str)
]
reference_source_index_parts = [reference_validation_indices]

if len(reference_training_indices) > 0:
    reference_coordinates_parts.append(
        train_coordinates[reference_training_indices]
    )
    reference_labels_parts.append(y_train[reference_training_indices])
    reference_probabilities_parts.append(
        reference_training_probabilities[reference_training_indices]
    )
    reference_predictions_parts.append(
        reference_training_predictions[reference_training_indices]
    )
    reference_source_parts.append(
        np.asarray(['training'] * len(reference_training_indices), dtype=str)
    )
    reference_source_index_parts.append(reference_training_indices)

reference_coordinates = np.concatenate(reference_coordinates_parts, axis=0)
reference_labels = np.concatenate(reference_labels_parts, axis=0)
reference_probabilities = np.concatenate(reference_probabilities_parts, axis=0)
reference_predictions = np.concatenate(reference_predictions_parts, axis=0)
reference_source_partition = np.concatenate(reference_source_parts, axis=0)
reference_source_index = np.concatenate(reference_source_index_parts, axis=0)
reference_patches = extract_patches(
    padded_normalized_cube, reference_coordinates, PATCH_SIZE,
)
reference_sample_ids = np.asarray([
    f'{DATASET_KEY}_reference_{partition}_{int(source_index):06d}'
    for partition, source_index in zip(
        reference_source_partition, reference_source_index
    )
])

if len(reference_coordinates) < N_WISCA_H_REFERENCE_SAMPLES:
    print(
        f'Warning: only {len(reference_coordinates)} correctly classified '
        f'development samples were available for the independent reference '
        f'cohort (requested {N_WISCA_H_REFERENCE_SAMPLES}).'
    )

reference_metadata = pd.DataFrame({
    'dataset': DATASET_KEY,
    'sample_id': reference_sample_ids,
    'source_partition': reference_source_partition,
    'source_index': reference_source_index,
    'validation_index': np.where(
        reference_source_partition == 'validation', reference_source_index, -1
    ),
    'training_index': np.where(
        reference_source_partition == 'training', reference_source_index, -1
    ),
    'row': reference_coordinates[:, 0],
    'column': reference_coordinates[:, 1],
    'true_class_index': reference_labels,
    'true_class_name': [MODEL_CLASS_NAMES[index] for index in reference_labels],
    'predicted_class_index': reference_predictions,
    'predicted_class_name': [MODEL_CLASS_NAMES[index] for index in reference_predictions],
    'predicted_probability': reference_probabilities[
        np.arange(len(reference_predictions)), reference_predictions,
    ],
})
reference_metadata.to_csv(MECHANISM_DIR / 'mechanism_reference_samples.csv', index=False)


reference_class_counts = (
    reference_metadata.groupby(['predicted_class_index', 'predicted_class_name'])
    .size().rename('reference_count').reset_index()
)
print('Independent WISCA-H reference cohort:')
print(reference_class_counts)


def _compute_reference_attributions():
    cache_path = MECHANISM_DIR / 'mechanism_reference_attributions.npz'
    runtime_path = MECHANISM_DIR / 'mechanism_runtime_reference_xai.csv'
    cache_valid = False
    if REUSE_EXISTING_ATTRIBUTIONS and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        cache_valid = np.array_equal(
            cached['sample_ids'].astype(str), reference_sample_ids.astype(str),
        )
    if cache_valid:
        print('Loaded cached reference attribution arrays:', cache_path)
        return {
            'Saliency': cached['saliency'].astype(np.float32),
            'SmoothGrad': cached['smoothgrad'].astype(np.float32),
            'Integrated Gradients': cached['integrated_gradients'].astype(np.float32),
            'SHAP': cached['shap'].astype(np.float32),
            'Grad-CAM': cached['gradcam'].astype(np.float32),
            'LIME': cached['lime'].astype(np.float32),
        }

    n_reference = len(reference_patches)
    attribution_shape = reference_patches.shape
    saliency = np.empty(attribution_shape, dtype=np.float32)
    smoothgrad = np.empty(attribution_shape, dtype=np.float32)
    integrated_gradients = np.empty(attribution_shape, dtype=np.float32)
    shap_values_all = np.empty(attribution_shape, dtype=np.float32)
    gradcam = np.empty((n_reference, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    lime = np.empty((n_reference, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    runtime_records = []

    for index in tqdm(range(n_reference), desc='Reference XAI methods'):
        image = reference_patches[index]
        target_class = int(reference_predictions[index])
        generator = np.random.default_rng(SEED + 300_000 + index)

        start = _time.perf_counter()
        saliency[index] = compute_saliency(image, target_class)
        runtime_records.append({'dataset': DATASET_KEY, 'sample_id': reference_sample_ids[index], 'method': 'Saliency', 'seconds': _time.perf_counter() - start})

        start = _time.perf_counter()
        smoothgrad[index] = compute_smoothgrad(
            image, target_class, SMOOTHGRAD_SAMPLES,
            SMOOTHGRAD_NOISE_STD, generator,
        )
        runtime_records.append({'dataset': DATASET_KEY, 'sample_id': reference_sample_ids[index], 'method': 'SmoothGrad', 'seconds': _time.perf_counter() - start})

        start = _time.perf_counter()
        integrated_gradients[index] = compute_integrated_gradients(
            image, target_class, INTEGRATED_GRADIENTS_STEPS,
        )
        runtime_records.append({'dataset': DATASET_KEY, 'sample_id': reference_sample_ids[index], 'method': 'Integrated Gradients', 'seconds': _time.perf_counter() - start})

        start = _time.perf_counter()
        gradcam[index] = compute_gradcam(image, target_class)
        runtime_records.append({'dataset': DATASET_KEY, 'sample_id': reference_sample_ids[index], 'method': 'Grad-CAM', 'seconds': _time.perf_counter() - start})

        start = _time.perf_counter()
        lime[index] = compute_lime(
            image, target_class, LIME_NUM_SAMPLES,
            random_seed=SEED + 300_000 + index,
        )
        runtime_records.append({'dataset': DATASET_KEY, 'sample_id': reference_sample_ids[index], 'method': 'LIME', 'seconds': _time.perf_counter() - start})

        start = _time.perf_counter()
        current_shap = shap_explainer.shap_values(image[None, ...])
        shap_values_all[index] = select_target_shap_values(
            current_shap, np.asarray([target_class]), N_CLASSES,
        )[0]
        runtime_records.append({'dataset': DATASET_KEY, 'sample_id': reference_sample_ids[index], 'method': 'SHAP', 'seconds': _time.perf_counter() - start})

    np.savez_compressed(
        cache_path,
        sample_ids=reference_sample_ids.astype(str),
        saliency=saliency,
        smoothgrad=smoothgrad,
        integrated_gradients=integrated_gradients,
        shap=shap_values_all,
        gradcam=gradcam,
        lime=lime,
    )
    pd.DataFrame(runtime_records).to_csv(runtime_path, index=False)
    return {
        'Saliency': saliency,
        'SmoothGrad': smoothgrad,
        'Integrated Gradients': integrated_gradients,
        'SHAP': shap_values_all,
        'Grad-CAM': gradcam,
        'LIME': lime,
    }


reference_raw_attributions = _compute_reference_attributions()
reference_signed_maps = {
    'Saliency': np.sum(reference_raw_attributions['Saliency'], axis=-1).astype(np.float32),
    'SmoothGrad': np.sum(reference_raw_attributions['SmoothGrad'], axis=-1).astype(np.float32),
    'Integrated Gradients': np.sum(reference_raw_attributions['Integrated Gradients'], axis=-1).astype(np.float32),
    'SHAP': np.sum(reference_raw_attributions['SHAP'], axis=-1).astype(np.float32),
    'Grad-CAM': reference_raw_attributions['Grad-CAM'].astype(np.float32),
    'LIME': reference_raw_attributions['LIME'].astype(np.float32),
}

start = _time.perf_counter()
reference_wisca_h_results = compute_wisca_h(
    reference_signed_maps,
    reference_probabilities,
    reference_predictions,
    margin_power=WISCA_H_MARGIN_POWER,
)
aggregation_seconds = _time.perf_counter() - start
pd.DataFrame([{
    'dataset': DATASET_KEY,
    'operation': 'reference_class_aggregation',
    'n_reference_samples': len(reference_sample_ids),
    'seconds': aggregation_seconds,
}]).to_csv(MECHANISM_DIR / 'mechanism_runtime_aggregation.csv', index=False)

np.savez_compressed(
    MECHANISM_DIR / 'mechanism_reference_class_maps.npz',
    class_ids=np.arange(N_CLASSES, dtype=np.int64),
    class_sample_counts=reference_wisca_h_results['class_sample_counts'],
    class_unweighted_maps=reference_wisca_h_results['class_unweighted_maps'],
    class_weighted_maps=reference_wisca_h_results['class_wisca_maps'],
    confidence_margin=reference_wisca_h_results['confidence_margin'],
    normalized_patch_weights=reference_wisca_h_results['normalized_patch_weights'],
)

# ---- 18.2 Transfer faithfulness on independent test samples -----------------
# The local normalized mean is sample-specific. The two class maps are fixed
# prototypes built only from the independent validation reference cohort.
local_normalized_mean = wisca_h_results['local_scaled_mean'].astype(np.float32)
reference_unweighted_for_test = reference_wisca_h_results['class_unweighted_maps'][
    evaluation_predictions
].astype(np.float32)
reference_weighted_for_test = reference_wisca_h_results['class_wisca_maps'][
    evaluation_predictions
].astype(np.float32)

reference_counts_for_test = reference_wisca_h_results['class_sample_counts'][
    evaluation_predictions
]
mechanism_valid_mask = (
    (reference_counts_for_test > 0)
    & np.isfinite(reference_unweighted_for_test.reshape(len(evaluation_predictions), -1)).all(axis=1)
    & np.isfinite(reference_weighted_for_test.reshape(len(evaluation_predictions), -1)).all(axis=1)
)
mechanism_valid_indices = np.flatnonzero(mechanism_valid_mask)

mechanism_evaluation_metadata = evaluation_metadata.copy()
mechanism_evaluation_metadata['reference_class_sample_count'] = reference_counts_for_test
mechanism_evaluation_metadata['included_in_mechanism_analysis'] = mechanism_valid_mask
mechanism_evaluation_metadata.to_csv(
    MECHANISM_DIR / 'mechanism_evaluation_samples.csv', index=False,
)

mechanism_evaluation_maps = {
    MECHANISM_LOCAL: np.abs(local_normalized_mean).astype(np.float32),
    MECHANISM_UNWEIGHTED: np.abs(reference_unweighted_for_test).astype(np.float32),
    MECHANISM_WEIGHTED: np.abs(reference_weighted_for_test).astype(np.float32),
}


def _evaluate_mechanism_deletion(method_name, method_maps):
    records = []
    for chunk_start in tqdm(
        range(0, len(mechanism_valid_indices), DELETION_CHUNK_SIZE),
        desc=f'Mechanism deletion: {method_name}', leave=False,
    ):
        chunk_indices = mechanism_valid_indices[
            chunk_start:chunk_start + DELETION_CHUNK_SIZE
        ]
        batch_list, metadata_list = [], []
        for sample_index in chunk_indices:
            batch_list.append(build_deleted_batch(
                evaluation_patches[sample_index],
                method_maps[sample_index],
                DELETION_FRACTIONS,
            ))
            metadata_list.extend([
                (int(sample_index), float(fraction))
                for fraction in DELETION_FRACTIONS
            ])
        if not batch_list:
            continue
        predictions = model.predict(
            np.concatenate(batch_list, axis=0), batch_size=128, verbose=0,
        )
        for prediction, (sample_index, fraction) in zip(predictions, metadata_list):
            target_class = int(evaluation_predictions[sample_index])
            original_probability = float(explained_class_probabilities[sample_index])
            perturbed_probability = float(prediction[target_class])
            records.append({
                'dataset': DATASET_KEY,
                'sample_id': sample_ids[sample_index],
                'method': method_name,
                'deleted_fraction': fraction,
                'original_probability': original_probability,
                'perturbed_probability': perturbed_probability,
                'probability_drop': original_probability - perturbed_probability,
                'reference_class_sample_count': int(reference_counts_for_test[sample_index]),
            })
    return pd.DataFrame(records)


mechanism_deletion_detailed_path = MECHANISM_DIR / 'mechanism_deletion_detailed.csv'
mechanism_deletion_frames = [
    _evaluate_mechanism_deletion(method_name, mechanism_evaluation_maps[method_name])
    for method_name in MECHANISM_METHODS
]
mechanism_deletion_detailed = pd.concat(mechanism_deletion_frames, ignore_index=True)
mechanism_deletion_detailed.to_csv(mechanism_deletion_detailed_path, index=False)

mechanism_deletion_by_sample = (
    mechanism_deletion_detailed
    .groupby(['dataset', 'sample_id', 'method'], as_index=False)['probability_drop']
    .mean().rename(columns={'probability_drop': 'aopc'})
    .merge(random_aopc, on=['dataset', 'sample_id'], how='left')
)
mechanism_deletion_by_sample['random_adjusted_aopc'] = (
    mechanism_deletion_by_sample['aopc'] - mechanism_deletion_by_sample['random_aopc']
)
mechanism_deletion_by_sample.to_csv(
    MECHANISM_DIR / 'mechanism_deletion_by_sample.csv', index=False,
)

mechanism_deletion_summary_records = []
for method_name, group in mechanism_deletion_by_sample.groupby('method'):
    aopc_low, aopc_high = bootstrap_mean_confidence_interval(group['aopc'].to_numpy())
    adjusted_low, adjusted_high = bootstrap_mean_confidence_interval(
        group['random_adjusted_aopc'].to_numpy()
    )
    mechanism_deletion_summary_records.append({
        'dataset': DATASET_KEY,
        'method': method_name,
        'n_samples': group['sample_id'].nunique(),
        'aopc_mean': float(group['aopc'].mean()),
        'aopc_median': float(group['aopc'].median()),
        'aopc_std': float(group['aopc'].std(ddof=1)),
        'aopc_ci95_low': aopc_low,
        'aopc_ci95_high': aopc_high,
        'random_adjusted_aopc_mean': float(group['random_adjusted_aopc'].mean()),
        'random_adjusted_aopc_ci95_low': adjusted_low,
        'random_adjusted_aopc_ci95_high': adjusted_high,
    })
mechanism_deletion_summary = pd.DataFrame(mechanism_deletion_summary_records)
mechanism_deletion_summary.to_csv(
    MECHANISM_DIR / 'mechanism_deletion_summary.csv', index=False,
)
print('Mechanism transfer faithfulness:')
print(mechanism_deletion_summary)

# ---- 18.3 Fair class-level stability ----------------------------------------
# Every stability replicate perturbs all usable reference patches. Class Mean
# and WISCA-H are then rebuilt from exactly the same successful subset. This
# compares two aggregate construction processes under the same perturbations.


def _single_patch_signed_maps(image, target_class, seed):
    generator = np.random.default_rng(seed)
    saliency = compute_saliency(image, target_class)
    smoothgrad = compute_smoothgrad(
        image, target_class, SMOOTHGRAD_SAMPLES,
        SMOOTHGRAD_NOISE_STD, generator,
    )
    integrated_gradients = compute_integrated_gradients(
        image, target_class, INTEGRATED_GRADIENTS_STEPS,
    )
    gradcam = compute_gradcam(image, target_class)
    lime = compute_lime(
        image, target_class, LIME_NUM_SAMPLES, random_seed=seed,
    )
    current_shap = shap_explainer.shap_values(image[None, ...])
    shap_attribution = select_target_shap_values(
        current_shap, np.asarray([target_class]), N_CLASSES,
    )[0]
    return {
        'Saliency': np.sum(saliency, axis=-1).astype(np.float32),
        'SmoothGrad': np.sum(smoothgrad, axis=-1).astype(np.float32),
        'Integrated Gradients': np.sum(integrated_gradients, axis=-1).astype(np.float32),
        'SHAP': np.sum(shap_attribution, axis=-1).astype(np.float32),
        'Grad-CAM': gradcam.astype(np.float32),
        'LIME': lime.astype(np.float32),
    }


mechanism_stability_records = []
mechanism_stability_success_records = []
for perturbation_index in range(MECHANISM_STABILITY_PERTURBATIONS):
    successful_indices = []
    perturbed_probabilities_list = []
    perturbed_maps_lists = {name: [] for name in BASE_METHODS}

    for sample_index in tqdm(
        range(len(reference_patches)),
        desc=f'Mechanism stability {perturbation_index + 1}/{MECHANISM_STABILITY_PERTURBATIONS}',
    ):
        original_patch = reference_patches[sample_index]
        target_class = int(reference_predictions[sample_index])
        accepted_patch = None
        accepted_probabilities = None
        generator = np.random.default_rng(
            SEED + 600_000 + perturbation_index * 10_000 + sample_index,
        )

        for attempt in range(STABILITY_MAX_ATTEMPTS):
            noise = generator.normal(
                0.0, STABILITY_NOISE_STD, original_patch.shape,
            ).astype(np.float32)
            candidate = original_patch + noise
            candidate_probabilities = model.predict(candidate[None, ...], verbose=0)[0]
            if int(np.argmax(candidate_probabilities)) == target_class:
                accepted_patch = candidate
                accepted_probabilities = candidate_probabilities.astype(np.float32)
                break

        mechanism_stability_success_records.append({
            'dataset': DATASET_KEY,
            'perturbation_index': perturbation_index,
            'sample_id': reference_sample_ids[sample_index],
            'class_id': target_class,
            'accepted': accepted_patch is not None,
            'attempts': attempt + 1,
        })
        if accepted_patch is None:
            continue

        current_maps = _single_patch_signed_maps(
            accepted_patch,
            target_class,
            seed=SEED + 700_000 + perturbation_index * 10_000 + sample_index,
        )
        successful_indices.append(sample_index)
        perturbed_probabilities_list.append(accepted_probabilities)
        for method_name in BASE_METHODS:
            perturbed_maps_lists[method_name].append(current_maps[method_name])

    if not successful_indices:
        print(f'Warning: no accepted reference perturbations for replicate {perturbation_index}.')
        continue

    successful_indices = np.asarray(successful_indices, dtype=np.int64)
    perturbed_probabilities_array = np.asarray(perturbed_probabilities_list, dtype=np.float32)
    perturbed_predictions_array = reference_predictions[successful_indices]
    perturbed_maps = {
        method_name: np.asarray(values, dtype=np.float32)
        for method_name, values in perturbed_maps_lists.items()
    }
    original_subset_maps = {
        method_name: values[successful_indices]
        for method_name, values in reference_signed_maps.items()
    }

    original_subset_result = compute_wisca_h(
        original_subset_maps,
        reference_probabilities[successful_indices],
        perturbed_predictions_array,
        margin_power=WISCA_H_MARGIN_POWER,
    )
    perturbed_result = compute_wisca_h(
        perturbed_maps,
        perturbed_probabilities_array,
        perturbed_predictions_array,
        margin_power=WISCA_H_MARGIN_POWER,
    )

    for class_id in np.unique(perturbed_predictions_array):
        class_id = int(class_id)
        class_mask = perturbed_predictions_array == class_id
        n_used = int(np.sum(class_mask))
        if n_used == 0:
            continue

        pairs = [
            (
                MECHANISM_UNWEIGHTED,
                original_subset_result['class_unweighted_maps'][class_id],
                perturbed_result['class_unweighted_maps'][class_id],
            ),
            (
                MECHANISM_WEIGHTED,
                original_subset_result['class_wisca_maps'][class_id],
                perturbed_result['class_wisca_maps'][class_id],
            ),
        ]
        for method_name, original_map, perturbed_map in pairs:
            original_importance = np.abs(original_map).astype(np.float32)
            perturbed_importance = np.abs(perturbed_map).astype(np.float32)
            mechanism_stability_records.append({
                'dataset': DATASET_KEY,
                'class_id': class_id,
                'class_name': MODEL_CLASS_NAMES[class_id],
                'method': method_name,
                'perturbation_index': perturbation_index,
                'n_reference_used': n_used,
                'n_reference_total_class': int(
                    reference_wisca_h_results['class_sample_counts'][class_id]
                ),
                'spearman': stable_spearman(original_importance, perturbed_importance),
                'top10_jaccard': top_fraction_jaccard(
                    original_importance, perturbed_importance, STABILITY_TOP_FRACTION,
                ),
            })

mechanism_stability_detailed = pd.DataFrame(mechanism_stability_records)
mechanism_stability_success = pd.DataFrame(mechanism_stability_success_records)
mechanism_stability_detailed.to_csv(
    MECHANISM_DIR / 'mechanism_stability_detailed.csv', index=False,
)
mechanism_stability_success.to_csv(
    MECHANISM_DIR / 'mechanism_stability_perturbation_success.csv', index=False,
)

if not mechanism_stability_detailed.empty:
    mechanism_stability_by_class = (
        mechanism_stability_detailed
        .groupby(['dataset', 'class_id', 'class_name', 'method'], as_index=False)
        .agg(
            spearman=('spearman', 'mean'),
            top10_jaccard=('top10_jaccard', 'mean'),
            perturbations=('perturbation_index', 'nunique'),
            mean_reference_used=('n_reference_used', 'mean'),
        )
    )
    mechanism_stability_by_class.to_csv(
        MECHANISM_DIR / 'mechanism_stability_by_class.csv', index=False,
    )

    mechanism_stability_summary_records = []
    for method_name, group in mechanism_stability_by_class.groupby('method'):
        spearman_low, spearman_high = bootstrap_mean_confidence_interval(
            group['spearman'].to_numpy()
        )
        jaccard_low, jaccard_high = bootstrap_mean_confidence_interval(
            group['top10_jaccard'].to_numpy()
        )
        mechanism_stability_summary_records.append({
            'dataset': DATASET_KEY,
            'method': method_name,
            'n_classes': group['class_id'].nunique(),
            'spearman_mean': float(group['spearman'].mean()),
            'spearman_ci95_low': spearman_low,
            'spearman_ci95_high': spearman_high,
            'top10_jaccard_mean': float(group['top10_jaccard'].mean()),
            'top10_jaccard_ci95_low': jaccard_low,
            'top10_jaccard_ci95_high': jaccard_high,
        })
    mechanism_stability_summary = pd.DataFrame(mechanism_stability_summary_records)
    mechanism_stability_summary.to_csv(
        MECHANISM_DIR / 'mechanism_stability_summary.csv', index=False,
    )
    print('Fair class-level stability:')
    print(mechanism_stability_summary)
else:
    print('Warning: mechanism stability produced no valid records.')

# ---- 18.4 Candidate cases for the engineering-application figure -----------
# These rows only identify reproducible candidates. Their visual explanations
# can be generated later without changing the quantitative protocol.
all_test_confidence = np.max(test_probabilities, axis=1)
all_test_correct = test_predictions == y_test
correct_indices = np.flatnonzero(all_test_correct)
incorrect_indices = np.flatnonzero(~all_test_correct)
case_records = []
if len(correct_indices):
    high_correct = correct_indices[np.argmax(all_test_confidence[correct_indices])]
    low_correct = correct_indices[np.argmin(all_test_confidence[correct_indices])]
    for case_type, index in [('correct_high_confidence', high_correct), ('correct_low_confidence', low_correct)]:
        case_records.append({
            'dataset': DATASET_KEY, 'case_type': case_type, 'test_index': int(index),
            'row': int(test_coordinates[index, 0]), 'column': int(test_coordinates[index, 1]),
            'true_class_index': int(y_test[index]), 'predicted_class_index': int(test_predictions[index]),
            'predicted_probability': float(all_test_confidence[index]),
        })
if len(incorrect_indices):
    error_index = incorrect_indices[np.argmax(all_test_confidence[incorrect_indices])]
    case_records.append({
        'dataset': DATASET_KEY, 'case_type': 'misclassified_high_confidence', 'test_index': int(error_index),
        'row': int(test_coordinates[error_index, 0]), 'column': int(test_coordinates[error_index, 1]),
        'true_class_index': int(y_test[error_index]), 'predicted_class_index': int(test_predictions[error_index]),
        'predicted_probability': float(all_test_confidence[error_index]),
    })
pd.DataFrame(case_records).to_csv(
    MECHANISM_DIR / 'engineering_case_candidates.csv', index=False,
)

print('Mechanism-validation outputs saved to:', MECHANISM_DIR.resolve())



# =============================================================================
# 19. Extended Q1 experiments
# =============================================================================
# The baseline outputs above are preserved. The shared extension adds:
# multiple training seeds, additional neural architectures, development-selected
# weighting mechanisms, spectral-aware prototypes, and failure-focused analysis.
from wiscah_extended_experiments import run_extended_experiments

run_extended_experiments(globals())
