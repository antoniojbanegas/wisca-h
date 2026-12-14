# -*- coding: utf-8 -*-
"""Cross-dataset analysis for the WISCA-H extended experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_DIRS = {
    'Pavia University': ('PaviaUniversity', 'consensus_100'),
    'Salinas': ('Salinas', 'consensus_100'),
    'Houston 2018': ('Houston2018', 'consensus_100'),
    'Indian Pines': ('IndianPines', 'consensus_100'),
    'Houston 2013': ('Houston2013', 'consensus_100'),
    'KSC': ('KSC', 'consensus_100'),
    'WHU-Hi-LongKou': ('WHUHiLongKou', 'consensus_100'),
}


def _read_optional(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _collect_run_summaries(ext_dir: Path, group: str, dataset_name: str) -> pd.DataFrame:
    root = ext_dir / group
    if not root.exists():
        return pd.DataFrame()
    frames = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        summary = _read_optional(child / 'mechanism_deletion_summary.csv')
        predictive = _read_optional(child / 'predictive_metrics.csv')
        if summary.empty:
            continue
        summary = summary.copy()
        summary.insert(0, 'dataset_name', dataset_name)
        summary['run_name'] = child.name
        if not predictive.empty:
            metric_map = dict(zip(predictive['Metric'], predictive['Value']))
            summary['macro_f1'] = metric_map.get('Macro F1-score', np.nan)
            summary['weighted_f1'] = metric_map.get('Weighted F1-score', np.nan)
            summary['accuracy'] = metric_map.get('Accuracy', np.nan)
        frames.append(summary)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_extended_analysis(project_root: Path) -> None:
    project_root = Path(project_root)
    results_root = project_root / 'results'
    analysis_dir = results_root / 'WISCA_Q1_Extended_Analysis'
    figure_dir = analysis_dir / 'figures'
    table_dir = analysis_dir / 'tables'
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    seed_frames = []
    architecture_frames = []
    weighting_frames = []
    failure_frames = []
    failure_similarity_frames = []
    spectral_top_frames = []
    consistency_seed_frames = []
    consistency_arch_frames = []
    normalization_frames = []
    normalization_agreement_frames = []
    class_specificity_frames = []

    for dataset_name, (dataset_key, subdir) in DATASET_DIRS.items():
        dataset_dir = results_root / dataset_key / subdir
        ext_dir = dataset_dir / 'extended_experiments'
        if not ext_dir.exists():
            print(f'Extended outputs not found for {dataset_name}: {ext_dir}')
            continue

        seed = _collect_run_summaries(ext_dir, 'seed_robustness', dataset_name)
        arch = _collect_run_summaries(ext_dir, 'architecture_robustness', dataset_name)
        if not seed.empty:
            seed_frames.append(seed)
        if not arch.empty:
            architecture_frames.append(arch)

        weighting = _read_optional(ext_dir / 'weighting_mechanisms' / 'weighting_test_summary.csv')
        if not weighting.empty:
            weighting.insert(0, 'dataset_name', dataset_name)
            weighting_frames.append(weighting)

        failure = _read_optional(ext_dir / 'failure_focus' / 'failure_focus_summary.csv')
        if not failure.empty:
            failure.insert(0, 'dataset_name', dataset_name)
            failure_frames.append(failure)

        failure_similarity = _read_optional(ext_dir / 'failure_focus' / 'failure_focus_similarity_summary.csv')
        if not failure_similarity.empty:
            failure_similarity.insert(0, 'dataset_name', dataset_name)
            failure_similarity_frames.append(failure_similarity)

        spectral = _read_optional(ext_dir / 'spectral_prototypes' / 'spectral_top10_bands_by_class.csv')
        if not spectral.empty:
            spectral.insert(0, 'dataset_name', dataset_name)
            spectral_top_frames.append(spectral)

        seed_consistency = _read_optional(ext_dir / 'seed_robustness' / 'seed_prototype_consistency_by_class.csv')
        if not seed_consistency.empty:
            seed_consistency.insert(0, 'dataset_name', dataset_name)
            consistency_seed_frames.append(seed_consistency)

        arch_consistency = _read_optional(ext_dir / 'architecture_robustness' / 'architecture_prototype_consistency_by_class.csv')
        if not arch_consistency.empty:
            arch_consistency.insert(0, 'dataset_name', dataset_name)
            consistency_arch_frames.append(arch_consistency)

        normalization = _read_optional(ext_dir / 'normalization_sensitivity' / 'normalization_sensitivity_summary.csv')
        if not normalization.empty:
            normalization.insert(0, 'dataset_name', dataset_name)
            normalization_frames.append(normalization)

        normalization_agreement = _read_optional(ext_dir / 'normalization_sensitivity' / 'normalization_map_agreement_summary.csv')
        if not normalization_agreement.empty:
            normalization_agreement.insert(0, 'dataset_name', dataset_name)
            normalization_agreement_frames.append(normalization_agreement)

        class_specificity = _read_optional(ext_dir / 'class_specificity' / 'class_specificity_summary.csv')
        if not class_specificity.empty:
            class_specificity.insert(0, 'dataset_name', dataset_name)
            class_specificity_frames.append(class_specificity)

    seed_table = pd.concat(seed_frames, ignore_index=True) if seed_frames else pd.DataFrame()
    architecture_table = pd.concat(architecture_frames, ignore_index=True) if architecture_frames else pd.DataFrame()
    weighting_table = pd.concat(weighting_frames, ignore_index=True) if weighting_frames else pd.DataFrame()
    failure_table = pd.concat(failure_frames, ignore_index=True) if failure_frames else pd.DataFrame()
    failure_similarity_table = pd.concat(failure_similarity_frames, ignore_index=True) if failure_similarity_frames else pd.DataFrame()
    spectral_top_table = pd.concat(spectral_top_frames, ignore_index=True) if spectral_top_frames else pd.DataFrame()
    seed_consistency = pd.concat(consistency_seed_frames, ignore_index=True) if consistency_seed_frames else pd.DataFrame()
    arch_consistency = pd.concat(consistency_arch_frames, ignore_index=True) if consistency_arch_frames else pd.DataFrame()
    normalization_table = pd.concat(normalization_frames, ignore_index=True) if normalization_frames else pd.DataFrame()
    normalization_agreement = pd.concat(normalization_agreement_frames, ignore_index=True) if normalization_agreement_frames else pd.DataFrame()
    class_specificity_table = pd.concat(class_specificity_frames, ignore_index=True) if class_specificity_frames else pd.DataFrame()

    exports = {
        'seed_robustness_all_datasets.csv': seed_table,
        'architecture_robustness_all_datasets.csv': architecture_table,
        'weighting_methods_all_datasets.csv': weighting_table,
        'failure_focus_all_datasets.csv': failure_table,
        'failure_similarity_all_datasets.csv': failure_similarity_table,
        'spectral_top_bands_all_datasets.csv': spectral_top_table,
        'seed_prototype_consistency_all_datasets.csv': seed_consistency,
        'architecture_prototype_consistency_all_datasets.csv': arch_consistency,
        'normalization_sensitivity_all_datasets.csv': normalization_table,
        'normalization_map_agreement_all_datasets.csv': normalization_agreement,
        'class_specificity_all_datasets.csv': class_specificity_table,
    }
    if not any(not dataframe.empty for dataframe in exports.values()):
        print('No extended outputs were found; extended cross-dataset analysis skipped.')
        return

    for filename, dataframe in exports.items():
        if not dataframe.empty:
            dataframe.to_csv(table_dir / filename, index=False)

    if not seed_table.empty:
        seed_summary = (
            seed_table.groupby(['dataset_name', 'seed', 'method'], as_index=False)
            .agg(
                random_adjusted_aopc_mean=('random_adjusted_aopc_mean', 'mean'),
                macro_f1=('macro_f1', 'mean'),
            )
        )
        seed_summary.to_csv(table_dir / 'seed_robustness_summary.csv', index=False)
        selected_methods = [name for name in seed_summary['method'].unique() if name.startswith('WISCA-H selected')]
        methods = ['WISCA-H confidence'] + selected_methods[:1]
        figure, axes = plt.subplots(1, 2, figsize=(13, 5))
        for dataset_name, group in seed_summary.groupby('dataset_name'):
            metric_group = group.drop_duplicates('seed')
            axes[0].plot(metric_group['seed'], metric_group['macro_f1'], marker='o', label=dataset_name)
            for method in methods:
                current = group[group['method'] == method]
                if not current.empty:
                    axes[1].plot(current['seed'], current['random_adjusted_aopc_mean'], marker='o', label=f'{dataset_name} - {method}')
        axes[0].set(title='Predictive robustness across seeds', xlabel='Training seed', ylabel='Macro F1')
        axes[1].set(title='WISCA-H faithfulness across seeds', xlabel='Training seed', ylabel='Random-adjusted AOPC')
        for axis in axes:
            axis.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        axes[1].legend(fontsize=6)
        plt.tight_layout()
        plt.savefig(figure_dir / 'seed_robustness_cross_dataset.png', dpi=300, bbox_inches='tight')
        plt.close()

    if not architecture_table.empty:
        arch_summary = (
            architecture_table.groupby(['dataset_name', 'architecture', 'method'], as_index=False)
            .agg(
                random_adjusted_aopc_mean=('random_adjusted_aopc_mean', 'mean'),
                macro_f1=('macro_f1', 'mean'),
            )
        )
        arch_summary.to_csv(table_dir / 'architecture_robustness_summary.csv', index=False)
        selected_methods = [name for name in arch_summary['method'].unique() if name.startswith('WISCA-H selected')]
        methods = ['WISCA-H confidence'] + selected_methods[:1]
        figure, axes = plt.subplots(1, 2, figsize=(13, 5))
        for dataset_name, group in arch_summary.groupby('dataset_name'):
            metric_group = group.drop_duplicates('architecture')
            axes[0].plot(metric_group['architecture'], metric_group['macro_f1'], marker='o', label=dataset_name)
            for method in methods:
                current = group[group['method'] == method]
                if not current.empty:
                    axes[1].plot(current['architecture'], current['random_adjusted_aopc_mean'], marker='o', label=f'{dataset_name} - {method}')
        axes[0].set(title='Predictive robustness across architectures', xlabel='Architecture', ylabel='Macro F1')
        axes[1].set(title='WISCA-H faithfulness across architectures', xlabel='Architecture', ylabel='Random-adjusted AOPC')
        for axis in axes:
            axis.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        axes[1].legend(fontsize=6)
        plt.tight_layout()
        plt.savefig(figure_dir / 'architecture_robustness_cross_dataset.png', dpi=300, bbox_inches='tight')
        plt.close()

    if not weighting_table.empty:
        weighting_summary = (
            weighting_table.groupby('method', as_index=False)
            .agg(
                datasets=('dataset_name', 'nunique'),
                random_adjusted_aopc_mean=('random_adjusted_aopc_mean', 'mean'),
            )
            .sort_values('random_adjusted_aopc_mean', ascending=False)
        )
        weighting_summary.to_csv(table_dir / 'weighting_methods_summary.csv', index=False)
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.bar(weighting_summary['method'], weighting_summary['random_adjusted_aopc_mean'])
        axis.set(title='Sample-weighting mechanisms across datasets', ylabel='Mean random-adjusted AOPC', xlabel='')
        axis.tick_params(axis='x', rotation=35)
        axis.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(figure_dir / 'weighting_methods_cross_dataset.png', dpi=300, bbox_inches='tight')
        plt.close()

    if not failure_table.empty:
        failure_summary = (
            failure_table.groupby(['group', 'method'], as_index=False)
            .agg(
                datasets=('dataset_name', 'nunique'),
                random_adjusted_aopc_mean=('random_adjusted_aopc_mean', 'mean'),
            )
        )
        failure_summary.to_csv(table_dir / 'failure_focus_summary.csv', index=False)
        pivot = failure_summary.pivot(index='method', columns='group', values='random_adjusted_aopc_mean')
        axis = pivot.plot(kind='bar', figsize=(10, 5))
        axis.set(title='Correct vs misclassified samples across datasets', ylabel='Mean random-adjusted AOPC', xlabel='')
        axis.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(figure_dir / 'failure_focus_cross_dataset.png', dpi=300, bbox_inches='tight')
        plt.close()

    # ------------------------------------------------------------------
    # Paper figure: prototype consistency across seeds vs architectures.
    # This answers a different question from perturbation stability: it
    # measures whether the class prototype survives retraining the network.
    # ------------------------------------------------------------------
    consistency_rows = []
    consistency_by_dataset_frames = []
    for label, table in [('seed', seed_consistency), ('architecture', arch_consistency)]:
        if not table.empty:
            consistency_rows.append({
                'dimension': label,
                'n_class_pairs': len(table),
                'spearman_mean': float(table['spearman'].mean()),
                'top10_jaccard_mean': float(table['top10_jaccard'].mean()),
            })
            current = (
                table.groupby('dataset_name', as_index=False)
                .agg(
                    spearman_mean=('spearman', 'mean'),
                    top10_jaccard_mean=('top10_jaccard', 'mean'),
                    n_class_pairs=('class_id', 'size'),
                )
            )
            current['dimension'] = label
            consistency_by_dataset_frames.append(current)

    if consistency_rows:
        pd.DataFrame(consistency_rows).to_csv(table_dir / 'prototype_consistency_summary.csv', index=False)

    if consistency_by_dataset_frames:
        consistency_by_dataset = pd.concat(consistency_by_dataset_frames, ignore_index=True)
        consistency_by_dataset.to_csv(table_dir / 'prototype_consistency_by_dataset.csv', index=False)
        figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        for axis, metric, ylabel, title in [
            (axes[0], 'spearman_mean', 'Mean Spearman', 'Prototype ranking consistency'),
            (axes[1], 'top10_jaccard_mean', 'Mean top-10% Jaccard', 'Prototype top-region consistency'),
        ]:
            pivot = consistency_by_dataset.pivot(
                index='dataset_name', columns='dimension', values=metric
            ).reindex(index=list(DATASET_DIRS)).dropna(how='all')
            pivot = pivot.rename(columns={'seed': 'Across training seeds', 'architecture': 'Across architectures'})
            pivot.plot(kind='bar', ax=axis)
            axis.set_ylabel(ylabel)
            axis.set_xlabel('')
            axis.set_title(title)
            axis.tick_params(axis='x', rotation=30)
            axis.grid(axis='y', alpha=0.3)
            axis.set_ylim(0.0, 1.0)
        axes[0].legend(fontsize=8)
        axes[1].legend().remove()
        plt.tight_layout()
        plt.savefig(figure_dir / 'prototype_consistency_seeds_vs_architectures.png', dpi=300, bbox_inches='tight')
        plt.close()

    # ------------------------------------------------------------------
    # Paper figure: Class Mean vs the aggregation rule selected strictly
    # on development data for each dataset. This avoids hiding dataset-
    # specific behaviour behind an average over all weighting candidates.
    # ------------------------------------------------------------------
    if not weighting_table.empty and 'selected_on_development' in weighting_table.columns:
        comparison_rows = []
        for dataset_name, group in weighting_table.groupby('dataset_name'):
            class_rows = group[group['method'] == 'Class Mean']
            selected_rows = group[group['selected_on_development'].astype(str).str.lower().isin(['true', '1'])]
            if class_rows.empty or selected_rows.empty:
                continue
            class_row = class_rows.iloc[0]
            selected_row = selected_rows.iloc[0]
            comparison_rows.append({
                'dataset_name': dataset_name,
                'class_mean': float(class_row['random_adjusted_aopc_mean']),
                'selected_method': str(selected_row['method']),
                'selected_aggregation': float(selected_row['random_adjusted_aopc_mean']),
                'delta_selected_minus_class_mean': float(selected_row['random_adjusted_aopc_mean'] - class_row['random_adjusted_aopc_mean']),
            })
        if comparison_rows:
            comparison = pd.DataFrame(comparison_rows)
            order_map = {name: index for index, name in enumerate(DATASET_DIRS)}
            comparison['__order'] = comparison['dataset_name'].map(order_map)
            comparison = comparison.sort_values('__order').drop(columns='__order')
            comparison.to_csv(table_dir / 'selected_weighting_vs_class_mean.csv', index=False)

            x = np.arange(len(comparison))
            width = 0.36
            figure, axis = plt.subplots(figsize=(12, 5.5))
            axis.bar(x - width / 2, comparison['class_mean'], width, label='Class Mean')
            axis.bar(x + width / 2, comparison['selected_aggregation'], width, label='Development-selected aggregation')
            axis.set_xticks(x)
            tick_labels = [
                f"{row.dataset_name}\nselected: {str(row.selected_method).replace('WISCA-H ', '').replace('_', ' ')}"
                for row in comparison.itertuples(index=False)
            ]
            axis.set_xticklabels(tick_labels, rotation=25, ha='right')
            axis.set_ylabel('Random-adjusted AOPC')
            axis.set_title('Class Mean vs development-selected class aggregation')
            axis.grid(axis='y', alpha=0.3)
            axis.legend()
            plt.tight_layout()
            plt.savefig(figure_dir / 'selected_weighting_vs_class_mean.png', dpi=300, bbox_inches='tight')
            plt.close()

    # Attribution-normalization sensitivity figure.
    if not normalization_table.empty:
        wanted = normalization_table[
            normalization_table['method'].isin([
                'OriginalWISCA Class Mean', 'OriginalWISCA WISCA-H',
                'SignedMinMax Class Mean', 'SignedMinMax WISCA-H',
                'MaxAbs Class Mean', 'MaxAbs WISCA-H'
            ])
        ].copy()
        if not wanted.empty:
            pivot = wanted.pivot(index='dataset_name', columns='method', values='random_adjusted_aopc_mean')
            pivot = pivot.reindex(index=list(DATASET_DIRS)).dropna(how='all')
            axis = pivot.plot(kind='bar', figsize=(14, 5.5))
            axis.set_ylabel('Random-adjusted AOPC')
            axis.set_xlabel('')
            axis.set_title('Sensitivity to original WISCA, signed min-max, and max-absolute normalization')
            axis.tick_params(axis='x', rotation=30)
            axis.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            plt.savefig(figure_dir / 'normalization_sensitivity_cross_dataset.png', dpi=300, bbox_inches='tight')
            plt.close()

    # Class-specificity and centre-bias diagnostic figure.
    if not class_specificity_table.empty:
        wisca = class_specificity_table[class_specificity_table['method'] == 'WISCA-H'].copy()
        if not wisca.empty:
            order_map = {name: index for index, name in enumerate(DATASET_DIRS)}
            wisca['__order'] = wisca['dataset_name'].map(order_map)
            wisca = wisca.sort_values('__order').drop(columns='__order')
            x = np.arange(len(wisca))
            width = 0.36
            figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
            axes[0].bar(x - width/2, wisca['mean_own_spearman'], width, label='Own class')
            axes[0].bar(x + width/2, wisca['mean_best_other_spearman'], width, label='Best other class')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(wisca['dataset_name'], rotation=30, ha='right')
            axes[0].set_ylabel('Mean Spearman')
            axes[0].set_title('Local explanation vs WISCA-H prototypes')
            axes[0].grid(axis='y', alpha=0.3)
            axes[0].legend()

            axes[1].bar(x - width/2, wisca['mean_own_spearman_outside_center'], width, label='Own class')
            axes[1].bar(x + width/2, wisca['mean_best_other_spearman_outside_center'], width, label='Best other class')
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(wisca['dataset_name'], rotation=30, ha='right')
            axes[1].set_ylabel('Mean Spearman')
            axes[1].set_title('Same comparison after masking central 5x5')
            axes[1].grid(axis='y', alpha=0.3)
            axes[1].legend()
            plt.tight_layout()
            plt.savefig(figure_dir / 'class_specificity_cross_dataset.png', dpi=300, bbox_inches='tight')
            plt.close()

    workbook_path = table_dir / 'WISCA_H_extended_analysis.xlsx'
    with pd.ExcelWriter(workbook_path, engine='openpyxl') as writer:
        for filename, dataframe in exports.items():
            if not dataframe.empty:
                dataframe.to_excel(writer, sheet_name=Path(filename).stem[:31], index=False)
        for extra in [
            'seed_robustness_summary.csv',
            'architecture_robustness_summary.csv',
            'weighting_methods_summary.csv',
            'failure_focus_summary.csv',
            'prototype_consistency_summary.csv',
            'prototype_consistency_by_dataset.csv',
            'selected_weighting_vs_class_mean.csv',
        ]:
            path = table_dir / extra
            if path.exists():
                pd.read_csv(path).to_excel(writer, sheet_name=Path(extra).stem[:31], index=False)

    print('Extended cross-dataset analysis saved to:', analysis_dir.resolve())
