"""
Analyze Edge Feature Ablation Results for OMEGA-C
Island 1 - Autonomous FunSearch Agent

Analyze ablation_results.json and generate:
1. Summary CSV with mean ± std for each variant
2. Feature importance ranking
3. Visualization of results

Run with: python analyze_ablation.py
"""
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set up paths
RESULTS_DIR = Path(__file__).parent / "results"
INPUT_FILE = RESULTS_DIR / "ablation_results.json"
SUMMARY_CSV = RESULTS_DIR / "ablation_summary.csv"
IMPORTANCE_PNG = RESULTS_DIR / "ablation_feature_importance.png"

def load_results() -> List[Dict]:
    """Load ablation results from JSON."""
    if not INPUT_FILE.exists():
        print(f"ERROR: {INPUT_FILE} not found!")
        print("Run run_ablation.py first to generate results.")
        sys.exit(1)
    
    with open(INPUT_FILE, 'r') as f:
        results = json.load(f)
    
    print(f"Loaded {len(results)} results from {INPUT_FILE}")
    return results


def compute_summary_stats(results: List[Dict]) -> pd.DataFrame:
    """Compute mean and std F1 for each variant."""
    # Group by variant
    variant_stats = {}
    
    for result in results:
        variant_name = result['variant_name']
        
        if variant_name not in variant_stats:
            variant_stats[variant_name] = {
                'f1_scores': [],
                'features': result['features'],
                'num_features': result['num_features']
            }
        
        variant_stats[variant_name]['f1_scores'].append(result['f1_macro'])
    
    # Compute statistics
    summary_data = []
    for variant_name, stats in variant_stats.items():
        f1_scores = np.array(stats['f1_scores'])
        summary_data.append({
            'variant': variant_name,
            'features': ', '.join(stats['features']),
            'num_dims': stats['num_features'],
            'mean_f1': np.mean(f1_scores),
            'std_f1': np.std(f1_scores),
            'min_f1': np.min(f1_scores),
            'max_f1': np.max(f1_scores),
            'num_runs': len(f1_scores)
        })
    
    df = pd.DataFrame(summary_data)
    df = df.sort_values('mean_f1', ascending=False)
    
    return df


def compute_feature_importance(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compute feature importance by comparing removal effects."""
    baseline_f1 = summary_df[summary_df['variant'] == 'baseline']['mean_f1'].values[0]
    
    importance_data = []
    
    # Removal effects (how much does F1 drop when we remove this feature?)
    removal_variants = {
        'synapse_weight': 'no_synapse',
        'source_nt': 'no_source_nt',
        'target_nt': 'no_target_nt'
    }
    
    for feature, variant_name in removal_variants.items():
        if variant_name in summary_df['variant'].values:
            variant_f1 = summary_df[summary_df['variant'] == variant_name]['mean_f1'].values[0]
            drop = baseline_f1 - variant_f1
            importance_data.append({
                'feature': feature,
                'importance_score': drop,
                'method': 'removal'
            })
    
    # Addition effects (how much does F1 improve when we add this feature?)
    # Compare minimal (synapse_weight only) to syn + feature
    minimal_f1 = summary_df[summary_df['variant'] == 'minimal']['mean_f1'].values[0]
    
    addition_variants = {
        'source_nt': 'syn_plus_source',
        'target_nt': 'syn_plus_target'
    }
    
    for feature, variant_name in addition_variants.items():
        if variant_name in summary_df['variant'].values:
            variant_f1 = summary_df[summary_df['variant'] == variant_name]['mean_f1'].values[0]
            gain = variant_f1 - minimal_f1
            importance_data.append({
                'feature': feature,
                'importance_score': gain,
                'method': 'addition'
            })
    
    importance_df = pd.DataFrame(importance_data)
    
    # Average the two methods for each feature
    importance_summary = importance_df.groupby('feature')['importance_score'].mean().reset_index()
    importance_summary = importance_summary.sort_values('importance_score', ascending=False)
    importance_summary['rank'] = range(1, len(importance_summary) + 1)
    
    return importance_summary


def create_visualization(summary_df: pd.DataFrame, importance_df: pd.DataFrame):
    """Create visualization of ablation results."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: F1 scores for all variants
    ax1 = axes[0]
    variants = summary_df['variant'].values
    means = summary_df['mean_f1'].values
    stds = summary_df['std_f1'].values
    
    x_pos = np.arange(len(variants))
    ax1.barh(x_pos, means, xerr=stds, capsize=5, color='steelblue', alpha=0.7)
    ax1.set_yticks(x_pos)
    ax1.set_yticklabels(variants, fontsize=9)
    ax1.set_xlabel('F1 Score', fontsize=11)
    ax1.set_title('Ablation Study: F1 Scores by Variant', fontsize=12, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    ax1.axvline(x=means.max(), color='red', linestyle='--', alpha=0.5, label='Best')
    
    # Add value labels
    for i, (mean, std) in enumerate(zip(means, stds)):
        ax1.text(mean + 0.005, i, f'{mean:.3f}±{std:.3f}', 
                va='center', fontsize=8)
    
    # Plot 2: Feature importance
    ax2 = axes[1]
    features = importance_df['feature'].values
    scores = importance_df['importance_score'].values
    
    colors = ['green' if s > 0 else 'red' for s in scores]
    ax2.barh(features, scores, color=colors, alpha=0.7)
    ax2.set_xlabel('Importance Score (ΔF1)', fontsize=11)
    ax2.set_title('Feature Importance Ranking', fontsize=12, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    
    # Add value labels
    for i, (feat, score) in enumerate(zip(features, scores)):
        ax2.text(score + 0.002 if score > 0 else score - 0.002, i, 
                f'{score:+.4f}', va='center', 
                ha='left' if score > 0 else 'right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(IMPORTANCE_PNG, dpi=300, bbox_inches='tight')
    print(f"Saved visualization to {IMPORTANCE_PNG}")
    plt.close()


def generate_report(summary_df: pd.DataFrame, importance_df: pd.DataFrame):
    """Generate markdown report of findings."""
    report_path = RESULTS_DIR / "ABLATION_REPORT.md"
    
    with open(report_path, 'w') as f:
        f.write("# Edge Feature Ablation Study Report\n\n")
        f.write("**Island 1 - OMEGA-C FunSearch Agent**  \n")
        f.write(f"**Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}  \n\n")
        
        f.write("---\n\n")
        f.write("## Executive Summary\n\n")
        
        baseline_row = summary_df[summary_df['variant'] == 'baseline'].iloc[0]
        best_row = summary_df.iloc[0]
        
        f.write(f"- **Baseline (all features):** F1 = {baseline_row['mean_f1']:.4f} ± {baseline_row['std_f1']:.4f}\n")
        f.write(f"- **Best variant:** {best_row['variant']} with F1 = {best_row['mean_f1']:.4f} ± {best_row['std_f1']:.4f}\n")
        f.write(f"- **Total experiments:** {summary_df['num_runs'].sum()} runs across {len(summary_df)} variants\n\n")
        
        f.write("---\n\n")
        f.write("## 1. Key Findings\n\n")
        
        # Feature importance ranking
        f.write("### Feature Importance Ranking\n\n")
        for idx, row in importance_df.iterrows():
            f.write(f"{row['rank']}. **{row['feature']}**: ΔF1 = {row['importance_score']:+.4f}\n")
        
        f.write("\n")
        
        # Best minimal configuration
        minimal_variants = summary_df[summary_df['num_dims'] <= 5].nlargest(3, 'mean_f1')
        f.write("### Best Minimal Configurations\n\n")
        f.write("Variants with ≤5 dimensions that achieve highest F1:\n\n")
        for idx, row in minimal_variants.iterrows():
            f.write(f"- **{row['variant']}** ({row['num_dims']} dims): F1 = {row['mean_f1']:.4f} ± {row['std_f1']:.4f}\n")
        
        f.write("\n---\n\n")
        f.write("## 2. Detailed Results\n\n")
        
        # Full results table
        f.write("### All Variants (Sorted by F1 Score)\n\n")
        f.write("| Rank | Variant | Features | Dims | Mean F1 | Std F1 | Min F1 | Max F1 |\n")
        f.write("|------|---------|----------|------|---------|--------|--------|--------|\n")
        
        for idx, row in summary_df.iterrows():
            f.write(f"| {idx+1} | {row['variant']} | {row['num_dims']} | {row['mean_f1']:.4f} | {row['std_f1']:.4f} | {row['min_f1']:.4f} | {row['max_f1']:.4f} |\n")
        
        f.write("\n---\n\n")
        f.write("## 3. Surprising Results\n\n")
        
        # Check if removing features actually helps
        if best_row['variant'] != 'baseline' and best_row['mean_f1'] > baseline_row['mean_f1']:
            f.write(f"⚠️ **Less is More:** The variant `{best_row['variant']}` ({best_row['num_dims']} dims) "
                   f"outperforms the baseline with all features ({baseline_row['num_dims']} dims) by "
                   f"{(best_row['mean_f1'] - baseline_row['mean_f1']):.4f}!\n\n")
            f.write("This suggests that some features may introduce noise or redundancy.\n\n")
        
        # Check for feature combinations
        f.write("### Feature Interaction Effects\n\n")
        
        no_nts_row = summary_df[summary_df['variant'] == 'no_nts'].iloc[0] if 'no_nts' in summary_df['variant'].values else None
        both_nts_row = summary_df[summary_df['variant'] == 'source_plus_target'].iloc[0] if 'source_plus_target' in summary_df['variant'].values else None
        
        if no_nts_row is not None and both_nts_row is not None:
            f.write(f"- **Synapse weight only:** F1 = {no_nts_row['mean_f1']:.4f}\n")
            f.write(f"- **NT types only (source + target):** F1 = {both_nts_row['mean_f1']:.4f}\n")
            f.write(f"- **Difference:** {abs(no_nts_row['mean_f1'] - both_nts_row['mean_f1']):.4f}\n\n")
        
        f.write("---\n\n")
        f.write("## 4. Recommendations\n\n")
        
        f.write("### Minimal Feature Set for Good Performance\n\n")
        
        # Find the smallest feature set that achieves within 1% of baseline
        target_f1 = baseline_row['mean_f1'] * 0.99
        good_minimal = summary_df[summary_df['mean_f1'] >= target_f1].loc[summary_df['num_dims'].idxmin()]
        
        f.write(f"To achieve ≥99% of baseline performance, use:\n\n")
        f.write(f"- **Variant:** {good_minimal['variant']}\n")
        f.write(f"- **Features:** {good_minimal['features']}\n")
        f.write(f"- **Dimensions:** {good_minimal['num_dims']}\n")
        f.write(f"- **F1 Score:** {good_minimal['mean_f1']:.4f} ({(good_minimal['mean_f1']/baseline_row['mean_f1']*100):.1f}% of baseline)\n\n")
        
        f.write("### For Production Use\n\n")
        f.write(f"- **Recommended configuration:** {best_row['variant']}\n")
        f.write(f"- **Justification:** Highest F1 score with {best_row['num_dims']} dimensions\n")
        f.write(f"- **Trade-off:** {'Simpler and better' if best_row['num_dims'] < baseline_row['num_dims'] else 'Uses all features for robustness'}\n\n")
        
        f.write("---\n\n")
        f.write("## 5. Neuroscience Insights\n\n")
        
        top_feature = importance_df.iloc[0]['feature']
        f.write(f"### Most Important Feature: `{top_feature}`\n\n")
        
        if 'nt' in top_feature.lower():
            f.write("The neurotransmitter type is the most discriminative feature for classifying neurons "
                   "into Hub, Broadcast, and Integrate categories. This aligns with neuroscience research "
                   "showing that NT type is a fundamental property that correlates with functional roles:\n\n")
            f.write("- **GABAergic neurons:** Often inhibitory, may act as regulators (Hub-like)\n")
            f.write("- **Glutamatergic neurons:** Often excitatory, may broadcast signals widely\n")
            f.write("- **Cholinergic neurons:** Modulatory, may integrate diverse inputs\n\n")
        else:
            f.write("Synapse count/weight is the most important feature, suggesting that the **strength** of "
                   "connections matters more than the biochemical identity. This indicates:\n\n")
            f.write("- Network roles are determined by connectivity patterns rather than cell type\n")
            f.write("- Quantitative measures (how many connections) outweigh qualitative ones (what type)\n")
            f.write("- The FlyWire connectome structure encodes functional specialization\n\n")
        
        f.write("### Biological Interpretation\n\n")
        f.write("The ablation results reveal which features the GNN relies on to classify neurons. "
               "Features with high importance scores are likely:\n\n")
        f.write("1. **Biologically meaningful:** Correlate with true functional differences\n")
        f.write("2. **Statistically robust:** Consistent across different network samples\n")
        f.write("3. **Computationally useful:** Provide discriminative signal for ML models\n\n")
        
        f.write("---\n\n")
        f.write("## 6. Methodology\n\n")
        f.write(f"- **Variants tested:** {len(summary_df)}\n")
        f.write(f"- **Random seeds per variant:** {baseline_row['num_runs']}\n")
        f.write(f"- **Total training runs:** {summary_df['num_runs'].sum()}\n")
        f.write(f"- **Epochs per run:** 150 (with early stopping)\n")
        f.write(f"- **Model architecture:** 1-layer custom message-passing GNN\n")
        f.write(f"- **Evaluation metric:** Macro F1 score (balanced across 3 classes)\n\n")
        
        f.write("### Ablation Strategy\n\n")
        f.write("1. **Removal experiments:** Start with all features, remove one feature group\n")
        f.write("2. **Addition experiments:** Start with minimal features, add one feature group\n")
        f.write("3. **Combination experiments:** Test specific feature combinations\n\n")
        
        f.write("---\n\n")
        f.write("## Files Generated\n\n")
        f.write("- `ablation_results.json`: Raw results for all runs\n")
        f.write("- `ablation_summary.csv`: Mean ± std for each variant\n")
        f.write("- `ablation_feature_importance.png`: Visualization\n")
        f.write("- `ABLATION_REPORT.md`: This report\n\n")
    
    print(f"Generated report: {report_path}")


def main():
    """Main analysis pipeline."""
    print("="*60)
    print("Analyzing Edge Feature Ablation Results")
    print("="*60)
    
    # Load results
    results = load_results()
    
    # Compute summary statistics
    print("\nComputing summary statistics...")
    summary_df = compute_summary_stats(results)
    
    # Save summary CSV
    summary_df.to_csv(SUMMARY_CSV, index=False)
    print(f"Saved summary to {SUMMARY_CSV}")
    
    # Print summary table
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    print(summary_df.to_string(index=False))
    
    # Compute feature importance
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE")
    print("="*60)
    importance_df = compute_feature_importance(summary_df)
    print(importance_df.to_string(index=False))
    
    # Create visualization
    print("\n" + "="*60)
    print("Generating visualization...")
    create_visualization(summary_df, importance_df)
    
    # Generate report
    print("\n" + "="*60)
    print("Generating markdown report...")
    generate_report(summary_df, importance_df)
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)
    print(f"\nOutput files:")
    print(f"  - {SUMMARY_CSV}")
    print(f"  - {IMPORTANCE_PNG}")
    print(f"  - {RESULTS_DIR / 'ABLATION_REPORT.md'}")


if __name__ == "__main__":
    main()
