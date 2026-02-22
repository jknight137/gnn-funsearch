"""
Generate publication figures for Paper C: GNN Message Function Evolution
Uses existing experiment data from omega_c/results/

Figures:
1. Evolution trajectory (F1 vs generation) for all LLM backends
2. Cross-validation comparison bar chart with 95% CI
3. Edge feature ablation bar chart

Run with: conda run -n research-accelerator python generate_paper_figures.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# Paths
RESULTS_DIR = Path(__file__).parent / "results"
FIGURES_DIR = Path(__file__).parent.parent / "papers" / "drafts" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Style
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def load_json(path):
    with open(path) as f:
        return json.load(f)


def figure1_evolution_trajectory():
    """
    Figure 1: Evolution trajectory showing best F1 vs generation
    for all LLM backends.
    """
    print("Generating Figure 1: Evolution trajectory...")

    fig, ax = plt.subplots(figsize=(6, 4))

    # Qwen2.5-Coder 7B (30 generations)
    qwen = load_json(RESULTS_DIR / "island_2_qwen_final.json")
    qwen_gens = [h['generation'] for h in qwen['history']]
    qwen_best = [h['best_score'] for h in qwen['history']]
    qwen_avg = [h['avg_score'] for h in qwen['history']]

    ax.plot(qwen_gens, qwen_best, 'o-', color='#2196F3', linewidth=2,
            markersize=4, label=f'Qwen2.5-Coder 7B (best: {max(qwen_best):.3f})', zorder=3)
    ax.fill_between(qwen_gens, qwen_avg, qwen_best, alpha=0.15, color='#2196F3')

    # DeepSeek-R1 7B (30 generations)
    r1 = load_json(RESULTS_DIR / "island_2_r1_final.json")
    r1_gens = [h['generation'] for h in r1['history']]
    r1_best = [h['best_score'] for h in r1['history']]
    r1_avg = [h['avg_score'] for h in r1['history']]

    ax.plot(r1_gens, r1_best, 's-', color='#FF9800', linewidth=2,
            markersize=4, label=f'DeepSeek-R1 7B (best: {max(r1_best):.3f})', zorder=3)
    ax.fill_between(r1_gens, r1_avg, r1_best, alpha=0.15, color='#FF9800')

    # DeepSeek-Coder 6.7B (5 generations)
    ds = load_json(RESULTS_DIR / "island_2_final.json")
    ds_gens = [h['generation'] for h in ds['history']]
    ds_best = [h['best_score'] for h in ds['history']]

    ax.plot(ds_gens, ds_best, 'D-', color='#4CAF50', linewidth=2,
            markersize=4, label=f'DeepSeek-Coder 6.7B (best: {max(ds_best):.3f})', zorder=3)

    # Reference lines for baselines
    ax.axhline(y=0.902, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.text(31, 0.902, 'Difference baseline', fontsize=8, color='gray',
            va='bottom', ha='right')
    ax.axhline(y=0.537, color='gray', linestyle=':', alpha=0.3, linewidth=1)
    ax.text(31, 0.537, 'Simple baseline', fontsize=8, color='gray',
            va='bottom', ha='right')

    # Mark Qwen peak
    peak_gen = qwen_gens[np.argmax(qwen_best)]
    peak_val = max(qwen_best)
    ax.annotate(f'Peak: F1={peak_val:.3f}\n(gen {peak_gen})',
                xy=(peak_gen, peak_val), xytext=(peak_gen + 5, peak_val - 0.01),
                fontsize=8, arrowprops=dict(arrowstyle='->', color='#2196F3'),
                color='#2196F3')

    ax.set_xlabel('Generation')
    ax.set_ylabel('Macro F1 Score')
    ax.set_title('FunSearch Evolution: LLM Backend Comparison')
    ax.legend(loc='lower right')
    ax.set_xlim(0, 32)
    ax.set_ylim(0.5, 0.92)
    ax.grid(True, alpha=0.3)

    out_path = FIGURES_DIR / "figure_c1_evolution_trajectory.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def figure2_crossvalidation():
    """
    Figure 2: Cross-validation comparison bar chart.
    Two panels: (a) Synthetic benchmark, (b) FlyWire real connectome
    """
    print("Generating Figure 2: Cross-validation comparison...")

    cv = load_json(RESULTS_DIR / "cross_validation_results.json")

    # Extract FlyWire results
    flywire = cv['results']['flywire']

    # Sort by mean F1
    flywire_sorted = sorted(flywire, key=lambda x: x['mean_f1'], reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # --- Panel A: Synthetic benchmark (from paper draft Table 3.4) ---
    # Use the cross-validation data from the paper draft
    synth_data = [
        ("Rank 6 Evolved\n(Qwen)", 0.9112, 0.0428),
        ("Best Evolved\n(Qwen)", 0.9021, 0.0455),
        ("Best Evolved\n(DeepSeek)", 0.9021, 0.0375),
        ("Difference", 0.9021, 0.0375),
        ("Hadamard", 0.8863, 0.0420),
        ("Sum", 0.8846, 0.0408),
        ("Gated", 0.6466, 0.0665),
        ("Attention", 0.5481, 0.0341),
        ("Simple", 0.5366, 0.0323),
        ("Weighted", 0.4686, 0.0249),
    ]

    names_s = [d[0] for d in synth_data]
    means_s = [d[1] for d in synth_data]
    stds_s = [d[2] for d in synth_data]
    ci95_s = [1.96 * s / np.sqrt(15) for s in stds_s]

    colors_s = ['#2196F3' if 'Evolved' in n else '#757575' for n in names_s]

    bars1 = ax1.barh(range(len(names_s)), means_s, xerr=ci95_s,
                     color=colors_s, alpha=0.8, capsize=3, edgecolor='white')
    ax1.set_yticks(range(len(names_s)))
    ax1.set_yticklabels(names_s, fontsize=8)
    ax1.set_xlabel('Macro F1 Score')
    ax1.set_title('(a) Synthetic Benchmark')
    ax1.set_xlim(0.3, 1.0)
    ax1.invert_yaxis()
    ax1.grid(True, axis='x', alpha=0.3)

    # --- Panel B: FlyWire real connectome ---
    names_f = []
    means_f = []
    ci95_f = []
    colors_f = []

    for entry in flywire_sorted:
        name = entry['function_name']
        short_name = name.replace('Baseline: ', '').replace('Best ', '').replace('Rank 6 ', 'R6 ')
        names_f.append(short_name)
        means_f.append(entry['mean_f1'])
        ci95_f.append(entry.get('ci_95_margin', entry['std_f1'] * 1.96 / np.sqrt(5)))
        colors_f.append('#FF9800' if 'Evolved' in name or 'GAT' in name else '#757575')

    bars2 = ax2.barh(range(len(names_f)), means_f, xerr=ci95_f,
                     color=colors_f, alpha=0.8, capsize=3, edgecolor='white')
    ax2.set_yticks(range(len(names_f)))
    ax2.set_yticklabels(names_f, fontsize=8)
    ax2.set_xlabel('Macro F1 Score')
    ax2.set_title('(b) FlyWire Real Connectome (Transfer)')
    ax2.set_xlim(0.2, 0.85)
    ax2.invert_yaxis()
    ax2.grid(True, axis='x', alpha=0.3)

    plt.tight_layout()
    out_path = FIGURES_DIR / "figure_c2_crossvalidation.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def figure3_ablation():
    """
    Figure 3: Edge feature ablation study.
    """
    print("Generating Figure 3: Ablation study...")

    ablation = load_json(RESULTS_DIR / "ablation_results.json")

    # Group by variant, compute mean/std
    from collections import defaultdict
    variant_scores = defaultdict(list)
    for entry in ablation:
        variant_scores[entry['variant_name']].append(entry['f1_macro'])

    # Compute stats
    variants = []
    for name, scores in variant_scores.items():
        variants.append({
            'name': name,
            'mean': np.mean(scores),
            'std': np.std(scores),
            'n': len(scores),
        })

    # Sort by mean F1
    variants.sort(key=lambda x: x['mean'], reverse=True)

    # Remove duplicates (baseline == all_features, etc.)
    seen = set()
    unique = []
    for v in variants:
        key = round(v['mean'], 4)
        if key not in seen:
            seen.add(key)
            unique.append(v)
    variants = unique

    fig, ax = plt.subplots(figsize=(7, 4))

    names = [v['name'].replace('_', ' ').title() for v in variants]
    means = [v['mean'] for v in variants]
    ci95 = [1.96 * v['std'] / np.sqrt(v['n']) for v in variants]

    colors = ['#4CAF50' if m == max(means) else '#2196F3' if m > 0.6 else '#FF5722'
              for m in means]

    bars = ax.barh(range(len(names)), means, xerr=ci95,
                   color=colors, alpha=0.8, capsize=3, edgecolor='white')

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel('Macro F1 Score')
    ax.set_title('Edge Feature Ablation: Less is More')
    ax.set_xlim(0.3, 0.75)
    ax.invert_yaxis()
    ax.grid(True, axis='x', alpha=0.3)

    # Annotate key finding
    ax.text(0.68, 0.2, 'Synapse weight alone\noutperforms all features',
            fontsize=8, color='#4CAF50', ha='center',
            transform=ax.transAxes)

    plt.tight_layout()
    out_path = FIGURES_DIR / "figure_c3_ablation.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    print("=" * 60)
    print("Paper C Figure Generation")
    print("=" * 60)

    paths = []
    paths.append(figure1_evolution_trajectory())
    paths.append(figure2_crossvalidation())
    paths.append(figure3_ablation())

    print(f"\nAll {len(paths)} figures generated successfully!")
    for p in paths:
        print(f"  {p}")
