"""
Cross-Validation for Paper C: LLM-Evolved GNN Message Functions
================================================================

Evaluates the best evolved message functions AND standard baselines
with 5 random seeds to produce confidence intervals for publication.

Two pipelines:
  1. Synthetic connectome (used during evolution) — primary results
  2. FlyWire real connectome — transfer validation

Usage:
  python cross_validate.py                 # Full cross-validation (5 seeds, both pipelines)
  python cross_validate.py --seeds 3       # Quick test with 3 seeds
  python cross_validate.py --synthetic-only # Skip FlyWire pipeline
"""

import os
import sys
import json
import time
import argparse
import random
from pathlib import Path
from typing import Callable, Tuple, Dict, List, Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from gnn_message_evaluator import (
    set_seed,
    generate_synthetic_connectome,
    train_and_evaluate,
    PluggableMessageGNN,
    load_flywire_neuron_graph,
    CustomMessageGNN,
    GNNClassifier,
    BaselineGAT,
    train_model,
    evaluate_model,
    device,
)
from torch_geometric.data import Data

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

# ============================================================================
# EVOLVED MESSAGE FUNCTIONS
# ============================================================================

# Best evolved function — Qwen2.5-Coder 7B, Generation 13, F1=0.9018
def best_qwen_message(x_j, x_i, edge_attr=None):
    """Best evolved: Attention-gated Hadamard with ratio features."""
    diff = torch.abs(x_j - x_i)
    ratio = x_i / (x_j + 1e-8)
    hadamard = x_j * x_i
    msg = torch.tanh(diff + hadamard + ratio)
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    attention = torch.sigmoid(hadamard * edge_attr)
    gate = torch.sigmoid(x_i * hadamard * ratio)
    return attention * gate * msg


# Best evolved function — DeepSeek-Coder 6.7B, Generation 0, F1=0.8658
def best_deepseek_message(x_j, x_i, edge_attr=None):
    """Best DeepSeek: Edge-weighted difference."""
    diff = x_j - x_i
    if edge_attr is not None:
        return diff * edge_attr.view(-1, 1)
    return diff


# Rank 2 Qwen — F1=0.8987 (relu-tanh pathway)
def qwen_rank2_message(x_j, x_i, edge_attr=None):
    """Rank 2 Qwen: Relu-tanh pathway with clamped edge modulation."""
    diff = torch.abs(x_j - x_i)
    ratio = (x_j + x_i) / (x_j + x_i + 1e-8)
    hadamard = x_j * x_i
    attention = torch.sigmoid(diff * edge_attr.view(-1, 1))
    gate = torch.sigmoid(x_i)
    msg = (ratio + hadamard) * attention * gate
    tanh_msg = torch.tanh(msg)
    relu_msg = F.relu(tanh_msg)
    if edge_attr is not None:
        edge_weight_modulation = torch.clamp(edge_attr.view(-1, 1), min=0.5, max=2.0)
        msg *= edge_weight_modulation
    return relu_msg


# Rank 6 Qwen — F1=0.8980 (attention-gated residual)
def qwen_rank6_message(x_j, x_i, edge_attr=None):
    """Rank 6 Qwen: Attention-weighted gated residual."""
    diff = torch.abs(x_j - x_i)
    attention = torch.sigmoid(-diff) * (x_j * x_i)
    gated = torch.sigmoid(x_i) * x_j
    msg = (gated * attention + x_i * (1 - attention)) * edge_attr.view(-1, 1) \
        if edge_attr is not None else gated * attention + x_i * (1 - attention)
    return msg


# Best evolved function — DeepSeek-R1 7B (Qwen distill), Generation 27, F1=0.8923
def best_r1_message(x_j, x_i, edge_attr=None):
    """Best R1: Residual + additive/multiplicative attention with explicit weights."""
    if edge_attr is not None:
        scaled_diff = (x_j - x_i) * 0.5
        additive_attn = torch.sigmoid(scaled_diff)
        tanh_sum = torch.tanh(x_j + x_i)
        scaled_tanh = tanh_sum * 0.5
        multiplicative_attn = torch.relu(scaled_tanh)
    else:
        scaled_diff = (x_j - x_i) * 1.0
        additive_attn = torch.sigmoid(scaled_diff)
        tanh_sum = torch.tanh(x_j + x_i)
        scaled_tanh = tanh_sum * 1.0
        multiplicative_attn = torch.relu(scaled_tanh)
    alpha = 0.6
    beta = 0.4
    combined = (x_i +
                additive_attn * x_j * alpha +
                multiplicative_attn * tanh_sum * beta)
    return combined


# ============================================================================
# BASELINE MESSAGE FUNCTIONS
# ============================================================================

def baseline_simple(x_j, x_i, edge_attr=None):
    """Baseline: Pass source features unchanged."""
    return x_j


def baseline_weighted(x_j, x_i, edge_attr=None):
    """Baseline: Scale by edge weight."""
    if edge_attr is not None:
        return x_j * edge_attr.view(-1, 1)
    return x_j


def baseline_attention(x_j, x_i, edge_attr=None):
    """Baseline: Dot-product attention."""
    attn = torch.sum(x_j * x_i, dim=-1, keepdim=True)
    attn = torch.sigmoid(attn)
    return x_j * attn


def baseline_difference(x_j, x_i, edge_attr=None):
    """Baseline: Feature differences."""
    diff = x_j - x_i
    if edge_attr is not None:
        return diff * edge_attr.view(-1, 1)
    return diff


def baseline_gated(x_j, x_i, edge_attr=None):
    """Baseline: Sigmoid-gated source features."""
    gate = torch.sigmoid(x_i)
    msg = x_j * gate
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    return msg


def baseline_hadamard(x_j, x_i, edge_attr=None):
    """Baseline: Element-wise (Hadamard) product."""
    msg = x_j * x_i
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    return msg


def baseline_sum(x_j, x_i, edge_attr=None):
    """Baseline: Additive combination."""
    msg = x_j + x_i
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    return msg


# ============================================================================
# SYNTHETIC PIPELINE CROSS-VALIDATION
# ============================================================================

def cross_validate_synthetic(message_fn: Callable, fn_name: str,
                              seeds: List[int], n_nodes: int = 500,
                              hidden_dim: int = 64, epochs: int = 100,
                              n_trials: int = 3, verbose: bool = False
                              ) -> Dict[str, Any]:
    """
    Cross-validate a message function on the synthetic connectome pipeline.
    
    This is the SAME pipeline used during FunSearch evolution:
    - generate_synthetic_connectome() creates the graph
    - PluggableMessageGNN + train_and_evaluate() trains and evaluates
    - 3 trials averaged per seed (matching evolution evaluation)
    """
    all_f1s = []
    per_seed_results = []
    
    for seed in seeds:
        print(f"  Seed {seed}...", end=" ", flush=True)
        t0 = time.time()
        
        # Generate graph with this seed (same as evolution)
        data, info = generate_synthetic_connectome(n_nodes=n_nodes, seed=seed)
        
        trial_f1s = []
        trial_metrics = []
        for trial in range(n_trials):
            trial_seed = seed + trial * 100
            f1, metrics = train_and_evaluate(
                data, message_fn, hidden_dim=hidden_dim, epochs=epochs,
                seed=trial_seed, verbose=False
            )
            trial_f1s.append(f1)
            trial_metrics.append(metrics)
        
        avg_f1 = np.mean(trial_f1s)
        std_f1 = np.std(trial_f1s)
        elapsed = time.time() - t0
        
        all_f1s.extend(trial_f1s)
        per_seed_results.append({
            'seed': seed,
            'avg_f1': float(avg_f1),
            'std_f1': float(std_f1),
            'trial_f1s': [float(f) for f in trial_f1s],
            'trial_metrics': trial_metrics,
            'elapsed_seconds': elapsed,
        })
        
        print(f"F1={avg_f1:.4f}±{std_f1:.4f} ({elapsed:.1f}s)")
    
    overall_mean = float(np.mean(all_f1s))
    overall_std = float(np.std(all_f1s))
    # 95% CI: mean ± 1.96 * std / sqrt(n)
    n = len(all_f1s)
    ci_95 = 1.96 * overall_std / np.sqrt(n)
    
    return {
        'function_name': fn_name,
        'pipeline': 'synthetic',
        'n_nodes': n_nodes,
        'n_seeds': len(seeds),
        'n_trials_per_seed': n_trials,
        'total_evaluations': n,
        'mean_f1': overall_mean,
        'std_f1': overall_std,
        'ci_95_lower': float(overall_mean - ci_95),
        'ci_95_upper': float(overall_mean + ci_95),
        'ci_95_margin': float(ci_95),
        'min_f1': float(np.min(all_f1s)),
        'max_f1': float(np.max(all_f1s)),
        'all_f1s': [float(f) for f in all_f1s],
        'per_seed': per_seed_results,
    }


# ============================================================================
# FLYWIRE REAL DATA CROSS-VALIDATION
# ============================================================================

def cross_validate_flywire(message_fn: Callable, fn_name: str,
                            seeds: List[int], epochs: int = 200,
                            verbose: bool = False) -> Dict[str, Any]:
    """
    Cross-validate on the real FlyWire connectome.
    
    Uses PluggableMessageGNN (same architecture as synthetic/evolution pipeline)
    with FlyWire real data. Edge features are reduced to scalar synapse weight
    (column 0) to match the format the message functions were evolved for.
    """
    # Load data once (cached)
    data = load_flywire_neuron_graph()
    num_nodes = data.num_nodes
    
    # Reduce edge_attr to scalar synapse weight (col 0) — matches evolution format
    # and is the best single feature per ablation study (F1=0.648 vs 0.550 for all 9)
    scalar_edge_attr = data.edge_attr[:, 0:1]  # Keep shape [num_edges, 1]
    
    all_f1s = []
    per_seed_results = []
    
    for seed in seeds:
        print(f"  Seed {seed}...", end=" ", flush=True)
        t0 = time.time()
        set_seed(seed)
        
        # Create fresh splits with this seed
        indices = np.arange(num_nodes)
        train_idx, test_idx = train_test_split(
            indices, test_size=0.3, random_state=seed,
            stratify=data.y.numpy()
        )
        train_idx, val_idx = train_test_split(
            train_idx, test_size=0.2, random_state=seed,
            stratify=data.y[train_idx].numpy()
        )
        
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True
        
        # Use PluggableMessageGNN — same architecture as evolution pipeline
        # This ensures message functions receive tensors in the same format
        # they were evolved for: x_j/x_i [num_edges, hidden_dim], edge_attr [num_edges, 1]
        model = PluggableMessageGNN(
            in_channels=data.num_node_features,
            hidden_channels=64,
            out_channels=3,
            message_fn=message_fn
        )
        
        # Create a modified data object with scalar edge weights
        flywire_data = Data(
            x=data.x,
            edge_index=data.edge_index,
            edge_attr=scalar_edge_attr,
            y=data.y,
        )
        
        # Train with PluggableMessageGNN (it has its own forward that handles edge_attr)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        criterion = torch.nn.CrossEntropyLoss()
        
        best_val_f1 = 0
        best_state = None
        patience_counter = 0
        
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            out = model(flywire_data.x, flywire_data.edge_index, flywire_data.edge_attr)
            loss = criterion(out[train_mask], flywire_data.y[train_mask])
            loss.backward()
            optimizer.step()
            
            model.eval()
            with torch.no_grad():
                out = model(flywire_data.x, flywire_data.edge_index, flywire_data.edge_attr)
                val_pred = out[val_mask].argmax(dim=1)
                val_f1 = f1_score(flywire_data.y[val_mask].numpy(), val_pred.numpy(),
                                  average='macro', zero_division=0)
            
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = model.state_dict()
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= 20:
                break
        
        if best_state is not None:
            model.load_state_dict(best_state)
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            out = model(flywire_data.x, flywire_data.edge_index, flywire_data.edge_attr)
            pred = out[test_mask].argmax(dim=1)
        
        y_true = flywire_data.y[test_mask].numpy()
        y_pred = pred.numpy()
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        metrics = {
            'f1_hub': float(f1_per_class[0]) if len(f1_per_class) > 0 else 0.0,
            'f1_broadcast': float(f1_per_class[1]) if len(f1_per_class) > 1 else 0.0,
            'f1_integrate': float(f1_per_class[2]) if len(f1_per_class) > 2 else 0.0,
        }
        
        elapsed = time.time() - t0
        all_f1s.append(f1)
        
        per_seed_results.append({
            'seed': seed,
            'f1_macro': float(f1),
            'f1_hub': metrics['f1_hub'],
            'f1_broadcast': metrics['f1_broadcast'],
            'f1_integrate': metrics['f1_integrate'],
            'elapsed_seconds': elapsed,
        })
        
        print(f"F1={f1:.4f} (H={metrics['f1_hub']:.3f} B={metrics['f1_broadcast']:.3f} "
              f"I={metrics['f1_integrate']:.3f}) ({elapsed:.1f}s)")
    
    overall_mean = float(np.mean(all_f1s))
    overall_std = float(np.std(all_f1s))
    n = len(all_f1s)
    ci_95 = 1.96 * overall_std / np.sqrt(n)
    
    return {
        'function_name': fn_name,
        'pipeline': 'flywire',
        'n_seeds': len(seeds),
        'mean_f1': overall_mean,
        'std_f1': overall_std,
        'ci_95_lower': float(overall_mean - ci_95),
        'ci_95_upper': float(overall_mean + ci_95),
        'ci_95_margin': float(ci_95),
        'min_f1': float(np.min(all_f1s)),
        'max_f1': float(np.max(all_f1s)),
        'all_f1s': [float(f) for f in all_f1s],
        'per_seed': per_seed_results,
    }


# ============================================================================
# GAT BASELINE ON FLYWIRE (for comparison table)
# ============================================================================

def cross_validate_gat_flywire(seeds: List[int], epochs: int = 200) -> Dict[str, Any]:
    """Cross-validate standard GAT on FlyWire real data."""
    data = load_flywire_neuron_graph()
    num_nodes = data.num_nodes
    
    all_f1s = []
    per_seed_results = []
    
    for seed in seeds:
        print(f"  Seed {seed}...", end=" ", flush=True)
        t0 = time.time()
        set_seed(seed)
        
        indices = np.arange(num_nodes)
        train_idx, test_idx = train_test_split(
            indices, test_size=0.3, random_state=seed,
            stratify=data.y.numpy()
        )
        train_idx, val_idx = train_test_split(
            train_idx, test_size=0.2, random_state=seed,
            stratify=data.y[train_idx].numpy()
        )
        
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True
        
        model = BaselineGAT(data.num_node_features, hidden_channels=32, out_channels=3)
        model = train_model(model, data, train_mask, val_mask,
                           epochs=epochs, verbose=False)
        f1, metrics = evaluate_model(model, data, test_mask)
        
        elapsed = time.time() - t0
        all_f1s.append(f1)
        per_seed_results.append({
            'seed': seed,
            'f1_macro': float(f1),
            'f1_hub': float(metrics['f1_hub']),
            'f1_broadcast': float(metrics['f1_broadcast']),
            'f1_integrate': float(metrics['f1_integrate']),
            'elapsed_seconds': elapsed,
        })
        print(f"F1={f1:.4f} ({elapsed:.1f}s)")
    
    overall_mean = float(np.mean(all_f1s))
    overall_std = float(np.std(all_f1s))
    n = len(all_f1s)
    ci_95 = 1.96 * overall_std / np.sqrt(n)
    
    return {
        'function_name': 'GAT (4-head)',
        'pipeline': 'flywire',
        'n_seeds': len(seeds),
        'mean_f1': overall_mean,
        'std_f1': overall_std,
        'ci_95_lower': float(overall_mean - ci_95),
        'ci_95_upper': float(overall_mean + ci_95),
        'ci_95_margin': float(ci_95),
        'all_f1s': [float(f) for f in all_f1s],
        'per_seed': per_seed_results,
    }


# ============================================================================
# PRINT RESULTS TABLE
# ============================================================================

def print_results_table(results: List[Dict], title: str):
    """Print a formatted comparison table."""
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}")
    print(f"{'Function':<35} {'Mean F1':>8} {'±Std':>7} {'95% CI':>20} {'n':>4}")
    print(f"{'-'*35} {'-'*8} {'-'*7} {'-'*20} {'-'*4}")
    
    # Sort by mean F1 descending
    sorted_results = sorted(results, key=lambda x: x['mean_f1'], reverse=True)
    
    for r in sorted_results:
        ci = f"[{r['ci_95_lower']:.4f}, {r['ci_95_upper']:.4f}]"
        n = r.get('total_evaluations', r.get('n_seeds', '?'))
        print(f"{r['function_name']:<35} {r['mean_f1']:>8.4f} {r['std_f1']:>7.4f} {ci:>20} {n:>4}")
    
    print()


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Cross-validation for Paper C: GNN Message Evolution"
    )
    parser.add_argument("--seeds", type=int, default=5,
                       help="Number of random seeds (default: 5)")
    parser.add_argument("--synthetic-only", action="store_true",
                       help="Only run synthetic pipeline")
    parser.add_argument("--flywire-only", action="store_true",
                       help="Only run FlyWire pipeline")
    parser.add_argument("--quick", action="store_true",
                       help="Quick mode: 2 seeds, fewer epochs")
    parser.add_argument("--verbose", action="store_true")
    
    args = parser.parse_args()
    
    # Configure seeds
    if args.quick:
        seeds = [42, 142]
        synth_epochs = 50
        flywire_epochs = 100
    else:
        seed_base = [42, 142, 242, 342, 442]
        seeds = seed_base[:args.seeds]
        synth_epochs = 100
        flywire_epochs = 200
    
    print("=" * 80)
    print("  PAPER C: Cross-Validation for LLM-Evolved GNN Message Functions")
    print("=" * 80)
    print(f"  Seeds: {seeds}")
    print(f"  Device: {device}")
    print(f"  Synthetic epochs: {synth_epochs}")
    print(f"  FlyWire epochs: {flywire_epochs}")
    print()
    
    all_results = {
        'synthetic': [],
        'flywire': [],
    }
    
    # ====================================================================
    # PART 1: SYNTHETIC CONNECTOME (primary evaluation — same as evolution)
    # ====================================================================
    if not args.flywire_only:
        print("\n" + "=" * 80)
        print("  PART 1: Synthetic Connectome Pipeline")
        print("  (Same pipeline used during FunSearch evolution)")
        print("=" * 80)
        
        functions_to_test = [
            (best_qwen_message, "Best Evolved (Qwen)"),
            (best_deepseek_message, "Best Evolved (DeepSeek)"),
            (best_r1_message, "Best Evolved (R1)"),
            (qwen_rank2_message, "Rank 2 Evolved (Qwen)"),
            (qwen_rank6_message, "Rank 6 Evolved (Qwen)"),
            (baseline_simple, "Baseline: Simple"),
            (baseline_weighted, "Baseline: Weighted"),
            (baseline_attention, "Baseline: Attention"),
            (baseline_difference, "Baseline: Difference"),
            (baseline_gated, "Baseline: Gated"),
            (baseline_hadamard, "Baseline: Hadamard"),
            (baseline_sum, "Baseline: Sum"),
        ]
        
        for fn, name in functions_to_test:
            print(f"\n--- {name} ---")
            result = cross_validate_synthetic(
                fn, name, seeds,
                n_nodes=500, hidden_dim=64, epochs=synth_epochs,
                n_trials=3, verbose=args.verbose
            )
            all_results['synthetic'].append(result)
        
        print_results_table(all_results['synthetic'],
                           "SYNTHETIC CONNECTOME RESULTS (500 nodes, 3 classes)")
    
    # ====================================================================
    # PART 2: FLYWIRE REAL CONNECTOME (transfer validation)
    # ====================================================================
    if not args.synthetic_only:
        print("\n" + "=" * 80)
        print("  PART 2: FlyWire Real Connectome Pipeline")
        print("  (Transfer validation — 800 labeled neurons)")
        print("=" * 80)
        
        # Now using PluggableMessageGNN with scalar edge weights (synapse weight only),
        # message functions receive batched tensors in the same format as during evolution.
        # No wrapping needed.
        flywire_functions = [
            (best_qwen_message, "Best Evolved (Qwen)"),
            (best_deepseek_message, "Best Evolved (DeepSeek)"),
            (best_r1_message, "Best Evolved (R1)"),
            (qwen_rank6_message, "Rank 6 Evolved (Qwen)"),
            (baseline_simple, "Baseline: Simple"),
            (baseline_weighted, "Baseline: Weighted"),
            (baseline_attention, "Baseline: Attention"),
            (baseline_difference, "Baseline: Difference"),
            (baseline_gated, "Baseline: Gated"),
            (baseline_hadamard, "Baseline: Hadamard"),
            (baseline_sum, "Baseline: Sum"),
        ]
        
        for fn, name in flywire_functions:
            print(f"\n--- {name} ---")
            try:
                result = cross_validate_flywire(
                    fn, name, seeds, epochs=flywire_epochs, verbose=args.verbose
                )
                all_results['flywire'].append(result)
            except Exception as e:
                print(f"  ERROR: {e}")
                all_results['flywire'].append({
                    'function_name': name,
                    'pipeline': 'flywire',
                    'error': str(e),
                    'mean_f1': 0.0,
                    'std_f1': 0.0,
                    'ci_95_lower': 0.0,
                    'ci_95_upper': 0.0,
                    'n_seeds': len(seeds),
                })
        
        # Standard GAT baseline
        print(f"\n--- GAT (4-head, standard) ---")
        try:
            gat_result = cross_validate_gat_flywire(seeds, epochs=flywire_epochs)
            all_results['flywire'].append(gat_result)
        except Exception as e:
            print(f"  ERROR: {e}")
        
        print_results_table(all_results['flywire'],
                           "FLYWIRE REAL CONNECTOME RESULTS (800 neurons, 3 classes)")
    
    # ====================================================================
    # SAVE RESULTS
    # ====================================================================
    output_file = RESULTS_DIR / "cross_validation_results.json"
    
    save_data = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'seeds': seeds,
        'config': {
            'synthetic_epochs': synth_epochs,
            'flywire_epochs': flywire_epochs,
            'synthetic_n_nodes': 500,
            'synthetic_n_trials': 3,
            'synthetic_hidden_dim': 64,
        },
        'results': all_results,
    }
    
    with open(output_file, 'w') as f:
        json.dump(save_data, f, indent=2, default=str)
    
    print(f"\n✅ Results saved to {output_file}")
    
    # ====================================================================
    # PUBLICATION SUMMARY
    # ====================================================================
    print("\n" + "=" * 80)
    print("  PUBLICATION-READY SUMMARY")
    print("=" * 80)
    
    if all_results['synthetic']:
        best_evolved = max(
            [r for r in all_results['synthetic'] if 'Evolved' in r['function_name']],
            key=lambda x: x['mean_f1']
        )
        best_baseline = max(
            [r for r in all_results['synthetic'] if 'Baseline' in r['function_name']],
            key=lambda x: x['mean_f1']
        )
        
        improvement = best_evolved['mean_f1'] - best_baseline['mean_f1']
        pct_improvement = improvement / best_baseline['mean_f1'] * 100
        
        print(f"\n  Best evolved:  {best_evolved['function_name']}")
        print(f"    F1 = {best_evolved['mean_f1']:.4f} ± {best_evolved['std_f1']:.4f}")
        print(f"    95% CI: [{best_evolved['ci_95_lower']:.4f}, {best_evolved['ci_95_upper']:.4f}]")
        print(f"\n  Best baseline: {best_baseline['function_name']}")
        print(f"    F1 = {best_baseline['mean_f1']:.4f} ± {best_baseline['std_f1']:.4f}")
        print(f"    95% CI: [{best_baseline['ci_95_lower']:.4f}, {best_baseline['ci_95_upper']:.4f}]")
        print(f"\n  Improvement: +{improvement:.4f} ({pct_improvement:.1f}%)")
        
        # Check if CIs are non-overlapping (strong evidence)
        if best_evolved['ci_95_lower'] > best_baseline['ci_95_upper']:
            print(f"  ✅ Non-overlapping 95% CIs — statistically significant improvement")
        else:
            print(f"  ⚠️ Overlapping 95% CIs — improvement may not be statistically significant")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
