"""
Edge Feature Ablation Study for OMEGA-C
Island 1 - Autonomous FunSearch Agent

Systematically test which edge features are most important for GNN performance.

Edge Features (9 dims total):
1. synapse_weight: Synapse count/weight (1 dim)
2. source_nt: Source neuron NT type one-hot (4 dims)
3. target_nt: Target neuron NT type one-hot (4 dims)

Run with: python run_ablation.py
"""
import os
import sys
import json
import time
import random
from pathlib import Path
from typing import List, Dict

import numpy as np
import torch

from gnn_message_evaluator import (
    load_flywire_neuron_graph,
    evaluate_message_function_callable,
    message_baseline_simple
)

# Set up results directory
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

# Ablation variants
ABLATION_VARIANTS = {
    # Removal experiments: Start with all features, remove one at a time
    'baseline': ['synapse_weight', 'source_nt', 'target_nt'],
    'no_synapse': ['source_nt', 'target_nt'],
    'no_source_nt': ['synapse_weight', 'target_nt'],
    'no_target_nt': ['synapse_weight', 'source_nt'],
    'no_nts': ['synapse_weight'],
    
    # Addition experiments: Start minimal, add one at a time
    'minimal': ['synapse_weight'],
    'syn_plus_source': ['synapse_weight', 'source_nt'],
    'syn_plus_target': ['synapse_weight', 'target_nt'],
    'source_plus_target': ['source_nt', 'target_nt'],
    'all_features': ['synapse_weight', 'source_nt', 'target_nt'],
}

# Number of random seeds to test per variant
NUM_SEEDS = 3
BASE_SEED = 42
EPOCHS = 150  # Use 150 epochs for faster ablation

def run_ablation_experiment(variant_name: str, features: List[str], seed: int) -> Dict:
    """Run a single ablation experiment with given features and seed."""
    print(f"\n{'='*60}")
    print(f"Variant: {variant_name} | Seed: {seed}")
    print(f"Features: {features}")
    print(f"{'='*60}")
    
    # Set seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    start_time = time.time()
    
    # Load data with specific edge features
    print(f"Loading graph with features: {features}...")
    data = load_flywire_neuron_graph(edge_features_to_use=features)
    
    print(f"Graph: {data.num_nodes} nodes, {data.num_edges} edges")
    print(f"Edge features: {data.edge_attr.shape[1]} dims")
    
    # Evaluate using simple baseline message function
    f1_score, description = evaluate_message_function_callable(
        message_baseline_simple,
        data,
        epochs=EPOCHS,
        verbose=False,
        edge_features_to_use=features
    )
    
    elapsed = time.time() - start_time
    
    result = {
        'variant_name': variant_name,
        'features': features,
        'num_features': data.edge_attr.shape[1],
        'seed': seed,
        'f1_macro': float(f1_score),
        'description': description,
        'elapsed_seconds': elapsed,
        'epochs': EPOCHS,
        'num_nodes': int(data.num_nodes),
        'num_edges': int(data.num_edges)
    }
    
    print(f"\nResult: F1={f1_score:.4f} ({elapsed:.1f}s)")
    
    return result


def main():
    """Run full ablation study."""
    print("="*60)
    print("OMEGA-C Edge Feature Ablation Study")
    print("Island 1 - Autonomous FunSearch Agent")
    print("="*60)
    print(f"\nTesting {len(ABLATION_VARIANTS)} variants x {NUM_SEEDS} seeds = {len(ABLATION_VARIANTS) * NUM_SEEDS} runs")
    print(f"Estimated time: ~{len(ABLATION_VARIANTS) * NUM_SEEDS * 0.5:.0f} minutes\n")
    
    all_results = []
    
    # Run ablation experiments
    total_runs = len(ABLATION_VARIANTS) * NUM_SEEDS
    run_count = 0
    
    for variant_name, features in ABLATION_VARIANTS.items():
        variant_results = []
        
        for seed_offset in range(NUM_SEEDS):
            run_count += 1
            seed = BASE_SEED + seed_offset
            
            print(f"\n[Run {run_count}/{total_runs}]")
            
            try:
                result = run_ablation_experiment(variant_name, features, seed)
                variant_results.append(result)
                all_results.append(result)
                
                # Save intermediate results after each run
                output_file = RESULTS_DIR / "ablation_results.json"
                with open(output_file, 'w') as f:
                    json.dump(all_results, f, indent=2)
                
            except Exception as e:
                print(f"ERROR in {variant_name} (seed {seed}): {e}")
                import traceback
                traceback.print_exc()
        
        # Print summary for this variant
        if variant_results:
            f1_scores = [r['f1_macro'] for r in variant_results]
            mean_f1 = np.mean(f1_scores)
            std_f1 = np.std(f1_scores)
            print(f"\n{variant_name} Summary: F1 = {mean_f1:.4f} ± {std_f1:.4f}")
    
    # Save final results
    output_file = RESULTS_DIR / "ablation_results.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Ablation study complete!")
    print(f"Results saved to: {output_file}")
    print(f"Total runs: {len(all_results)}")
    print(f"{'='*60}")
    
    # Print summary table
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    print(f"{'Variant':<25} {'Features':<30} {'Mean F1':<12} {'Std F1':<10}")
    print("-"*60)
    
    for variant_name in ABLATION_VARIANTS.keys():
        variant_results = [r for r in all_results if r['variant_name'] == variant_name]
        if variant_results:
            f1_scores = [r['f1_macro'] for r in variant_results]
            mean_f1 = np.mean(f1_scores)
            std_f1 = np.std(f1_scores)
            num_feats = variant_results[0]['num_features']
            print(f"{variant_name:<25} {num_feats} dims {mean_f1:>10.4f}    ± {std_f1:.4f}")
    
    print("="*60)


if __name__ == "__main__":
    main()
