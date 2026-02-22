"""
FunSearch Runner for GNN Message Function Evolution
OMEGA-C - Island 2

Main orchestration script for evolving message-passing functions.
Uses Ollama with DeepSeek-Coder for local, cost-free evolution.
"""
import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# Add to path
sys.path.insert(0, str(Path(__file__).parent))

from gnn_message_evaluator import evaluate_message_function, set_seed
from ollama_message_sampler import OllamaMessageSampler
from message_spec import (
    message_function_v1_simple,
    message_function_v2_weighted,
    message_function_v3_attention,
    message_function_v4_difference,
    message_function_v5_gated,
    message_function_v6_sum,
    message_function_v7_max,
    message_function_v8_hadamard,
)

# Island configuration
ISLAND_ID = 2
SEED = 42 + ISLAND_ID

# Paths
RESULTS_DIR = Path(__file__).parent / "results"
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
RESULTS_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)


def extract_function_code(func) -> str:
    """Extract source code from a function object."""
    import inspect
    return inspect.getsource(func)


class FunSearchEvolution:
    """
    FunSearch evolutionary algorithm for message functions.
    
    Key components:
    1. Population of message functions
    2. Fitness evaluation (F1 score)
    3. Selection (tournament)
    4. Mutation (Ollama LLM)
    5. Checkpointing and island model
    """
    
    def __init__(self, island_id: int = ISLAND_ID, seed: int = SEED,
                 population_size: int = 20, model_name: str = "deepseek-coder:6.7b",
                 output_suffix: str = ""):
        self.island_id = island_id
        self.seed = seed
        self.population_size = population_size
        self.model_name = model_name
        self.output_suffix = output_suffix
        
        set_seed(seed)
        
        self.sampler = OllamaMessageSampler(temperature=0.8, model_name=model_name)
        self.population = []
        self.generation = 0
        self.eval_count = 0
        
        # Track best
        self.best_score = 0.0
        self.best_code = None
        self.best_generation = 0
        
        # History
        self.history = []
        
    def initialize_population(self):
        """Initialize population with seed functions."""
        print(f"\n{'='*60}")
        print(f"Initializing Population - Island {self.island_id}")
        print(f"{'='*60}")
        
        seed_functions = [
            message_function_v1_simple,
            message_function_v2_weighted,
            message_function_v3_attention,
            message_function_v4_difference,
            message_function_v5_gated,
            message_function_v6_sum,
            message_function_v7_max,
            message_function_v8_hadamard,
        ]
        
        for i, func in enumerate(seed_functions, 1):
            print(f"\nEvaluating seed {i}/{len(seed_functions)}: {func.__name__}")
            
            code = extract_function_code(func)
            score, desc = evaluate_message_function(code, n_trials=3, verbose=False)
            
            self.population.append({
                "code": code,
                "score": score,
                "generation": 0,
                "parent_score": None,
                "is_seed": True,
                "function_name": func.__name__,
            })
            
            self.eval_count += 1
            
            print(f"  Score: {score:.4f} - {desc}")
            
            if score > self.best_score:
                self.best_score = score
                self.best_code = code
                self.best_generation = 0
        
        # Sort by score
        self.population.sort(key=lambda x: x['score'], reverse=True)
        
        print(f"\n{'='*60}")
        print(f"Initial Population Summary")
        print(f"{'='*60}")
        print(f"  Best score: {self.best_score:.4f}")
        print(f"  Population size: {len(self.population)}")
        print(f"  Evaluations: {self.eval_count}")
        
    def select_parent(self, tournament_size: int = 3) -> dict:
        """Select parent using tournament selection."""
        tournament = random.sample(self.population, min(tournament_size, len(self.population)))
        return max(tournament, key=lambda x: x['score'])
    
    def evolve_generation(self, n_candidates: int = 10):
        """Evolve one generation."""
        self.generation += 1
        
        print(f"\n{'='*60}")
        print(f"Generation {self.generation} - Island {self.island_id}")
        print(f"{'='*60}")
        
        new_candidates = []
        
        for i in range(n_candidates):
            print(f"\nCandidate {i+1}/{n_candidates}:")
            
            # Select parent
            parent = self.select_parent(tournament_size=3)
            print(f"  Parent score: {parent['score']:.4f}")
            
            # Generate mutation
            result = self.sampler.sample_mutation(
                parent['code'],
                parent['score'],
                population=self.population[:5]  # Top 5 for context
            )
            
            if result is None:
                print(f"  ⚠ Failed to generate valid mutation")
                continue
            
            code, metadata = result
            
            # Evaluate
            print(f"  Evaluating mutation...")
            score, desc = evaluate_message_function(code, n_trials=3, verbose=False)
            
            self.eval_count += 1
            
            candidate = {
                "code": code,
                "score": score,
                "generation": self.generation,
                "parent_score": parent['score'],
                "is_seed": False,
                "metadata": metadata,
            }
            
            new_candidates.append(candidate)
            
            print(f"  Score: {score:.4f} (parent: {parent['score']:.4f})")
            
            if score > parent['score']:
                print(f"  ✓ IMPROVEMENT: +{score - parent['score']:.4f}")
            
            if score > self.best_score:
                self.best_score = score
                self.best_code = code
                self.best_generation = self.generation
                print(f"  🎉 NEW BEST: {score:.4f}")
        
        # Update population
        self.population.extend(new_candidates)
        self.population.sort(key=lambda x: x['score'], reverse=True)
        
        # Keep top N
        self.population = self.population[:self.population_size]
        
        # Record history
        self.history.append({
            "generation": self.generation,
            "best_score": self.best_score,
            "avg_score": np.mean([p['score'] for p in self.population]),
            "population_size": len(self.population),
            "eval_count": self.eval_count,
        })
        
        # Summary
        print(f"\n{'='*60}")
        print(f"Generation {self.generation} Summary")
        print(f"{'='*60}")
        print(f"  Best score (all-time): {self.best_score:.4f} (gen {self.best_generation})")
        print(f"  Best in population: {self.population[0]['score']:.4f}")
        print(f"  Avg in population: {np.mean([p['score'] for p in self.population]):.4f}")
        print(f"  Total evaluations: {self.eval_count}")
        
    def save_checkpoint(self):
        """Save checkpoint for island model."""
        checkpoint_path = CHECKPOINT_DIR / f"island_{self.island_id}{self.output_suffix}_gen_{self.generation}.json"
        
        checkpoint = {
            "island_id": self.island_id,
            "generation": self.generation,
            "eval_count": self.eval_count,
            "best_score": self.best_score,
            "best_generation": self.best_generation,
            "best_code": self.best_code,
            "population": self.population,
            "history": self.history,
            "timestamp": datetime.now().isoformat(),
        }
        
        with open(checkpoint_path, 'w') as f:
            json.dump(checkpoint, f, indent=2)
        
        print(f"\n💾 Checkpoint saved: {checkpoint_path.name}")
        
        return checkpoint_path
    
    def load_other_islands(self):
        """Load top candidates from other islands for migration."""
        immigrants = []
        
        for ckpt_file in CHECKPOINT_DIR.glob("island_*.json"):
            # Skip own checkpoints
            if f"island_{self.island_id}_" in ckpt_file.name:
                continue
            
            try:
                with open(ckpt_file) as f:
                    data = json.load(f)
                
                # Take top 2 from each island
                other_population = data.get("population", [])
                top_2 = sorted(other_population, key=lambda x: x['score'], reverse=True)[:2]
                
                for prog in top_2:
                    prog['immigrant'] = True
                    prog['source_island'] = data['island_id']
                    immigrants.append(prog)
                
            except Exception as e:
                print(f"  ⚠ Failed to load {ckpt_file.name}: {e}")
        
        if immigrants:
            print(f"\n🌍 Loaded {len(immigrants)} immigrants from other islands")
            
            # Add to population
            self.population.extend(immigrants)
            self.population.sort(key=lambda x: x['score'], reverse=True)
            self.population = self.population[:self.population_size]
    
    def run(self, n_generations: int = 100, checkpoint_interval: int = 20,
            candidates_per_gen: int = 10):
        """Run the full evolution."""
        print(f"\n{'='*60}")
        print(f"FunSearch Evolution - Island {self.island_id}")
        print(f"{'='*60}")
        print(f"  Generations: {n_generations}")
        print(f"  Candidates per generation: {candidates_per_gen}")
        print(f"  Checkpoint interval: {checkpoint_interval}")
        print(f"  Population size: {self.population_size}")
        print(f"  Seed: {self.seed}")
        
        # Initialize
        self.initialize_population()
        
        # Evolve
        for gen in range(1, n_generations + 1):
            self.evolve_generation(n_candidates=candidates_per_gen)
            
            # Checkpoint
            if gen % checkpoint_interval == 0:
                self.save_checkpoint()
                self.load_other_islands()
        
        # Final checkpoint
        self.save_checkpoint()
        
        # Save final results
        self.save_results()
        
        print(f"\n{'='*60}")
        print(f"Evolution Complete")
        print(f"{'='*60}")
        print(f"  Best score: {self.best_score:.4f}")
        print(f"  Best generation: {self.best_generation}")
        print(f"  Total evaluations: {self.eval_count}")
        
    def save_results(self):
        """Save final results."""
        results_path = RESULTS_DIR / f"island_{self.island_id}{self.output_suffix}_final.json"
        
        results = {
            "island_id": self.island_id,
            "model_name": self.model_name,
            "seed": self.seed,
            "final_generation": self.generation,
            "total_evaluations": self.eval_count,
            "best_score": self.best_score,
            "best_generation": self.best_generation,
            "best_code": self.best_code,
            "top_10": self.population[:10],
            "history": self.history,
            "timestamp": datetime.now().isoformat(),
        }
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n💾 Results saved: {results_path}")
        
        # Save top 5 as executable Python
        top5_path = RESULTS_DIR / f"island_{self.island_id}{self.output_suffix}_top5.py"
        
        with open(top5_path, 'w') as f:
            f.write(f"# Top 5 Message Functions - Island {self.island_id}\n")
            f.write(f"# Generated: {datetime.now().isoformat()}\n\n")
            
            for i, prog in enumerate(self.population[:5], 1):
                f.write(f"\n{'#'*60}\n")
                f.write(f"# Rank {i}: F1 Score = {prog['score']:.4f}\n")
                f.write(f"# Generation: {prog.get('generation', 'seed')}\n")
                f.write(f"{'#'*60}\n\n")
                f.write(prog['code'])
                f.write("\n\n")
        
        print(f"💾 Top 5 functions saved: {top5_path}")


def main():
    parser = argparse.ArgumentParser(description="FunSearch for GNN message functions")
    parser.add_argument("--generations", type=int, default=100,
                       help="Number of generations to run")
    parser.add_argument("--candidates", type=int, default=10,
                       help="Candidates per generation")
    parser.add_argument("--checkpoint-interval", type=int, default=20,
                       help="Checkpoint every N generations")
    parser.add_argument("--population-size", type=int, default=20,
                       help="Population size")
    parser.add_argument("--test", action="store_true",
                       help="Run short test (5 generations)")
    parser.add_argument("--model", type=str, default="qwen2.5-coder:7b-instruct",
                       help="Ollama model to use (e.g., deepseek-coder:6.7b)")
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed (default: 42 + island_id)")
    parser.add_argument("--output-suffix", type=str, default="",
                       help="Suffix for output files (e.g., '_qwen' for qwen comparison)")
    
    args = parser.parse_args()
    
    if args.test:
        print("\n[TEST MODE] Running 5 generations\n")
        args.generations = 5
        args.candidates = 3
    
    # Determine seed
    actual_seed = args.seed if args.seed is not None else SEED
    
    print(f"\n{'='*60}")
    print(f"OMEGA-C FunSearch")
    print(f"{'='*60}")
    print(f"Model: {args.model}")
    print(f"Seed: {actual_seed}")
    print(f"Generations: {args.generations}")
    print(f"Candidates/gen: {args.candidates}")
    print(f"{'='*60}\n")
    
    # Create and run evolution
    evolution = FunSearchEvolution(
        island_id=ISLAND_ID,
        seed=actual_seed,
        population_size=args.population_size,
        model_name=args.model,
        output_suffix=args.output_suffix
    )
    
    evolution.run(
        n_generations=args.generations,
        checkpoint_interval=args.checkpoint_interval,
        candidates_per_gen=args.candidates
    )


if __name__ == "__main__":
    main()
