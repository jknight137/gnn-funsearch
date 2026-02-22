# LLM-Evolved Message Functions for Connectome Neuron Classification

Code for "LLM-Evolved Message Functions for Connectome Neuron Classification" (Knight, 2026).

## Why This Matters

Neuroscientists now have complete wiring diagrams of entire brains -- the [FlyWire project](https://flywire.ai) mapped every neuron and synapse in the adult fruit fly. But having the map isn't enough. We need algorithms that can look at how neurons are wired together and figure out *what each neuron does*.

Graph neural networks (GNNs) are the standard tool for this, but they have a bottleneck: someone has to *design* the message-passing function -- the core algorithm that decides how information flows between neurons in the network. The standard options (GCN, GAT, GraphSAGE) were designed for social networks and citation graphs, not brains. Neuroscience data is different: directed connections, neurotransmitter types, varying synapse strengths.

**We let AI design the algorithm instead.** Using [FunSearch](https://www.nature.com/articles/s41586-023-06924-6) -- an evolutionary framework where LLMs write and improve code -- we evolved novel message-passing functions specifically for connectome data. The AI starts with simple seed functions, then iteratively mutates and selects better ones, guided by classification accuracy.

**The result:** An evolved function that combines four computational motifs -- feature differences, ratios, element-wise products, and dual sigmoid gating -- in a way that no human designed and no standard architecture captures. It outperforms all hand-designed baselines on synthetic benchmarks (F1 = 0.911 vs. next-best 0.902).

**The democratization angle:** All experiments ran on a consumer laptop with *no GPU* and *no paid API calls* -- just open-weight 7B-parameter LLMs running locally. This means any neuroscience lab can use this approach without expensive compute infrastructure.

### Key Findings

- **Evolved functions beat hand-designed ones.** Best evolved F1 = 0.911 vs. best baseline F1 = 0.902 on synthetic benchmark
- **LLM choice matters.** Qwen2.5-Coder 7B converges in 13 generations; DeepSeek-R1 takes 27; DeepSeek-Coder fails to improve beyond seeds
- **Simpler functions transfer better.** Complex evolved functions overfit to synthetic data (F1 drops to 0.47 on real FlyWire data), while simpler ones maintain F1 = 0.65
- **Less is more for edge features.** Synapse weight alone outperforms the full 9-dimensional feature set by 18%

## Results at a Glance

### Evolution Trajectory
![Evolution Trajectory](figures/figure_c1_evolution_trajectory.png)
*Three LLM backends show dramatically different evolution dynamics. Qwen2.5-Coder reaches peak performance 2x faster than DeepSeek-R1.*

### Cross-Validation
![Cross-Validation](figures/figure_c2_crossvalidation.png)
*Left: Synthetic benchmark where evolved functions excel. Right: Real FlyWire data where simpler functions transfer better -- an important lesson about overfitting.*

### Edge Feature Ablation
![Ablation](figures/figure_c3_ablation.png)
*Synapse weight alone (1 feature) outperforms the full 9-feature set. The evolved function independently "discovered" this by treating edge attributes as scalar weights.*

## The Best Evolved Function

Discovered by Qwen2.5-Coder 7B at generation 13:

```python
def message_function(x_j, x_i, edge_attr=None):
    diff = torch.abs(x_j - x_i)           # How different are connected neurons?
    ratio = x_i / (x_j + 1e-8)            # Asymmetry (broadcast vs. integrate)
    hadamard = x_j * x_i                   # Feature agreement (same-type connections)
    msg = torch.tanh(diff + hadamard + ratio)

    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)  # Synapse strength modulation

    attention = torch.sigmoid(hadamard * edge_attr)   # Attention gate
    gate = torch.sigmoid(x_i * hadamard * ratio)      # Feature gate

    return attention * gate * msg  # Dual-gated output
```

No seed function combines more than one of these motifs. The LLM discovered their *composition* through 13 generations of evolutionary refinement.

## Repository Structure

```
gnn-funsearch/
├── README.md
├── requirements.txt
├── environment.yml
├── src/
│   ├── run_funsearch.py              # Main evolution pipeline
│   ├── gnn_message_evaluator.py      # GNN evaluation framework
│   ├── message_spec.py               # Seed message functions (8 variants)
│   ├── ollama_message_sampler.py     # Local LLM mutation engine (Ollama)
│   ├── openai_sampler.py             # Cloud API sampler (OpenAI)
│   ├── cross_validate.py             # 5-seed cross-validation
│   ├── run_ablation.py               # Edge feature ablation study
│   ├── analyze_ablation.py           # Ablation analysis + figures
│   └── generate_paper_figures.py     # Publication figure generation
├── data/
│   ├── v630-all-reciprocal-pairs-s1.csv   # FlyWire connectome (180K pairs)
│   ├── hub_neurons.csv                     # Hub neuron labels (18)
│   ├── broadcast_neurons.csv               # Broadcast neuron labels (441)
│   └── integrate_neurons.csv               # Integrate neuron labels (341)
├── results/
│   ├── island_2_qwen_final.json      # Qwen 30-gen evolution history
│   ├── island_2_r1_final.json        # DeepSeek-R1 30-gen evolution history
│   ├── island_2_final.json           # DeepSeek-Coder evolution history
│   ├── cross_validation_results.json # Full CV results (synthetic + FlyWire)
│   ├── ablation_results.json         # Edge feature ablation data
│   └── ablation_summary.csv          # Ablation summary table
├── evolved_functions/
│   ├── island_2_qwen_top5.py         # Top 5 Qwen-evolved functions
│   ├── island_2_r1_top5.py           # Top 5 R1-evolved functions
│   └── island_2_top5.py              # Top 5 DeepSeek-evolved functions
└── figures/
    ├── figure_c1_evolution_trajectory.png
    ├── figure_c2_crossvalidation.png
    └── figure_c3_ablation.png
```

## Installation

```bash
git clone https://github.com/jknight137/gnn-funsearch.git
cd gnn-funsearch

# Option 1: Conda (recommended)
conda env create -f environment.yml
conda activate research-accelerator

# Option 2: Pip
pip install -r requirements.txt
```

### LLM Setup (for running evolution)

Install [Ollama](https://ollama.ai) and pull a code model:

```bash
ollama pull qwen2.5-coder:7b-instruct   # Recommended (best results)
ollama pull deepseek-r1:7b               # Alternative
```

## Quick Start

### Run Evolution

```bash
cd src

# Quick test (5 generations)
python run_funsearch.py --generations 5

# Full run with Qwen (recommended, ~1 hour on CPU)
python run_funsearch.py --generations 30 --model qwen2.5-coder:7b-instruct

# With OpenAI API backend (requires OPENAI_API_KEY)
python run_funsearch.py --backend openai --model gpt-4.1-mini --generations 30 --budget 25
```

### Evaluate Evolved Functions

```bash
# Cross-validate best functions (5 seeds x 3 trials)
python cross_validate.py

# Run ablation study
python run_ablation.py
python analyze_ablation.py

# Generate publication figures
python generate_paper_figures.py
```

### Use an Evolved Function in Your Own GNN

```python
import torch
from torch_geometric.nn import MessagePassing

def evolved_message(x_j, x_i, edge_attr=None):
    """Best evolved message function (F1=0.911 on synthetic benchmark)."""
    diff = torch.abs(x_j - x_i)
    ratio = x_i / (x_j + 1e-8)
    hadamard = x_j * x_i
    msg = torch.tanh(diff + hadamard + ratio)
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    attention = torch.sigmoid(hadamard * edge_attr)
    gate = torch.sigmoid(x_i * hadamard * ratio)
    return attention * gate * msg

# Plug into any MessagePassing GNN
class MyGNN(MessagePassing):
    def __init__(self, in_ch, out_ch):
        super().__init__(aggr='add')
        self.lin = torch.nn.Linear(in_ch, out_ch)

    def message(self, x_j, x_i, edge_attr):
        return evolved_message(x_j, x_i, edge_attr)
```

## LLM Backend Comparison

| Backend | Best F1 | Gens to Peak | Total Evals | Wall Time |
|---------|---------|-------------|-------------|-----------|
| **Qwen2.5-Coder 7B** | **0.902** | **13** | 308 | ~1 hr |
| DeepSeek-R1 7B | 0.892 | 27 | 302 | ~2 hr |
| DeepSeek-Coder 6.7B | 0.866 | 0 (seed) | 23 | -- |

All experiments: CPU-only, no GPU, no paid API calls.

## Data

Connectome data is from the [FlyWire project](https://flywire.ai) (Dorkenwald et al., 2024), comprising 800 labeled neurons and 180,799 reciprocal synaptic pairs from the adult *Drosophila* brain.

## Citation

```bibtex
@article{knight2026gnn,
  title={LLM-Evolved Message Functions for Connectome Neuron Classification},
  author={Knight, John},
  year={2026}
}
```

## Related Work

- **Paper:** [Preprint on TechRxiv] *(coming soon)*
- **FunSearch:** Romera-Paredes et al., "Mathematical discoveries from program search with large language models," *Nature* 625, 468 (2024)
- **FlyWire:** Dorkenwald et al., "Neuronal wiring diagram of an adult brain," *Nature* 634, 124 (2024)
- **Related project:** [LLM-Evolved Regularization Schedules for LFADS](https://github.com/jknight137/lfads-funsearch-scheduling) -- FunSearch applied to VAE hyperparameter scheduling

## License

MIT License
