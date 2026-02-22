"""
FunSearch Specification for GNN Message Functions
OMEGA-C - Island 2

This file defines the skeleton for evolving message-passing functions.
FunSearch will mutate and improve the message_function to maximize F1 score
on the neuron classification task.
"""
import torch
import torch.nn.functional as F


def message_function(x_j, x_i, edge_attr=None):
    """
    Compute message from source node (j) to target node (i).
    
    This function will be evolved by FunSearch to discover novel
    message-passing strategies for neuron classification.
    
    Args:
        x_j: Source node features [hidden_dim] tensor
        x_i: Target node features [hidden_dim] tensor  
        edge_attr: Edge features [edge_dim] tensor (synapse weights)
        
    Returns:
        message: [hidden_dim] tensor to aggregate at target node
        
    Design space to explore:
    - How to combine source and target features?
    - Should edge weights scale, gate, or modulate messages?
    - Can we learn attention-like mechanisms?
    - Should we emphasize differences or similarities?
    - Can we use non-linear interactions?
    
    Baseline strategies:
    - Simple: return x_j (just pass source features)
    - Weighted: return x_j * edge_attr (scale by synapse weight)
    - Attention: return x_j * sigmoid(dot(x_j, x_i))
    """
    # TO BE EVOLVED BY FUNSEARCH
    # Current implementation: simple weighted by edge
    if edge_attr is not None:
        return x_j * edge_attr
    return x_j


# Seed population with diverse strategies
def message_function_v1_simple(x_j, x_i, edge_attr=None):
    """Seed 1: Just pass source features (baseline)."""
    return x_j


def message_function_v2_weighted(x_j, x_i, edge_attr=None):
    """Seed 2: Scale by edge weight."""
    if edge_attr is not None:
        return x_j * edge_attr.view(-1, 1)
    return x_j


def message_function_v3_attention(x_j, x_i, edge_attr=None):
    """Seed 3: Dot-product attention between source and target."""
    attn = torch.sum(x_j * x_i, dim=-1, keepdim=True)
    attn = torch.sigmoid(attn)
    return x_j * attn


def message_function_v4_difference(x_j, x_i, edge_attr=None):
    """Seed 4: Emphasize differences between nodes."""
    diff = x_j - x_i
    if edge_attr is not None:
        return diff * edge_attr.view(-1, 1)
    return diff


def message_function_v5_gated(x_j, x_i, edge_attr=None):
    """Seed 5: Gate source features by target."""
    gate = torch.sigmoid(x_i)
    msg = x_j * gate
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    return msg


def message_function_v6_sum(x_j, x_i, edge_attr=None):
    """Seed 6: Sum of source and target."""
    msg = x_j + x_i
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    return msg


def message_function_v7_max(x_j, x_i, edge_attr=None):
    """Seed 7: Element-wise max."""
    msg = torch.maximum(x_j, x_i)
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    return msg


def message_function_v8_hadamard(x_j, x_i, edge_attr=None):
    """Seed 8: Hadamard product."""
    msg = x_j * x_i
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    return msg


# Evaluation wrapper for FunSearch
def evaluate(message_fn_code: str) -> float:
    """
    Evaluate a message function candidate.
    
    This is the scoring function that FunSearch will maximize.
    
    Args:
        message_fn_code: String containing the message function definition
        
    Returns:
        score: F1 score (higher is better)
    """
    import sys
    from pathlib import Path
    
    # Import the evaluator
    sys.path.insert(0, str(Path(__file__).parent))
    from gnn_message_evaluator import evaluate_message_function
    
    # Evaluate with 3 trials
    score, desc = evaluate_message_function(message_fn_code, n_trials=3, verbose=False)
    
    return score


# FunSearch will work with this template
FUNSEARCH_TEMPLATE = '''
def message_function(x_j, x_i, edge_attr=None):
    """
    Evolved message function for neuron classification.
    
    Args:
        x_j: Source node features [hidden_dim]
        x_i: Target node features [hidden_dim]
        edge_attr: Edge weight [1] (synapse count)
        
    Returns:
        message: [hidden_dim] tensor
    """
    # EVOLVE THIS
    {implementation}
'''


if __name__ == "__main__":
    print("=" * 60)
    print("Message Function Specification - Island 2")
    print("=" * 60)
    
    # Test seed functions
    print("\nTesting seed message functions...")
    
    seeds = [
        message_function_v1_simple,
        message_function_v2_weighted,
        message_function_v3_attention,
        message_function_v4_difference,
        message_function_v5_gated,
        message_function_v6_sum,
        message_function_v7_max,
        message_function_v8_hadamard,
    ]
    
    import inspect
    for i, seed_fn in enumerate(seeds, 1):
        # Extract function as code string
        source = inspect.getsource(seed_fn)
        print(f"\n{i}. {seed_fn.__name__}")
        print(f"   Doc: {seed_fn.__doc__.strip()}")
        
        # This would be evaluated by FunSearch
        # score = evaluate(source)
        # print(f"   Score: {score:.4f}")
    
    print("\n✓ Specification ready for FunSearch")
