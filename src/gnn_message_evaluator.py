"""
GNN Message Function Evaluator for OMEGA-C
Island 1 - Autonomous FunSearch Agent

Evaluates custom message-passing functions on FlyWire neuron classification.

Task: Classify neurons as Hub (0), Broadcast (1), or Integrate (2) based on
connectivity patterns using evolved GNN message functions.

Run with: python gnn_message_evaluator.py --test-baseline
"""
import os
import sys
import time
import argparse
import random
from pathlib import Path
from typing import Callable, Tuple, Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing, GATConv
from torch_geometric.utils import degree

# Island configuration
ISLAND_ID = 2
RANDOM_SEED = 42 + ISLAND_ID
SEED = RANDOM_SEED  # Alias for compatibility

# Set seeds for reproducibility
def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

set_seed(RANDOM_SEED)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ============================================================================
# DATA LOADING
# ============================================================================

def load_flywire_neuron_graph(edge_features_to_use=['synapse_weight', 'source_nt', 'target_nt']) -> Data:
    """
    Load FlyWire connectome data and create PyG Data object.
    
    Uses actual FlyWire data from omega_c/data/:
    - hub_neurons.csv: Hub neuron IDs
    - broadcast_neurons.csv: Broadcast neuron IDs
    - integrate_neurons.csv: Integrate neuron IDs
    - v630-all-reciprocal-pairs-s1.csv: Connectivity
    
    Args:
        edge_features_to_use: List of edge features to include. Options:
            - 'synapse_weight': Synapse count/weight (1 dim)
            - 'source_nt': Source neuron NT type one-hot (4 dims)
            - 'target_nt': Target neuron NT type one-hot (4 dims)
    
    Returns:
        PyG Data object with:
        - x: node features [num_nodes, feature_dim]
        - edge_index: edges [2, num_edges]
        - edge_attr: edge features [num_edges, edge_dim]
        - y: labels [num_nodes] (0=hub, 1=broadcast, 2=integrate)
    """
    # Cache processed data with feature specification in filename
    features_str = '_'.join(sorted(edge_features_to_use))
    cache_file = Path(__file__).parent / "data" / f"flywire_graph_cache_{features_str}.pt"
    
    if cache_file.exists():
        print(f"Loading cached FlyWire data from {cache_file}")
        return torch.load(cache_file, weights_only=False)
    
    print("Processing FlyWire data (this may take a minute)...")
    
    # Use relative paths from omega_c folder
    data_dir = Path(__file__).parent / "data"
    
    # Load neuron classifications
    hubs_df = pd.read_csv(data_dir / "hub_neurons.csv")
    broadcast_df = pd.read_csv(data_dir / "broadcast_neurons.csv", header=None, names=['neuron_id'])
    integrate_df = pd.read_csv(data_dir / "integrate_neurons.csv", header=None, names=['neuron_id'])
    
    print(f"  Hub neurons: {len(hubs_df)}")
    print(f"  Broadcast neurons: {len(broadcast_df)}")
    print(f"  Integrate neurons: {len(integrate_df)}")
    
    # Create label mapping
    hub_ids = set(hubs_df['neuron_id'].values)
    broadcast_ids = set(broadcast_df['neuron_id'].values)
    integrate_ids = set(integrate_df['neuron_id'].values)
    
    # Load connectivity - use subset for fast evaluation
    print("  Loading connectivity data...")
    pairs_df = pd.read_csv(data_dir / "v630-all-reciprocal-pairs-s1.csv")
    print(f"  Loaded {len(pairs_df)} reciprocal pairs")
    
    # Build neuron set from all three classes
    all_neurons = hub_ids | broadcast_ids | integrate_ids
    
    # Take subset for fast evaluation (use neurons that appear in connectivity)
    neurons_in_pairs = set(pairs_df['n1'].values) | set(pairs_df['n2'].values)
    labeled_neurons = all_neurons & neurons_in_pairs
    
    # Sample to keep evaluation fast
    target_size = 800
    if len(labeled_neurons) > target_size:
        labeled_neurons = set(random.sample(list(labeled_neurons), target_size))
    
    neuron_list = sorted(labeled_neurons)
    neuron_to_idx = {n: i for i, n in enumerate(neuron_list)}
    num_nodes = len(neuron_list)
    
    print(f"  Using {num_nodes} labeled neurons with connectivity")
    
    # Create labels
    labels = np.zeros(num_nodes, dtype=int)
    for i, neuron_id in enumerate(neuron_list):
        if neuron_id in hub_ids:
            labels[i] = 0
        elif neuron_id in broadcast_ids:
            labels[i] = 1
        elif neuron_id in integrate_ids:
            labels[i] = 2
    
    print(f"  Label distribution: Hub={np.sum(labels==0)}, "
          f"Broadcast={np.sum(labels==1)}, Integrate={np.sum(labels==2)}")
    
    # Build node features
    # For each neuron, compute: in_degree, out_degree from pairs_df
    neuron_degrees = {n: {'in': 0, 'out': 0, 'nt': None} for n in neuron_list}
    
    # NT type mapping
    nt_types = {'ach': 0, 'gaba': 1, 'glut': 2, 'glu': 2, 'oct': 3, 'da': 3, 'ser': 3}  # Map to 4 categories
    
    for _, row in pairs_df.iterrows():
        n1, n2 = row['n1'], row['n2']
        
        if n1 in neuron_to_idx:
            neuron_degrees[n1]['out'] += 1
            if neuron_degrees[n1]['nt'] is None:
                neuron_degrees[n1]['nt'] = nt_types.get(row['n1_nt'].lower(), 3)
        
        if n2 in neuron_to_idx:
            neuron_degrees[n2]['in'] += 1
            if neuron_degrees[n2]['nt'] is None:
                neuron_degrees[n2]['nt'] = nt_types.get(row['n2_nt'].lower(), 3)
    
    # Build feature matrix: [in_degree_norm, out_degree_norm, clustering_approx, NT_onehot(4)]
    in_degrees = np.array([neuron_degrees[n]['in'] for n in neuron_list], dtype=float)
    out_degrees = np.array([neuron_degrees[n]['out'] for n in neuron_list], dtype=float)
    
    # Normalize degrees
    in_deg_norm = (in_degrees - in_degrees.mean()) / (in_degrees.std() + 1e-5)
    out_deg_norm = (out_degrees - out_degrees.mean()) / (out_degrees.std() + 1e-5)
    
    # Approximate clustering (degree balance)
    clustering = 1.0 - np.abs(in_deg_norm - out_deg_norm) / 2.0
    
    # NT one-hot encoding
    nt_onehot = np.zeros((num_nodes, 4))
    for i, n in enumerate(neuron_list):
        nt_idx = neuron_degrees[n]['nt'] if neuron_degrees[n]['nt'] is not None else 3
        nt_onehot[i, nt_idx] = 1
    
    # Combine features
    node_features = np.column_stack([
        in_deg_norm,
        out_deg_norm,
        clustering,
        nt_onehot
    ]).astype(np.float32)
    
    # Build edges from reciprocal pairs
    edge_list = []
    edge_nt_pairs = []
    
    for _, row in pairs_df.iterrows():
        n1, n2 = row['n1'], row['n2']
        
        if n1 in neuron_to_idx and n2 in neuron_to_idx:
            i, j = neuron_to_idx[n1], neuron_to_idx[n2]
            # Reciprocal pair means both directions
            edge_list.append([i, j])
            edge_list.append([j, i])
            
            # Store NT pair info (for edge features)
            nt1 = nt_types.get(row['n1_nt'].lower(), 3)
            nt2 = nt_types.get(row['n2_nt'].lower(), 3)
            edge_nt_pairs.append([nt1, nt2])
            edge_nt_pairs.append([nt2, nt1])  # Reversed for other direction
    
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    
    # Build edge features based on what's requested
    num_edges = len(edge_list)
    edge_features = []
    
    for nt_pair in edge_nt_pairs:
        edge_feat_components = []
        
        # Synapse weight (placeholder - actual counts not in pairs file)
        if 'synapse_weight' in edge_features_to_use:
            synapse_weight = np.random.uniform(0.5, 1.5)
            edge_feat_components.append([synapse_weight])
        
        # Source NT one-hot encoding (4 dims)
        if 'source_nt' in edge_features_to_use:
            nt_src = np.zeros(4)
            nt_src[nt_pair[0]] = 1
            edge_feat_components.append(nt_src)
        
        # Target NT one-hot encoding (4 dims)
        if 'target_nt' in edge_features_to_use:
            nt_tgt = np.zeros(4)
            nt_tgt[nt_pair[1]] = 1
            edge_feat_components.append(nt_tgt)
        
        # Combine all requested features
        if edge_feat_components:
            edge_feat = np.concatenate(edge_feat_components)
        else:
            # If no features requested, use a single constant feature
            edge_feat = np.array([1.0])
        
        edge_features.append(edge_feat)
    
    edge_attr = np.array(edge_features, dtype=np.float32)
    
    # Create PyG Data object
    data = Data(
        x=torch.tensor(node_features, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
        y=torch.tensor(labels, dtype=torch.long)
    )
    
    print(f"  Created graph: {data.num_nodes} nodes, {data.num_edges} edges")
    print(f"  Node features: {data.num_node_features}, Edge features: {data.edge_attr.shape[1]}")
    
    # Cache the processed data
    torch.save(data, cache_file)
    print(f"Cached processed data to {cache_file}")
    
    return data


# ============================================================================
# CUSTOM MESSAGE PASSING GNN
# ============================================================================

class CustomMessageGNN(MessagePassing):
    """
    GNN with pluggable message function for FunSearch evolution.
    """
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 edge_dim: int, message_fn: Callable = None):
        super().__init__(aggr='add')  # sum aggregation
        
        self.message_fn = message_fn
        
        # Input transformation
        self.lin_input = torch.nn.Linear(in_channels, hidden_channels)
        
        # Edge embedding
        self.lin_edge = torch.nn.Linear(edge_dim, hidden_channels)
        
        # Output transformation
        self.lin_output = torch.nn.Linear(hidden_channels, out_channels)
        
        self.hidden_channels = hidden_channels
        self.edge_dim = edge_dim
    
    def forward(self, x, edge_index, edge_attr):
        # Transform input features
        x = self.lin_input(x)
        x = F.relu(x)
        
        # Transform edge features
        edge_embeddings = self.lin_edge(edge_attr)
        edge_embeddings = F.relu(edge_embeddings)
        
        # Message passing
        x = self.propagate(edge_index, x=x, edge_attr=edge_embeddings)
        
        # Output
        x = self.lin_output(x)
        return x
    
    def message(self, x_i, x_j, edge_attr):
        """
        Compute messages from source (x_j) to target (x_i).
        
        x_i: target node features [num_edges, hidden_dim]
        x_j: source node features [num_edges, hidden_dim]
        edge_attr: edge features [num_edges, edge_dim]
        
        Returns: messages [num_edges, hidden_dim]
        """
        if self.message_fn is not None:
            # Use custom message function
            messages = []
            for i in range(x_j.shape[0]):
                msg = self.message_fn(x_j[i], x_i[i], edge_attr[i])
                messages.append(msg)
            return torch.stack(messages)
        else:
            # Default: simple attention-like mechanism
            # Concatenate source, target, edge, then project
            combined = torch.cat([x_j, x_i, edge_attr], dim=-1)
            # Simple linear projection back to hidden_dim
            # (This is a placeholder - in practice would have a learned projection)
            return x_j * torch.sigmoid(edge_attr[:, :1])  # Simple edge gating


class GNNClassifier(torch.nn.Module):
    """
    Multi-layer GNN for node classification.
    """
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 edge_dim: int, num_layers: int = 2, message_fn: Callable = None):
        super().__init__()
        
        self.layers = torch.nn.ModuleList()
        
        # First layer
        self.layers.append(
            CustomMessageGNN(in_channels, hidden_channels, hidden_channels,
                           edge_dim, message_fn)
        )
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(
                CustomMessageGNN(hidden_channels, hidden_channels, hidden_channels,
                               edge_dim, message_fn)
            )
        
        # Output layer
        self.layers.append(
            CustomMessageGNN(hidden_channels, hidden_channels, out_channels,
                           edge_dim, message_fn)
        )
        
        self.dropout = 0.5
    
    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index, edge_attr)
            if i < len(self.layers) - 1:  # Not the last layer
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        return x


# ============================================================================
# BASELINE: GAT ATTENTION
# ============================================================================

class BaselineGAT(torch.nn.Module):
    """Standard GAT for baseline comparison."""
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 heads: int = 4, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1,
                            concat=False, dropout=dropout)
        self.dropout = dropout
    
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

def train_model(model, data, train_mask, val_mask, epochs: int = 200, lr: float = 0.01,
                patience: int = 20, verbose: bool = False):
    """Train GNN with early stopping."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()
    
    model.to(device)
    data = data.to(device)
    
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        out = model(data)
        loss = criterion(out[train_mask], data.y[train_mask])
        
        loss.backward()
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            out = model(data)
            val_loss = criterion(out[val_mask], data.y[val_mask]).item()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if verbose and (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}: train_loss={loss.item():.4f}, val_loss={val_loss:.4f}")
        
        if patience_counter >= patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch+1}")
            break
    
    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model


def evaluate_model(model, data, test_mask) -> Tuple[float, Dict[str, Any]]:
    """
    Evaluate model and return F1 score + detailed metrics.
    
    Returns:
        f1_macro: Macro-averaged F1 score
        metrics: Dictionary with detailed metrics
    """
    model.eval()
    data = data.to(device)
    
    with torch.no_grad():
        out = model(data)
        pred = out.argmax(dim=1)
    
    y_true = data.y[test_mask].cpu().numpy()
    y_pred = pred[test_mask].cpu().numpy()
    
    f1_macro = f1_score(y_true, y_pred, average='macro')
    
    # Get per-class F1 scores
    f1_per_class = f1_score(y_true, y_pred, average=None)
    
    metrics = {
        'f1_macro': f1_macro,
        'f1_hub': f1_per_class[0] if len(f1_per_class) > 0 else 0.0,
        'f1_broadcast': f1_per_class[1] if len(f1_per_class) > 1 else 0.0,
        'f1_integrate': f1_per_class[2] if len(f1_per_class) > 2 else 0.0,
        'classification_report': classification_report(y_true, y_pred,
                                                      target_names=['Hub', 'Broadcast', 'Integrate'])
    }
    
    return f1_macro, metrics


def evaluate_message_function_callable(message_fn: Callable, data: Data,
                                        epochs: int = 200, verbose: bool = False,
                                        edge_features_to_use=None) -> Tuple[float, str]:
    """
    Evaluate a custom message function.
    
    Args:
        message_fn: Custom message function (source, target, edge) -> message
        data: PyG Data object
        epochs: Training epochs
        verbose: Print training progress
        edge_features_to_use: List of edge features (for caching purposes only)
    
    Returns:
        score: F1 macro score
        description: Human-readable summary
    """
    try:
        # Create train/val/test splits
        num_nodes = data.num_nodes
        indices = np.arange(num_nodes)
        
        train_idx, test_idx = train_test_split(indices, test_size=0.3, random_state=RANDOM_SEED,
                                               stratify=data.y.numpy())
        train_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=RANDOM_SEED,
                                              stratify=data.y[train_idx].numpy())
        
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True
        
        # Create model with custom message function
        model = GNNClassifier(
            in_channels=data.num_node_features,
            hidden_channels=16,  # Reduced from 32
            out_channels=3,  # 3 classes
            edge_dim=data.edge_attr.shape[1],
            num_layers=1,  # Reduced from 2
            message_fn=message_fn
        )
        
        # Train
        if verbose:
            print("  Training model...")
        model = train_model(model, data, train_mask, val_mask, epochs=epochs, verbose=verbose)
        
        # Evaluate
        f1_macro, metrics = evaluate_model(model, data, test_mask)
        
        description = (f"F1={f1_macro:.4f} "
                      f"(Hub={metrics['f1_hub']:.3f}, "
                      f"Broadcast={metrics['f1_broadcast']:.3f}, "
                      f"Integrate={metrics['f1_integrate']:.3f})")
        
        if verbose:
            print(f"\n{description}")
            print(metrics['classification_report'])
        
        return f1_macro, description
        
    except Exception as e:
        return 0.0, f"Error: {str(e)}"


# ============================================================================
# SYNTHETIC DATA PIPELINE (for run_funsearch.py compatibility)
# ============================================================================

from torch_geometric.utils import add_self_loops


class PluggableMessageGNN(MessagePassing):
    """
    GNN with a pluggable message function for evolution.
    Used by the synthetic connectome pipeline (run_funsearch.py).
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 message_fn: Callable = None):
        super().__init__(aggr='add')

        self.lin1 = torch.nn.Linear(in_channels, hidden_channels)
        self.lin2 = torch.nn.Linear(hidden_channels, out_channels)
        self.message_fn = message_fn

    def forward(self, x, edge_index, edge_attr=None):
        if edge_attr is not None:
            edge_index, edge_attr = add_self_loops(
                edge_index, edge_attr=edge_attr, fill_value=0.0, num_nodes=x.size(0))
        else:
            edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        x = self.lin1(x)
        x = F.relu(x)
        x = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        x = self.lin2(x)
        return x

    def message(self, x_i, x_j, edge_attr=None):
        if self.message_fn is not None:
            return self.message_fn(x_j, x_i, edge_attr)
        return x_j


def generate_synthetic_connectome(n_nodes: int = 500, seed: int = SEED) -> Tuple[Data, dict]:
    """
    Generate a synthetic connectome-like graph for testing.
    Used by the string-based evaluate_message_function.
    """
    set_seed(seed)

    n_hub = n_nodes // 10
    n_broadcast = n_nodes // 3
    n_integrate = n_nodes - n_hub - n_broadcast

    labels = np.array([0] * n_hub + [1] * n_broadcast + [2] * n_integrate)
    np.random.shuffle(labels)

    edges = []
    edge_weights = []

    for i in range(n_nodes):
        if labels[i] == 0:
            n_out = np.random.randint(20, 50)
            n_in = np.random.randint(20, 50)
        elif labels[i] == 1:
            n_out = np.random.randint(30, 60)
            n_in = np.random.randint(5, 15)
        else:
            n_out = np.random.randint(5, 15)
            n_in = np.random.randint(30, 60)

        targets = np.random.choice(n_nodes, size=min(n_out, n_nodes-1), replace=False)
        for t in targets:
            if t != i:
                edges.append([i, t])
                edge_weights.append(np.random.exponential(2.0))

        sources = np.random.choice(n_nodes, size=min(n_in, n_nodes-1), replace=False)
        for s in sources:
            if s != i and [s, i] not in edges:
                edges.append([s, i])
                edge_weights.append(np.random.exponential(2.0))

    edges = np.array(edges).T
    edge_weights = np.array(edge_weights).reshape(-1, 1)

    in_deg = degree(torch.tensor(edges[1]), num_nodes=n_nodes).numpy()
    out_deg = degree(torch.tensor(edges[0]), num_nodes=n_nodes).numpy()
    total_deg = in_deg + out_deg

    features = np.stack([
        in_deg / (in_deg.max() + 1e-6),
        out_deg / (out_deg.max() + 1e-6),
        total_deg / (total_deg.max() + 1e-6),
        (in_deg + 1) / (out_deg + 1),
    ], axis=1).astype(np.float32)

    data = Data(
        x=torch.tensor(features, dtype=torch.float),
        edge_index=torch.tensor(edges, dtype=torch.long),
        edge_attr=torch.tensor(edge_weights, dtype=torch.float),
        y=torch.tensor(labels, dtype=torch.long)
    )

    info = {
        "n_nodes": n_nodes,
        "n_edges": edges.shape[1],
        "n_hub": int((labels == 0).sum()),
        "n_broadcast": int((labels == 1).sum()),
        "n_integrate": int((labels == 2).sum()),
    }
    return data, info


def train_and_evaluate(data: Data, message_fn: Callable = None,
                       hidden_dim: int = 64, epochs: int = 100,
                       lr: float = 0.01, seed: int = SEED,
                       verbose: bool = False) -> Tuple[float, dict]:
    """
    Train a PluggableMessageGNN and evaluate on test set.
    Used by the string-based evaluate_message_function.
    """
    set_seed(seed)

    n_nodes = data.num_nodes
    indices = np.arange(n_nodes)
    train_idx, test_idx = train_test_split(indices, test_size=0.3, random_state=seed,
                                           stratify=data.y.numpy())
    train_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=seed,
                                          stratify=data.y[train_idx].numpy())

    train_mask = torch.zeros(n_nodes, dtype=torch.bool)
    val_mask = torch.zeros(n_nodes, dtype=torch.bool)
    test_mask = torch.zeros(n_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    model = PluggableMessageGNN(
        in_channels=data.num_node_features,
        hidden_channels=hidden_dim,
        out_channels=3,
        message_fn=message_fn
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    best_val_f1 = 0
    best_test_f1 = 0
    patience_counter = 0
    patience = 20

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.edge_attr)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                out = model(data.x, data.edge_index, data.edge_attr)
                val_pred = out[val_mask].argmax(dim=1).cpu().numpy()
                val_true = data.y[val_mask].cpu().numpy()
                val_f1 = f1_score(val_true, val_pred, average='macro')
                test_pred = out[test_mask].argmax(dim=1).cpu().numpy()
                test_true = data.y[test_mask].cpu().numpy()
                test_f1 = f1_score(test_true, test_pred, average='macro')

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_test_f1 = test_f1
                    patience_counter = 0
                else:
                    patience_counter += 1

                if verbose and epoch % 20 == 0:
                    print(f"Epoch {epoch:3d}: Loss={loss:.4f}, Val F1={val_f1:.4f}, Test F1={test_f1:.4f}")

            if patience_counter >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break

    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index, data.edge_attr)
        test_pred = out[test_mask].argmax(dim=1).cpu().numpy()
        test_true = data.y[test_mask].cpu().numpy()
        f1_per_class = f1_score(test_true, test_pred, average=None)

    metrics = {
        "best_test_f1": best_test_f1,
        "best_val_f1": best_val_f1,
        "f1_hub": f1_per_class[0],
        "f1_broadcast": f1_per_class[1],
        "f1_integrate": f1_per_class[2],
    }

    if verbose:
        print(f"\nFinal Results:")
        print(f"  Test F1 (macro): {best_test_f1:.4f}")
        print(f"  F1 per class: Hub={f1_per_class[0]:.4f}, Broadcast={f1_per_class[1]:.4f}, Integrate={f1_per_class[2]:.4f}")

    return best_test_f1, metrics


def evaluate_message_function(message_fn_code: str, n_trials: int = 3,
                              verbose: bool = False) -> Tuple[float, str]:
    """
    Evaluate a message function candidate from FunSearch (string-based).

    Args:
        message_fn_code: String containing the message function definition
        n_trials: Number of trials to average over
        verbose: Print evaluation details

    Returns:
        score: Average F1 score (higher is better)
        description: Human-readable summary
    """
    data, info = generate_synthetic_connectome(n_nodes=500, seed=SEED)

    if verbose:
        print(f"Generated connectome: {info['n_nodes']} nodes, {info['n_edges']} edges")
        print(f"  Hub: {info['n_hub']}, Broadcast: {info['n_broadcast']}, Integrate: {info['n_integrate']}")

    try:
        local_ns = {'torch': torch, 'F': F, 'np': np}
        exec(message_fn_code, local_ns)

        message_fn = None
        for name, obj in local_ns.items():
            if callable(obj) and name.startswith('message'):
                message_fn = obj
                break

        if message_fn is None:
            return 0.0, "No message function found"

        f1_scores = []
        for trial in range(n_trials):
            trial_seed = SEED + trial * 100
            f1, metrics = train_and_evaluate(
                data, message_fn, hidden_dim=64, epochs=100,
                seed=trial_seed, verbose=False)
            f1_scores.append(f1)
            if verbose:
                print(f"  Trial {trial+1}: F1={f1:.4f}")

        avg_f1 = np.mean(f1_scores)
        std_f1 = np.std(f1_scores)
        return avg_f1, f"F1={avg_f1:.4f}\u00b1{std_f1:.4f} (n={n_trials})"

    except Exception as e:
        return 0.0, f"Error: {str(e)}"


# Baseline message functions for the synthetic pipeline
def message_function_simple(x_j, x_i, edge_attr=None):
    """Baseline: Just pass source features."""
    return x_j


def message_function_gat_like(x_j, x_i, edge_attr=None):
    """GAT-like: Scale by edge weights."""
    if edge_attr is not None:
        return x_j * edge_attr.view(-1, 1)
    return x_j


def message_function_attention(x_j, x_i, edge_attr=None):
    """Attention-like: Weight by similarity."""
    attn = torch.sum(x_j * x_i, dim=-1, keepdim=True)
    attn = torch.sigmoid(attn)
    return x_j * attn


# ============================================================================
# BASELINE MESSAGE FUNCTIONS (for FlyWire / ablation pipeline)
# ============================================================================

def message_baseline_simple(source_features, target_features, edge_features):
    """Baseline: Simple edge-gated propagation."""
    edge_weight = torch.sigmoid(edge_features[0])
    return source_features * edge_weight


def message_baseline_attention(source_features, target_features, edge_features):
    """Baseline: Attention-like mechanism."""
    # Compute attention score
    attention_logit = torch.dot(source_features, target_features) / (source_features.shape[0] ** 0.5)
    attention_weight = torch.sigmoid(attention_logit)
    
    # Apply to source features
    return source_features * attention_weight


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="GNN Message Function Evaluator")
    parser.add_argument("--test-baseline", action="store_true",
                       help="Test baseline GAT and simple message functions")
    parser.add_argument("--epochs", type=int, default=200,
                       help="Training epochs")
    parser.add_argument("--verbose", action="store_true",
                       help="Verbose output")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("OMEGA-C: GNN Message Function Evaluator")
    print(f"Island {ISLAND_ID}")
    print("=" * 70)
    
    # Load data
    print("\nLoading FlyWire neuron graph...")
    data = load_flywire_neuron_graph()
    
    if args.test_baseline:
        print("\n" + "=" * 70)
        print("BASELINE EVALUATION")
        print("=" * 70)
        
        # 1. Standard GAT
        print("\n1. Standard GAT Baseline")
        print("-" * 40)
        
        # Create splits
        num_nodes = data.num_nodes
        indices = np.arange(num_nodes)
        train_idx, test_idx = train_test_split(indices, test_size=0.3, random_state=RANDOM_SEED,
                                               stratify=data.y.numpy())
        train_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=RANDOM_SEED,
                                              stratify=data.y[train_idx].numpy())
        
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True
        
        model_gat = BaselineGAT(data.num_node_features, hidden_channels=32, out_channels=3)
        model_gat = train_model(model_gat, data, train_mask, val_mask,
                               epochs=args.epochs, verbose=args.verbose)
        f1_gat, metrics_gat = evaluate_model(model_gat, data, test_mask)
        
        print(f"\nGAT F1 Score: {f1_gat:.4f}")
        print(f"  Hub: {metrics_gat['f1_hub']:.4f}")
        print(f"  Broadcast: {metrics_gat['f1_broadcast']:.4f}")
        print(f"  Integrate: {metrics_gat['f1_integrate']:.4f}")
        print("\nClassification Report:")
        print(metrics_gat['classification_report'])
        
        # 2. Simple message function
        print("\n2. Simple Edge-Gated Message")
        print("-" * 40)
        f1_simple, desc_simple = evaluate_message_function_callable(
            message_baseline_simple, data, epochs=args.epochs, verbose=args.verbose
        )
        print(f"Simple: {desc_simple}")
        
        # 3. Attention message function
        print("\n3. Attention-like Message")
        print("-" * 40)
        f1_attn, desc_attn = evaluate_message_function_callable(
            message_baseline_attention, data, epochs=args.epochs, verbose=args.verbose
        )
        print(f"Attention: {desc_attn}")
        
        # Save baseline results
        baseline_results = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'island_id': ISLAND_ID,
            'seed': RANDOM_SEED,
            'num_nodes': int(data.num_nodes),
            'num_edges': int(data.num_edges),
            'epochs': args.epochs,
            'baselines': {
                'gat': {
                    'f1_macro': float(f1_gat),
                    'f1_hub': float(metrics_gat['f1_hub']),
                    'f1_broadcast': float(metrics_gat['f1_broadcast']),
                    'f1_integrate': float(metrics_gat['f1_integrate'])
                },
                'simple_message': {
                    'f1_macro': float(f1_simple),
                    'description': desc_simple
                },
                'attention_message': {
                    'f1_macro': float(f1_attn),
                    'description': desc_attn
                }
            }
        }
        
        import json
        with open(RESULTS_DIR / "baseline_results.json", 'w') as f:
            json.dump(baseline_results, f, indent=2)
        
        print(f"\n✅ Baseline results saved to {RESULTS_DIR / 'baseline_results.json'}")
        print(f"\nTarget to beat: F1 > {f1_gat:.4f}")
        print("Success thresholds:")
        print(f"  ✅ F1 > 0.70: Meaningful improvement")
        print(f"  ✅ F1 > 0.75: Strong result, publishable")
        print(f"  ✅ F1 > 0.80: Exceptional discovery")


if __name__ == "__main__":
    main()
