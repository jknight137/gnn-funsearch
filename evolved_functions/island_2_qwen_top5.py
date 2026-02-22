# Top 5 Message Functions - Island 2
# Generated: 2026-02-05T13:49:00.415343


############################################################
# Rank 1: F1 Score = 0.9018
# Generation: 13
############################################################

def message_function(x_j, x_i, edge_attr=None):
    """Seed 15: Attention-weighted combination with Hadamard and gated features, enhanced for multi-scale interactions and improved feature ratios."""
    diff = torch.abs(x_j - x_i)
    ratio = x_i / (x_j + 1e-8)  # Avoid division by zero
    hadamard = x_j * x_i
    msg = torch.tanh(diff + hadamard + ratio)
    
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    
    attention = torch.sigmoid(hadamard * edge_attr)
    gate = torch.sigmoid(x_i * hadamard * ratio)
    
    return attention * gate * msg


############################################################
# Rank 2: F1 Score = 0.8987
# Generation: 18
############################################################

def message_function(x_j, x_i, edge_attr=None):
    """Improved attention-weighted combination with Hadamard and gated features, enhanced for multi-scale interactions and improved feature ratios."""
    diff = torch.abs(x_j - x_i)
    ratio = (x_j + x_i) / (x_j + x_i + 1e-8)
    hadamard = x_j * x_i
    attention = torch.sigmoid(diff * edge_attr.view(-1, 1))
    gate = torch.sigmoid(x_i)
    msg = (ratio + hadamard) * attention * gate
    
    # Add non-linear combination with tanh and relu
    tanh_msg = torch.tanh(msg)
    relu_msg = F.relu(tanh_msg)
    
    # Add edge weight modulation
    if edge_attr is not None:
        edge_weight_modulation = torch.clamp(edge_attr.view(-1, 1), min=0.5, max=2.0)
        msg *= edge_weight_modulation
    
    return relu_msg


############################################################
# Rank 3: F1 Score = 0.8987
# Generation: 18
############################################################

def message_function(x_j, x_i, edge_attr=None):
    """Improved attention-weighted combination with Hadamard and gated features, enhanced for multi-scale interactions."""
    diff = torch.abs(x_j - x_i)
    ratio = (x_j + x_i) / (x_j + x_i + 1e-8)
    hadamard = x_j * x_i
    attention = torch.sigmoid(diff * edge_attr.view(-1, 1))
    gate = torch.sigmoid(x_i)
    msg = (ratio + hadamard) * attention * gate
    
    # Add non-linear combination with tanh and relu
    tanh_msg = torch.tanh(msg)
    relu_msg = F.relu(tanh_msg)
    
    # Add edge weight modulation
    if edge_attr is not None:
        edge_weight_modulation = torch.clamp(edge_attr.view(-1, 1), min=0.5, max=2.0)
        msg *= edge_weight_modulation
    
    return relu_msg


############################################################
# Rank 4: F1 Score = 0.8987
# Generation: 18
############################################################

def message_function(x_j, x_i, edge_attr=None):
    """Improved attention-weighted combination with feature ratios, Hadamard product, gated features, and edge weight modulation."""
    diff = torch.abs(x_j - x_i)
    ratio = (x_j + x_i) / (x_j + x_i + 1e-8)
    hadamard = x_j * x_i
    attention = torch.sigmoid(diff * edge_attr.view(-1, 1))
    gate = torch.sigmoid(x_i)
    msg = (ratio + hadamard) * attention * gate
    
    # Add non-linear combination with tanh and relu
    tanh_msg = torch.tanh(msg)
    relu_msg = F.relu(tanh_msg)
    
    # Add edge weight modulation
    if edge_attr is not None:
        edge_weight_modulation = torch.clamp(edge_attr.view(-1, 1), min=0.5, max=2.0)
        msg *= edge_weight_modulation
    
    return relu_msg


############################################################
# Rank 5: F1 Score = 0.8987
# Generation: 18
############################################################

def message_function(x_j, x_i, edge_attr=None):
    """Improved attention-weighted combination with feature ratios, Hadamard product, gated features, and enhanced edge weight modulation."""
    diff = torch.abs(x_j - x_i)
    ratio = (x_j + x_i) / (x_j + x_i + 1e-8)
    hadamard = x_j * x_i
    attention = torch.sigmoid(diff * edge_attr.view(-1, 1))
    gate = torch.sigmoid(x_i)
    msg = (ratio + hadamard) * attention * gate
    
    # Add non-linear combination with tanh and relu
    tanh_msg = torch.tanh(msg)
    relu_msg = F.relu(tanh_msg)
    
    # Enhanced edge weight modulation
    if edge_attr is not None:
        edge_weight_modulation = (edge_attr.view(-1, 1) + 1.0) * 0.5
        msg *= edge_weight_modulation
    
    return relu_msg

