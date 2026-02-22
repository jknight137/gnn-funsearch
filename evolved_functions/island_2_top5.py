# Top 5 Message Functions - Island 2
# Generated: 2026-02-05T11:49:13.101974


############################################################
# Rank 1: F1 Score = 0.8658
# Generation: 0
############################################################

def message_function_v4_difference(x_j, x_i, edge_attr=None):
    """Seed 4: Emphasize differences between nodes."""
    diff = x_j - x_i
    if edge_attr is not None:
        return diff * edge_attr.view(-1, 1)
    return diff



############################################################
# Rank 2: F1 Score = 0.8616
# Generation: 1
############################################################

def message_function(x_j, x_i, edge_attr=None):
    """Seed 9: Attention-weighted sum with differences."""
    diff = torch.abs(x_j - x_i)
    if edge_attr is not None:
        diff = diff * edge_attr.view(-1, 1)
    
    attention = torch.sigmoid(diff)
    msg = (x_j + x_i) * attention
    return msg


############################################################
# Rank 3: F1 Score = 0.8439
# Generation: 1
############################################################

def message_function(x_j, x_i, edge_attr=None):
    """Seed 9: Feature differences and edge weight modulation."""
    diff = torch.abs(x_j - x_i)
    if edge_attr is not None:
        modulated_diff = diff * edge_attr.view(-1, 1)
        msg = torch.maximum(modulated_diff, x_i + x_j)
    else:
        msg = torch.maximum(diff, x_i + x_j)
    return msg


############################################################
# Rank 4: F1 Score = 0.8436
# Generation: 0
############################################################

def message_function_v8_hadamard(x_j, x_i, edge_attr=None):
    """Seed 8: Hadamard product."""
    msg = x_j * x_i
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    return msg



############################################################
# Rank 5: F1 Score = 0.8406
# Generation: 0
############################################################

def message_function_v6_sum(x_j, x_i, edge_attr=None):
    """Seed 6: Sum of source and target."""
    msg = x_j + x_i
    if edge_attr is not None:
        msg = msg * edge_attr.view(-1, 1)
    return msg


