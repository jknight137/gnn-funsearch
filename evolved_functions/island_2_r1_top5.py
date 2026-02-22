# Top 5 Message Functions - Island 2
# Generated: 2026-02-06T01:59:53.268169


############################################################
# Rank 1: F1 Score = 0.8923
# Generation: 27
############################################################

def message_function(x_j, x_i, edge_attr=None):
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


############################################################
# Rank 2: F1 Score = 0.8879
# Generation: 12
############################################################

def message_function(x_j, x_i, edge_attr=None):
    """Improved GNN message function combining additive and multiplicative interactions with attention modulation."""
    # Compute multiple additive interactions
    sum_xy = x_j + x_i
    diff_xy_pos = (x_j - x_i) * 0.1
    diff_xy_neg = (x_i - x_j) * (-0.1)
    
    # Apply non-linear transformations to interactions
    tanh_sum = torch.tanh(sum_xy)
    tanh_diff_pos = torch.tanh(diff_xy_pos)
    tanh_diff_neg = torch.tanh(diff_xy_neg)
    
    # Apply learnable weights and attention modulation
    msg = (tanh_sum * 0.5 + tanh_diff_pos * 0.25 + tanh_diff_neg * 0.25) * (edge_attr.view(-1,1).sigmoid() if edge_attr is not None else 0.5)
    
    return msg


############################################################
# Rank 3: F1 Score = 0.8868
# Generation: 21
############################################################

def message_function(x_j, x_i, edge_attr=None):
    """Improved GNN message function combining additive and multiplicative interactions with attention modulation."""
    if edge_attr is not None:
        # Compute multiple additive contributions
        additive1 = (x_j - x_i) * edge_attr
        additive2 = (x_j + x_i) * edge_attr
        
        # Apply different nonlinearities to each contribution
        additive_attn1 = torch.relu(torch.sigmoid(additive1))
        additive_attn2 = torch.relu(torch.tanh(additive2))
        
        # Combine additive contributions with balanced weights
        combined_additive = 0.3 * additive_attn1 + 0.7 * additive_attn2
        
        # Compute multiplicative interactions using edge attributes scaled by ReLU
        tanh_sum = torch.tanh(x_j + x_i)
        multiplicative = tanh_sum * F.relu(edge_attr)
        
        # Apply sigmoid to balance contributions
        multiplicative_attn = F.sigmoid(multiplicative)
        
        combined = x_i + 0.5 * (x_j * combined_additive) + 0.25 * (tanh_sum * multiplicative_attn)
    else:
        # Default additive and multiplicative contributions with equal scaling
        scaled_diff = (x_j - x_i) * 1.0
        additive_attn = F.relu(torch.sigmoid(scaled_diff))
        
        tanh_sum = torch.tanh(x_j + x_i)
        multiplicative = tanh_sum * 1.0
        
        combined_additive = additive_attn
        multiplicative_attn = F.relu(torch.sigmoid(multiplicative))
        
        combined = x_i + 0.5 * (x_j * combined_additive) + 0.25 * (tanh_sum * multiplicative_attn)
    
    return combined


############################################################
# Rank 4: F1 Score = 0.8868
# Generation: 28
############################################################

def message_function(x_j, x_i, edge_attr=None):
    if edge_attr is not None:
        # Additive interaction: tanh(x_j + x_i)
        additive = torch.tanh(x_j + x_i)
        
        # Multiplicative attention using ELU activation
        multiplicative = torch.nn.functional.elu(x_i)
        
        # Combine additive and multiplicative terms with learnable parameters
        alpha_add = 0.6  # Learned weight for additive term
        alpha_mul = 0.4  # Learned weight for multiplicative term
        
        combined_msg = (alpha_add * additive) + (alpha_mul * multiplicative)
        
        # Modulate by edge attribute using sigmoid and scale
        msg = combined_msg * torch.sigmoid(edge_attr.view(-1, 1))
    else:
        # Use tanh(x_j + x_i) directly if no edge attributes are present
        msg = torch.tanh(x_j + x_i)
    
    return msg


############################################################
# Rank 5: F1 Score = 0.8863
# Generation: 27
############################################################

def message_function(x_j, x_i, edge_attr=None):
    if edge_attr is not None:
        scaled_diff = (x_j - x_i) * F.tanh(edge_attr)
        additive_attn = F.relu(scaled_diff)
        
        tanh_sum = torch.tanh(x_j + x_i)
        scaled_tanh = tanh_sum * F.sigmoid(edge_attr)
        multiplicative_attn = F.relu(scaled_tanh)
    else:
        scaled_diff = (x_j - x_i) * 1.0
        additive_attn = F.relu(scaled_diff)
        
        tanh_sum = torch.tanh(x_j + x_i)
        scaled_tanh = tanh_sum * 1.0
        multiplicative_attn = F.relu(scaled_tanh)
    
    alpha_add = 0.4
    beta_mult = 0.6
    
    combined = (x_i +
                additive_attn * x_j * alpha_add +
                multiplicative_attn * tanh_sum * beta_mult)
    return combined

