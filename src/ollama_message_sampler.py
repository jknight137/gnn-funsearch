"""
Ollama Sampler for GNN Message Function Evolution
OMEGA-C - Island 2

Adapts the Ollama sampler from GAMMA/OMEGA for evolving GNN message functions.
Uses local DeepSeek-Coder to propose mutations without API costs.
"""
import ast
import json
import random
import requests
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5-coder:7b-instruct"  # Switched from deepseek-coder:6.7b (Feb 5, 2026)


def validate_message_function(code: str) -> Tuple[bool, str]:
    """
    Validate that code is a valid message function.
    
    Checks:
    1. Valid Python syntax
    2. Contains a function definition
    3. Function has correct signature (x_j, x_i, edge_attr)
    4. Returns a tensor
    
    Returns: (is_valid, error_message)
    """
    # Check 1: Valid Python syntax
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error: {e}"
    
    # Check 2: Contains a function definition
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    if not functions:
        return False, "No function definition found"
    
    # Check 3: Function has correct parameters
    func = functions[0]
    param_names = [arg.arg for arg in func.args.args]
    if len(param_names) < 2:
        return False, f"Function needs at least 2 parameters (x_j, x_i), got {param_names}"
    
    # Check 4: Contains a return statement
    returns = [node for node in ast.walk(func) if isinstance(node, ast.Return)]
    if not returns:
        return False, "No return statement found"
    
    # Check 5: Try to execute with test tensors
    try:
        import torch
        import torch.nn.functional as F
        
        local_ns = {
            "torch": torch,
            "F": F,
        }
        exec(code, local_ns)
        
        # Find the function
        func_name = func.name
        msg_fn = local_ns[func_name]
        
        # Test execution with dummy tensors
        x_j = torch.randn(10, 64)  # [num_edges, hidden_dim]
        x_i = torch.randn(10, 64)
        edge_attr = torch.randn(10, 1)
        
        result = msg_fn(x_j, x_i, edge_attr)
        
        if not isinstance(result, torch.Tensor):
            return False, f"Function must return torch.Tensor, got {type(result)}"
        
        if result.shape != x_j.shape:
            return False, f"Output shape {result.shape} doesn't match input shape {x_j.shape}"
        
        # Check for NaN or Inf
        if torch.isnan(result).any():
            return False, "Output contains NaN values"
        if torch.isinf(result).any():
            return False, "Output contains Inf values"
    
    except Exception as e:
        return False, f"Execution error: {e}"
    
    return True, "Valid"


def generate_with_ollama(prompt: str, temperature: float = 0.8, 
                         model_name: str = MODEL_NAME) -> Optional[str]:
    """
    Generate code using Ollama API.
    
    Returns the generated text or None if failed.
    """
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model_name,
                "prompt": prompt,
                "temperature": temperature,
                "stream": False,
            },
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get("response", "")
        else:
            print(f"  ⚠ Ollama error: {response.status_code}")
            return None
            
    except Exception as e:
        print(f"  ⚠ Ollama request failed: {e}")
        return None


def extract_function_code(text: str) -> Optional[str]:
    """
    Extract Python function code from LLM response.
    
    Looks for code blocks or function definitions.
    """
    # Try to find code in markdown blocks
    if "```python" in text:
        start = text.find("```python") + 9
        end = text.find("```", start)
        if end > start:
            return text[start:end].strip()
    
    if "```" in text:
        start = text.find("```") + 3
        end = text.find("```", start)
        if end > start:
            return text[start:end].strip()
    
    # Try to find function definition
    if "def message" in text:
        lines = text.split("\n")
        func_lines = []
        in_func = False
        indent_level = 0
        
        for line in lines:
            if "def message" in line:
                in_func = True
                indent_level = len(line) - len(line.lstrip())
                func_lines.append(line)
            elif in_func:
                if line.strip() and not line.startswith(" " * indent_level) and not line.startswith("\t"):
                    break
                func_lines.append(line)
        
        if func_lines:
            return "\n".join(func_lines)
    
    return None


class OllamaMessageSampler:
    """
    Sampler for evolving GNN message functions using Ollama.
    """
    
    def __init__(self, temperature: float = 0.8, max_attempts: int = 5, 
                 model_name: str = MODEL_NAME):
        self.temperature = temperature
        self.max_attempts = max_attempts
        self.model_name = model_name
        self.generation_count = 0
        
    def sample_mutation(self, parent_code: str, parent_score: float,
                       population: list = None) -> Optional[Tuple[str, dict]]:
        """
        Generate a mutation of the parent message function.
        
        Args:
            parent_code: Code of parent function
            parent_score: F1 score of parent
            population: Current population (for context)
            
        Returns:
            (code, metadata) or None if failed
        """
        self.generation_count += 1
        
        # Build context from population
        context = ""
        if population:
            top_3 = sorted(population, key=lambda x: x['score'], reverse=True)[:3]
            context = "Top performing functions so far:\n"
            for i, prog in enumerate(top_3, 1):
                context += f"\n{i}. Score={prog['score']:.4f}\n{prog['code'][:200]}...\n"
        
        # Create prompt
        prompt = f"""You are evolving a GNN message-passing function for neuron classification.

TASK: Improve this message function that currently scores {parent_score:.4f} F1.

PARENT FUNCTION:
{parent_code}

{context}

GOAL: Maximize F1 score on 3-class neuron classification:
- Hub neurons: High degree, balanced in/out
- Broadcast: High out-degree, low in-degree  
- Integrate: High in-degree, low out-degree

AVAILABLE OPERATIONS:
- x_j: Source node features [hidden_dim]
- x_i: Target node features [hidden_dim]
- edge_attr: Edge weight [1] (synapse count)
- torch functions: sigmoid, tanh, relu, softmax, etc.
- Operations: +, -, *, /, max, min, etc.

STRATEGIES TO TRY:
- Attention mechanisms (e.g., dot product, additive)
- Gating (e.g., sigmoid(x_i) * x_j)
- Feature differences or ratios
- Non-linear combinations
- Edge weight modulation
- Multi-scale interactions

Generate an IMPROVED message function. Output ONLY the Python function code, no explanation.

def message_function(x_j, x_i, edge_attr=None):
"""

        for attempt in range(self.max_attempts):
            # Generate with Ollama
            response = generate_with_ollama(prompt, self.temperature, self.model_name)
            
            if response is None:
                continue
            
            # Extract code
            code = extract_function_code(response)
            
            if code is None:
                # Try different temperature
                self.temperature = min(1.2, self.temperature + 0.1)
                continue
            
            # Validate
            is_valid, error = validate_message_function(code)
            
            if is_valid:
                metadata = {
                    "generation": self.generation_count,
                    "parent_score": parent_score,
                    "attempt": attempt + 1,
                    "timestamp": datetime.now().isoformat(),
                }
                return code, metadata
            else:
                print(f"    Attempt {attempt+1}: Invalid - {error}")
        
        # Failed to generate valid mutation
        return None
    
    def sample_from_scratch(self, temperature: float = 1.0) -> Optional[Tuple[str, dict]]:
        """
        Generate a novel message function from scratch.
        
        Returns:
            (code, metadata) or None if failed
        """
        prompt = """Design a novel GNN message-passing function for neuron classification.

CONTEXT:
- Classifying neurons into 3 types: Hub, Broadcast, Integrate
- Based on connectivity patterns (degree, in/out ratio)
- Node features: degree statistics, in/out ratios
- Edge features: synapse weights

YOUR TASK: Create a creative message function that captures relevant patterns.

FUNCTION SIGNATURE:
def message_function(x_j, x_i, edge_attr=None):
    # x_j: source node features [hidden_dim]
    # x_i: target node features [hidden_dim]
    # edge_attr: edge weight [1]
    # return: message [hidden_dim]

Output ONLY the Python function code:
"""
        
        for attempt in range(self.max_attempts):
            response = generate_with_ollama(prompt, temperature, self.model_name)
            
            if response is None:
                continue
            
            code = extract_function_code(response)
            
            if code is None:
                temperature += 0.1
                continue
            
            is_valid, error = validate_message_function(code)
            
            if is_valid:
                metadata = {
                    "generation": self.generation_count,
                    "from_scratch": True,
                    "attempt": attempt + 1,
                    "timestamp": datetime.now().isoformat(),
                }
                return code, metadata
        
        return None


if __name__ == "__main__":
    print("=" * 60)
    print("Ollama Message Sampler Test")
    print("=" * 60)
    
    # Test validation
    print("\n1. Testing validation...")
    
    valid_code = """
def message_function(x_j, x_i, edge_attr=None):
    if edge_attr is not None:
        return x_j * edge_attr
    return x_j
"""
    
    is_valid, msg = validate_message_function(valid_code)
    print(f"  Valid code: {is_valid} - {msg}")
    
    invalid_code = """
def broken_function(x):
    return x + "string"
"""
    
    is_valid, msg = validate_message_function(invalid_code)
    print(f"  Invalid code: {is_valid} - {msg}")
    
    # Test sampling
    print("\n2. Testing Ollama sampling...")
    sampler = OllamaMessageSampler()
    
    seed_code = """
def message_function(x_j, x_i, edge_attr=None):
    return x_j * torch.sigmoid(x_i)
"""
    
    result = sampler.sample_mutation(seed_code, parent_score=0.65)
    
    if result:
        code, metadata = result
        print(f"  ✓ Generated mutation:")
        print(f"    {code[:100]}...")
        print(f"    Metadata: {metadata}")
    else:
        print(f"  ⚠ Failed to generate mutation")
    
    print("\n✓ Sampler ready")
