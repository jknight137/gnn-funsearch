"""
OpenAI Sampler for GNN Message Function Evolution
OMEGA-C - GPT-5.3-Codex Backend

Drop-in replacement for OllamaMessageSampler using OpenAI's API.
Includes cost tracking and budget controls.

Usage:
    from openai_sampler import OpenAIMessageSampler
    sampler = OpenAIMessageSampler(model="gpt-4.1-mini", budget_usd=25.0)

Setup:
    Set your API key:
        Windows CMD:   set OPENAI_API_KEY=sk-...
        Windows PS:    $env:OPENAI_API_KEY="sk-..."
        Linux/Mac:     export OPENAI_API_KEY=sk-...
"""
import ast
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from openai import OpenAI

from ollama_message_sampler import validate_message_function, extract_function_code

# Pricing per million tokens (approximate, Feb 2026)
MODEL_PRICING = {
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    "o4-mini": {"input": 1.10, "output": 4.40},
}

COST_LOG_DIR = Path(__file__).parent / "cost_logs"


class OpenAIMessageSampler:
    """
    Sampler for evolving GNN message functions using OpenAI API.
    Same interface as OllamaMessageSampler for drop-in use.
    """

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        temperature: float = 0.8,
        max_tokens: int = 1024,
        budget_usd: float = 25.0,
        max_attempts: int = 5,
    ):
        self.client = OpenAI()  # Uses OPENAI_API_KEY env var
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.budget_usd = budget_usd
        self.max_attempts = max_attempts
        self.generation_count = 0

        # Cost tracking
        self.cost_log_dir = COST_LOG_DIR
        self.cost_log_dir.mkdir(parents=True, exist_ok=True)
        self.session_cost_usd = 0.0
        self.session_requests = 0
        self.session_input_tokens = 0
        self.session_output_tokens = 0
        self._monthly_cost = self._load_monthly_cost()

        # Pricing
        pricing = MODEL_PRICING.get(model, {"input": 2.0, "output": 8.0})
        self.price_input = pricing["input"]
        self.price_output = pricing["output"]

        print(f"OpenAI Sampler initialized:")
        print(f"  Model: {self.model}")
        print(f"  Budget: ${self.budget_usd:.2f}")
        print(f"  Month-to-date: ${self._monthly_cost:.4f}")

    def _cost_log_path(self) -> Path:
        month_str = datetime.now().strftime("%Y-%m")
        return self.cost_log_dir / f"openai_cost_{month_str}.jsonl"

    def _load_monthly_cost(self) -> float:
        log_path = self._cost_log_path()
        total = 0.0
        if log_path.exists():
            with open(log_path, "r") as f:
                for line in f:
                    try:
                        entry = json.loads(line.strip())
                        total += entry.get("cost_usd", 0.0)
                    except json.JSONDecodeError:
                        continue
        return total

    def _log_request(self, input_tokens: int, output_tokens: int, cost_usd: float):
        log_path = self._cost_log_path()
        entry = {
            "timestamp": datetime.now().isoformat(),
            "model": self.model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1_000_000) * self.price_input + \
               (output_tokens / 1_000_000) * self.price_output

    def remaining_budget(self) -> float:
        return max(0, self.budget_usd - self._monthly_cost - self.session_cost_usd)

    def _call_api(self, prompt: str) -> Optional[str]:
        """Make a single API call with cost tracking."""
        total_spent = self._monthly_cost + self.session_cost_usd
        if total_spent >= self.budget_usd:
            raise RuntimeError(
                f"Budget exceeded! Spent ${total_spent:.4f} of ${self.budget_usd:.2f}"
            )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert programmer specializing in PyTorch and "
                            "graph neural networks. When given a function to improve, "
                            "output ONLY the improved Python function code. No explanations, "
                            "no markdown formatting, just the raw function."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )

            # Track costs
            usage = response.usage
            input_tokens = usage.prompt_tokens
            output_tokens = usage.completion_tokens
            cost = self._calculate_cost(input_tokens, output_tokens)

            self.session_requests += 1
            self.session_input_tokens += input_tokens
            self.session_output_tokens += output_tokens
            self.session_cost_usd += cost
            self._log_request(input_tokens, output_tokens, cost)

            return response.choices[0].message.content

        except Exception as e:
            print(f"  OpenAI API error: {e}")
            return None

    def sample_mutation(
        self, parent_code: str, parent_score: float, population: list = None
    ) -> Optional[Tuple[str, dict]]:
        """
        Generate a mutation of the parent message function.
        Same interface as OllamaMessageSampler.sample_mutation.
        """
        self.generation_count += 1

        context = ""
        if population:
            top_3 = sorted(population, key=lambda x: x["score"], reverse=True)[:3]
            context = "Top performing functions so far:\n"
            for i, prog in enumerate(top_3, 1):
                context += f"\n{i}. Score={prog['score']:.4f}\n{prog['code'][:200]}...\n"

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
            response = self._call_api(prompt)

            if response is None:
                continue

            code = extract_function_code(response)

            if code is None:
                # If no code block found, try treating the whole response as code
                code = response.strip()
                if not code.startswith("def "):
                    code = "def message_function(x_j, x_i, edge_attr=None):\n" + code

            is_valid, error = validate_message_function(code)

            if is_valid:
                metadata = {
                    "generation": self.generation_count,
                    "parent_score": parent_score,
                    "attempt": attempt + 1,
                    "model": self.model,
                    "session_cost_usd": self.session_cost_usd,
                    "timestamp": datetime.now().isoformat(),
                }
                return code, metadata
            else:
                print(f"    Attempt {attempt+1}: Invalid - {error}")

        return None

    def print_cost_report(self):
        total = self._monthly_cost + self.session_cost_usd
        print(f"\n{'='*50}")
        print(f"OpenAI Cost Report")
        print(f"{'='*50}")
        print(f"  Model: {self.model}")
        print(f"  Budget: ${self.budget_usd:.2f}")
        print(f"  Session: {self.session_requests} requests, ${self.session_cost_usd:.4f}")
        print(f"  Month total: ${total:.4f}")
        print(f"  Remaining: ${self.remaining_budget():.2f}")
        print(f"{'='*50}")


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set!")
        print("Set it with: $env:OPENAI_API_KEY='sk-...'")
        exit(1)

    print("Testing OpenAI Message Sampler...")
    sampler = OpenAIMessageSampler(model="gpt-4.1-mini", budget_usd=5.0)

    seed_code = """
def message_function(x_j, x_i, edge_attr=None):
    return x_j * torch.sigmoid(x_i)
"""

    result = sampler.sample_mutation(seed_code, parent_score=0.65)

    if result:
        code, metadata = result
        print(f"\nGenerated mutation:")
        print(code[:200])
        print(f"\nMetadata: {metadata}")
    else:
        print("Failed to generate mutation")

    sampler.print_cost_report()
