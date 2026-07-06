from pathlib import Path
from typing import Iterable

import torch


def weighted_average_adapters(
    adapter_states: list[dict[str, torch.Tensor]],
    weights: Iterable[float],
    output_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Average LoRA adapter state dicts on CPU using normalized topology weights."""
    if not adapter_states:
        raise ValueError("adapter_states must not be empty")

    normalized = torch.as_tensor(list(weights), dtype=torch.float32, device="cpu")
    if torch.isnan(normalized).any() or torch.isinf(normalized).any():
        raise ValueError("topology weights contain NaN/Inf")
    total = normalized.sum()
    if total.abs() < 1e-12:
        raise ValueError("topology weights sum to zero")
    normalized = normalized / total

    averaged = {}
    for key in adapter_states[0]:
        acc = adapter_states[0][key].detach().cpu().float() * normalized[0]
        for idx in range(1, len(adapter_states)):
            acc += adapter_states[idx][key].detach().cpu().float() * normalized[idx]
        averaged[key] = acc.to(output_dtype)
    return averaged


def generate_dynamic_topology(num_clients: int, density: float = 0.5) -> torch.Tensor:
    """Generate an undirected random topology with self-connections."""
    if not 0 <= density <= 1:
        raise ValueError("density must be in [0, 1]")
    upper = torch.rand(num_clients, num_clients)
    upper = torch.triu(upper, diagonal=1)
    adjacency = (upper > 1 - density).int()
    topology = adjacency + adjacency.T
    topology.fill_diagonal_(1)
    return topology


def compute_mixing_matrix(topology: torch.Tensor | list[list[int]]) -> torch.Tensor:
    """Compute Metropolis-Hastings style doubly stochastic neighbor weights."""
    if isinstance(topology, list):
        topology = torch.tensor(topology, dtype=torch.int32)

    num_clients = topology.size(0)
    degrees = topology.sum(dim=1)
    weights = torch.zeros(num_clients, num_clients)

    for i in range(num_clients):
        for j in range(num_clients):
            if i != j and topology[i, j] == 1:
                weights[i, j] = 1 / max(degrees[i], degrees[j])
        weights[i, i] = 1 - weights[i].sum()
    return weights


def save_round_topologies(
    num_rounds: int,
    density: float,
    num_clients: int,
    file_path: str | Path,
) -> None:
    """Write one topology matrix per communication round."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for round_idx in range(num_rounds):
            topology = generate_dynamic_topology(num_clients, density)
            f.write(f"Round {round_idx + 1}:\n")
            for row in topology:
                f.write(" ".join(map(str, row.tolist())) + "\n")
            f.write("\n")


def load_topologies(file_path: str | Path) -> list[torch.Tensor]:
    """Load topology matrices written by save_round_topologies."""
    topologies = []
    current = []

    with Path(file_path).open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                if current:
                    topologies.append(torch.tensor(current, dtype=torch.int32))
                    current = []
            elif "Round" not in line:
                current.append(list(map(int, line.split())))

    if current:
        topologies.append(torch.tensor(current, dtype=torch.int32))
    return topologies
