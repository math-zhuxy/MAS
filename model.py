from dataclasses import dataclass
import numpy as np
from pathlib import Path
import json
from typing import Any
INPUT_DIR = Path(__file__).resolve().parent / "input"

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

FIGURE_DIR = Path(__file__).resolve().parent / "figure"

@dataclass
class AlgResult:
    name: str
    x: np.ndarray
    exact_fnr: float
    cost: float
    runtime_sec: float

def _parse_result(result: AlgResult) -> dict:
    return {
        "name": result.name,
        "x": result.x.tolist(),
        "exact_fnr": result.exact_fnr,
        "cost": result.cost,
        "runtime_sec": result.runtime_sec
    }


def load_input(input_dir: Path | str = INPUT_DIR) -> dict[str, Any]:
    """Load agents and global parameters from the input folder."""
    base = Path(input_dir)
    with open(base / "agents.json", encoding="utf-8") as f:
        agents = json.load(f)
    with open(base / "params.json", encoding="utf-8") as f:
        params = json.load(f)

    for agent in agents:
        accuracy = float(agent["accuracy"])
        blind_prob = float(agent["rho"])
        if accuracy > 1.0 - blind_prob + 1e-12:
            raise ValueError(
                f"Agent {agent.get('id', '?')} violates a_i <= 1-rho_i "
                f"(a_i={accuracy}, rho_i={blind_prob})."
            )

        normal_accuracy = accuracy / (1.0 - blind_prob) if blind_prob < 1.0 else 0.0
        agent["rho"] = blind_prob
        agent["hat_accuracy"] = normal_accuracy
        agent["vote_weight"] = int(accuracy * params["B"])

    return {"agents": agents, "params": params}