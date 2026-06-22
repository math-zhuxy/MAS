from solver import solve
from baselines import baseline_best_single, baseline_greedy_marginal_efficiency, baseline_greedy_ratio, baseline_uniform, baseline_proportional_accuracy
import json
from typing import Callable

from model import AlgResult, _parse_result, load_input, OUTPUT_DIR

if __name__ == "__main__":
    data = load_input()

    runners: list[Callable[[dict], AlgResult]] = [
        solve,
        baseline_best_single,
        baseline_greedy_marginal_efficiency,
        baseline_greedy_ratio,
        baseline_uniform,
        baseline_proportional_accuracy,
    ]

    for _alpha in [0.25, 0.3, 0.4, 0.5, 0.55]:
        data["params"]["alpha"] = _alpha
        results: list[dict] = []
        for runner in runners:
            results.append(_parse_result(runner(data)))

        with open(OUTPUT_DIR / f"solution_{_alpha}.json", "w") as f:
            json.dump(results, f)
        
        print(f"Solution saved to {OUTPUT_DIR / f'solution_{_alpha}.json'}")