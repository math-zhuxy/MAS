# Repo of "A Nonlinear Integer Programming Framework for Budget-Constrained Agent Selection in LLM Compliance Review"

Budget-constrained configuration optimization to minimize false negative rate.

## Requirements

Python 3.10+. Install dependencies:

```bash
pip install numpy scipy matplotlib
```

Create `input/agents.json` and `input/params.json` before running.

## Files

```
├── main.md           # Problem formulation (reference)
├── model.py          # Input loading, path constants, AlgResult
├── objective.py      # Exact FNR objective and constraints (DP)
├── approx.py         # FNR approximations for the solver
├── approx_sample.py  # Sample configs and write approx_comparison.npz
├── approx_plot.py    # Plot approximation diagnostics from npz
├── baselines.py      # Baseline heuristics for comparison
├── solver.py         # Continuous relax → discretize → local refine
├── runner.py         # Run proposed method + baselines → solution.json
├── plot_result.py    # FNR and runtime comparison plots
├── input/            # Instance inputs (gitignored)
├── output/           # Numerical results (gitignored)
└── figure/           # Generated figures (gitignored)
```

## Module Dependencies

```mermaid
flowchart TB
  input[input/agents.json + params.json]
  model[model.py]
  obj[objective.py]
  app[approx.py]
  samp[approx_sample.py]
  aplot[approx_plot.py]
  bas[baselines.py]
  sol[solver.py]
  run[runner.py]
  pres[plot_result.py]
  out[output/]
  fig[figure/]

  input --> model
  model --> obj
  model --> samp
  model --> pres
  obj --> bas
  obj --> samp
  app --> samp
  app --> sol
  obj --> sol
  bas --> run
  sol --> run
  run --> out
  samp --> out
  aplot --> fig
  pres --> fig
  samp --> aplot
```



## How to Run

**Main pipeline** — solve and compare methods:

```bash
python runner.py
python plot_result.py
```

**Approximation diagnostics** (optional):

```bash
python approx_sample.py
python approx_plot.py
```

Outputs: `output/solution.json`, `output/approx_comparison.npz`, and PDFs under `figure/`.