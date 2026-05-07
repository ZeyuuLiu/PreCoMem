# PreCoMem

PreCoMem (Predictive Cognitive Memory) is a self-evolving long-term memory
framework for conversational LLM agents. Memory is treated as a dynamic
prediction of the user's state. A reliability-weighted surprisal signal
gates a deterministic three-operator update — MAINTAIN, PROFILE, and
CORRECT — so that consistent observations are reinforced, ambiguous cues
are buffered as low-confidence hypotheses, and reliably contradicted
beliefs are softly decayed.

This repository contains:

- the PreCoMem framework (`precomem/`),
- evaluation pipelines for LoCoMo, LongMemEval, PersonaMem, and the
  companion DiMoBench (`benchmarks/`, `evaluation/`, `scripts/`),
- the DiMoBench construction pipeline with an explicit
  generator–verifier separation (`scripts/build_dimobench.py`).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...   # required for LLM-based reasoning
export GEMINI_API_KEY=...   # only needed for DiMoBench verification
```

The default backbone is `gpt-4o-mini`; switch to `gpt-4.1` via the YAML
config or the `--backbone` CLI flag. Dense embeddings default to
`Qwen/Qwen3-Embedding-0.6B`; the contradiction verifier defaults to
`cross-encoder/nli-deberta-v3-base`. All model identifiers and
hyperparameters live in `configs/default.yaml`.

## Quick start

```bash
python -m scripts.run_locomo --data data/locomo10.json --backbone gpt-4o-mini
python -m scripts.run_longmemeval --data data/longmemeval_s.json
python -m scripts.run_personamem --data data/personamem_v2_32k.json
python -m scripts.run_dimobench --data data/dimobench/persona_a.json
```

Each run produces JSONL traces with the per-turn operator decisions
(MAINTAIN / PROFILE / CORRECT), the belief-store snapshot, and the
LLM-as-judge verdicts. Reports follow the default evaluation pipeline.

## Reproducing main results

| Benchmark      | Script                              |
|----------------|-------------------------------------|
| LoCoMo         | `python -m scripts.run_locomo`      |
| LongMemEval    | `python -m scripts.run_longmemeval` |
| PersonaMem-v2  | `python -m scripts.run_personamem`  |
| DiMoBench      | `python -m scripts.run_dimobench`   |

Default hyperparameters used in our reference runs:
`k=10`, `(θ_low, θ_high) = (0.2, 0.6)`, `λ = 0.5`, `β = 1.0`, `γ = 0.05`,
`τ_promote = 0.80`, hypothesis prune threshold `0.1`, three random seeds.

## Repository layout

```
precomem/        # core framework
  memory/        # belief store, episodic cache, topic table
  retrieval/     # tri-signal retrieval, BM25, embeddings
  surprisal/     # NLI verifier, reliability ρ, S_raw, S_eff
  operators/     # MAINTAIN, PROFILE, CORRECT
  agent/         # PreCoMem agent, LLM client, prompts
  utils/         # config, logging, helpers
benchmarks/      # dataset loaders
evaluation/      # judge, evaluation prompts, metrics
scripts/         # CLI entry points
tests/           # smoke tests
```

## License

The released code is for research use under the MIT License. See
`LICENSE` for details.
