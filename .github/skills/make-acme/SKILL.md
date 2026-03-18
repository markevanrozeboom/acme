---
name: make-acme
description: "Build or extend an RL agent in DeepMind Acme using the Actor/Learner/Builder pattern, JAX-first conventions, config dataclasses, replay/adders, and tests. Use when creating a new Acme agent, wiring training components, or debugging Acme architecture alignment. Avoid for generic coding tasks unrelated to Acme."
argument-hint: 'Algorithm name and goal (for example: "create jax PPO agent for discrete control")'
---

# Make ACME

## Outcome

Produce an Acme-conformant agent implementation (prefer JAX) with:

- Clear Actor/Learner/Builder wiring
- Network definitions and config dataclass
- Replay/adapters aligned with learner sample expectations
- Basic unit tests using Acme fakes
- Short README notes on algorithm assumptions and usage

## When To Use

Use this skill when you need to:

- Create a new Acme algorithm under `acme/agents/jax/<algo>/`
- Extend an existing Acme agent with new losses, networks, or replay behavior
- Debug architecture mismatches between adders, replay samples, and learner inputs

Do not use this skill for:

- Non-Acme or non-RL coding tasks
- Pure infrastructure setup unrelated to agent implementation

## Inputs

Collect these inputs before coding:

1. Algorithm and paper reference
2. Backend choice (`jax` or `tf`; default to `jax`)
3. Environment/action space assumptions
4. Training constraints (batch size, replay style, online or offline)
5. Desired completion format (quick checklist vs full implementation)

## Procedure

1. Confirm scope and backend.
2. Check existing implementations in `acme/agents/jax/` (or `acme/agents/tf/`) and copy the closest idiomatic pattern.
3. Define a `config.py` dataclass containing all hyperparameters. Avoid magic numbers in learner/builder code.
4. Create or update `networks.py` to expose network factories and typed network containers.
5. Implement acting flow (`acting.py` or `actor_core.py`) with policy inference and observation handling.
6. Implement `learning.py` with optimizer setup, loss computation, target updates, logging, and state checkpoints as needed.
7. Implement `builder.py` with `make_replay_tables`, `make_adder`, `make_dataset_iterator`, `make_learner`, and `make_actor` wiring.
8. Ensure adder trajectory format exactly matches learner sample structure.
9. Reuse existing Acme losses/adders/networks when possible before writing new primitives.
10. Add tests using `acme/testing/fakes.py` and algorithm-specific test files (`*_test.py`).
11. Run targeted tests first, then broader tests if needed.
12. Document key assumptions and run instructions in a local README.

## Decision Points

- Backend selection:
  - Choose `jax` by default for new work.
  - Use `tf` only if constraints require TF ecosystem compatibility.
- New code vs reuse:
  - Reuse losses from `acme/jax/losses/` or `acme/tf/losses/` when equivalent.
  - Add new loss only if no existing loss matches update equations.
- Adder type:
  - N-step, sequence, or episode adders should be selected based on learner target definition and expected sample tensors.
- Execution mode:
  - Single-process experimentation: `acme.EnvironmentLoop`.
  - Distributed experiments: `acme.jax.experiments.ExperimentConfig` and experiment runners.

## Quality Checks

A change is complete when all checks pass:

1. File layout matches Acme conventions for the selected backend.
2. No mixed JAX/TF dependencies inside a single agent module.
3. Hyperparameters live in config dataclass, not scattered literals.
4. Replay sample shapes and learner input signatures align.
5. Targeted tests pass (at minimum new/updated `*_test.py` files).
6. Public API/docs for the new agent path are updated enough for another engineer to run it.

## Quick Run Commands

```bash
python -m pytest acme/agents/jax/<algo>/learning_test.py -v
bash test.sh
python examples/bsuite/run_dqn.py
```

## Deliverable Checklist

- `acme/agents/<backend>/<algo>/config.py`
- `acme/agents/<backend>/<algo>/networks.py`
- `acme/agents/<backend>/<algo>/acting.py` (or `actor_core.py`)
- `acme/agents/<backend>/<algo>/learning.py`
- `acme/agents/<backend>/<algo>/builder.py`
- `acme/agents/<backend>/<algo>/__init__.py`
- `acme/agents/<backend>/<algo>/*_test.py`
- Optional: `acme/agents/<backend>/<algo>/README.md`
