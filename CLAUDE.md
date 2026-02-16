# CLAUDE.md

## MANDATORY: Consult Codex

**For ALL major decisions, code changes, and plans: consult Codex BEFORE declaring complete.**

This is not optional. Codex catches mistakes, verifies math, and provides independent review.

```bash
echo "Your detailed prompt with full code context" | codex exec
```

**What requires verification:**
- Any non-trivial code change
- Architecture decisions
- Mathematical implementations (loss functions, JVP, gradients)
- Performance optimizations
- Bug fixes that touch core logic

**Provide full context** - complete code, equations, what it should do, edge cases. Address all feedback before proceeding.

---

## CRITICAL: Experiment Monitoring

**NEVER stop monitoring experiments until explicitly told to stop.**

When running experiments:
1. Continuously check status and training progress
2. Update `EXPERIMENT_LOG.md` with results as they come in
3. Start next experiment immediately when one completes
4. Report failures promptly and restart

## Project Overview

Flow Matching research codebase with MeanFlow implementation for single-step generation.

## Experiment Log

**Always keep `EXPERIMENT_LOG.md` up to date** with configs, commands, results, and observations.

## Device Strategy

- **MPS** (MacBook Pro): Primary device for all development and training

```bash
python launcher.py run_name=exp dataloaders=cifar10 model=unet loss=meanflow
```

**WARNING: Do NOT use `torch.compile` with MeanFlow/JVP** - adds compile overhead without speedup, some modes incompatible.

## Code Quality

Write clean, direct code. No defensive programming.

- **Typing**: `list[int]`, `dict[str, Any]`, `x: int | None = None`
- **Files**: Use `pathlib.Path`, never `os.path`
- **No** unnecessary `hasattr()`, defensive try-except, or overly cautious None checks
- **No** `__init__.py` files unless explicitly asked
- Prefer inheritance over Protocols

## Setup

```bash
./scripts/setup-hooks.sh  # Install pre-commit hooks (runs tests before commit)
```

## Commands

### Training

```bash
# Every run needs run_name - use descriptive names: cifar10_unet_lr1e4, dit_b_bs64_ep100
python launcher.py run_name=my_experiment

# Resume
python launcher.py run_name=my_experiment resume=true
```

### Trackio

```bash
trackio show --project denoising-zoo
trackio list runs --project denoising-zoo
python scripts/trackio_delete.py --list  # Always list before deleting
```

## Architecture

### Input Pattern
Models receive state + time fused: `(B, C, H, W)` + `(B, 2)` → `(B, C+2, H, W)`

### MeanFlow
Single-step generation: `x = noise + model(noise, r=0, t=1)` (1 NFE)

### Key Files
- `losses/meanflow_loss.py`: MeanFlow loss with JVP
- `configs/`: Hydra YAML configs
- `models/unet/`, `models/dit/`: Model implementations

### Checkpoints
- Live: `outputs/ckpts/<arch>/last.pt`
- Archive: `outputs/ckpts/<arch>/archive/<run_name>_epoch_XXXX.pt`
