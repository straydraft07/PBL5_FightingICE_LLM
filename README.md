# SmolLM2 FightingICE Action Classifier

Fine-tunes [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) as a fighting-game action classifier for the [FightingICE](http://www.ice.ci.ritsumei.ac.jp/~ftgaic/) competition platform. The model learns to predict the next commandable action from a structured game-state sequence, distilling the soft output distribution of a teacher MLP.

---

## Overview

Rather than treating action selection as a search or generation problem, this trainer casts it as **next-token classification**: the model reads a tokenised game-state frame and predicts one of 57 `COMMANDABLE_ACTIONS` as its next token. Two loss signals are combined:

- **Hard loss** — cross-entropy against the ground-truth action label, restricted to the 57-token action vocabulary.
- **Soft loss** — KL divergence against the teacher MLP's output distribution (provided as pre-computed logits in the dataset), encouraging the student to mimic the teacher's confidence profile rather than just its top-1 choice.

The balance between the two is controlled by `--alpha` (0 = pure soft distillation, 1 = pure hard supervision).

---

## Domain Tokens

All game-state fields and action names are added to the tokenizer as **whole-word special tokens**, so each encodes as a single token ID regardless of its surface form.

**Structure tokens** represent game-state features for both the subject (`S_`) and opponent (`O_`) characters, plus projectile state and relative distances:

```
S_FRAME  S_HP  S_ACTION  S_STATE
S_POS_TOP  S_POS_LEFT  S_POS_BOT  S_POS_RIGHT
S_VX  S_VY  S_ENERGY
O_FRAME  O_HP  ...  (same fields for opponent)
DIST_X  DIST_Y
HAS_PROJ  PROJ_VX  PROJ_VY  PROJ_FRAME  PROJ_TOP  PROJ_LEFT  PROJ_RIGHT  PROJ_BOT
```

**Commandable action tokens** are the 57 legal FightingICE actions the model can output (e.g. `STAND_A`, `CROUCH_B`, `AIR_D_DF_FB`, `THROW_A`, …).

---

## Dataset Format

Training data is a JSONL file where each line has three fields:

```json
{
  "input":  "S_FRAME 42 S_HP 350 S_ACTION STAND ... DIST_X -80",
  "output": "STAND_B",
  "logits": {
    "STAND_A": 0.3,
    "STAND_B": 2.1,
    "CROUCH_B": -0.5,
    ...
  }
}
```

- `input` — structured game-state string built from structure tokens and numeric values.
- `output` — the ground-truth action the teacher MLP chose.
- `logits` — raw (pre-softmax) scores from the teacher MLP over all 57 actions. Missing actions default to 0.

During training, only the output portion of each sequence contributes to the loss (input tokens are masked with `-100`).

---

## Quick Start

```bash
pip install torch transformers loguru

python smollm2_trainer.py \
    --data_path  train.jsonl \
    --output_dir ./checkpoints/smollm2-ft \
    --epochs      3 \
    --batch_size  8 \
    --alpha       0.5
```

### Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--data_path` | *(required)* | Path to training JSONL |
| `--eval_path` | `None` | Optional validation JSONL |
| `--output_dir` | `./checkpoints/smollm2-ft` | Where to save checkpoints |
| `--epochs` | `1` | Training epochs |
| `--batch_size` | `8` | Per-device batch size |
| `--grad_accum` | `4` | Gradient accumulation steps |
| `--lr` | `3e-4` | Peak learning rate |
| `--max_length` | `512` | Max sequence length (tokens) |
| `--alpha` | `0.5` | Loss mix: `0` = pure soft KL, `1` = pure hard CE |
| `--temperature` | `2.0` | Distillation temperature for soft KL |
| `--save_every` | `2000` | Save a step checkpoint every N steps |
| `--no_fp16` | `False` | Disable mixed precision (e.g. CPU training) |
| `--seed` | `42` | Random seed |

---

## Checkpoints

The trainer saves checkpoints to:

```
output_dir/
  step-<N>/     # Periodic mid-training snapshot (only latest kept)
  best/         # Best eval-loss checkpoint (requires --eval_path)
  final/        # End-of-training checkpoint
```

Each checkpoint includes both the model weights and the expanded tokenizer (with domain special tokens), so the vocabulary is correctly restored on reload.

Only the single most recent step checkpoint is retained on disk to save space.

---

## Inference

Use `SmolLMWrapper` to load a checkpoint and run inference:

```python
from smollm2_trainer import SmolLMWrapper

agent = SmolLMWrapper(
    model_path="./checkpoints/smollm2-ft/final",
    device="cuda",
)

game_state = "S_FRAME 42 S_HP 350 S_ACTION STAND ... DIST_X -80"
action = agent.generate(game_state)   # e.g. "STAND_B"

# Or get the top action directly from logits (no generation overhead)
action = agent.get_actions(game_state)[0]
```

`get_actions` is the leaner path: it runs a single forward pass and argmaxes over the 57 action logits without invoking `generate`. Both methods constrain output to the 57 `COMMANDABLE_ACTIONS` — the model cannot emit any other token.

Call `agent.shutdown()` to free GPU memory when done (compatible with `GlobalModelManager.cleanup_all_models()`).

---

## Architecture Notes

- **Base model:** `HuggingFaceTB/SmolLM2-135M` (causal LM)
- **Vocabulary extension:** embedding table is resized after adding 88 domain special tokens (31 structure + 57 action)
- **Training objective:** causal LM with output-only loss masking; dual hard/soft loss over the 57-token action subspace
- **Optimiser:** AdamW with cosine LR schedule and linear warmup (5% of steps)
- **Gradient clipping:** global norm 1.0
- **Mixed precision:** `torch.amp` FP16 on CUDA