"""
smollm2_trainer.py
==================
Fine-tunes HuggingFace SmolLM2-135M on a JSONL dataset with the schema:
    {"input": "...", "output": "...", "logits": {"ACTION_NAME": x, ...}}

Design choices
--------------
* STRUCTURE_TOKENS and COMMANDABLE_ACTIONS are added as whole-word special
  tokens to the tokenizer and the model's embedding table is resized.
* CausalLM objective — only output tokens contribute to the loss (input masked).
* Dual-target loss, both operating exclusively on the 57 action token IDs:
    hard_loss  = CrossEntropy restricted to action-token vocab positions
    soft_loss  = KL-divergence against provided logits (keyed by action name)
* Saved checkpoint is loadable by GlobalModelManager via SmolLMWrapper.

Quick start
-----------
    python smollm2_trainer.py \
        --data_path  train.jsonl \
        --output_dir ./checkpoints/smollm2-ft \
        --epochs      3 \
        --batch_size  8 \
        --alpha       0.5          # 0=pure soft, 1=pure hard
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from loguru import logger

# ---------------------------------------------------------------------------
# Domain tokens
# ---------------------------------------------------------------------------

STRUCTURE_TOKENS = [
    "S_FRAME", "S_HP", "S_ACTION", "S_STATE",
    "S_POS_TOP", "S_POS_LEFT", "S_POS_BOT", "S_POS_RIGHT",
    "S_VX", "S_VY", "S_ENERGY",
    "O_FRAME", "O_HP", "O_ACTION", "O_STATE",
    "O_POS_TOP", "O_POS_LEFT", "O_POS_BOT", "O_POS_RIGHT",
    "O_VX", "O_VY", "O_ENERGY",
    "DIST_X", "DIST_Y", "HAS_PROJ", "PROJ_VX", "PROJ_VY", "PROJ_FRAME",
    "PROJ_TOP", "PROJ_LEFT", "PROJ_RIGHT", "PROJ_BOT",
]

COMMANDABLE_ACTIONS = [
    "AIR", "AIR_A", "AIR_B", "AIR_D_DB_BA", "AIR_D_DB_BB",
    "AIR_D_DF_FA", "AIR_D_DF_FB", "AIR_DA", "AIR_DB", "AIR_F_D_DFA",
    "AIR_F_D_DFB", "AIR_FA", "AIR_FB", "AIR_GUARD", "AIR_GUARD_RECOV",
    "AIR_RECOV", "AIR_UA", "AIR_UB", "BACK_JUMP", "BACK_STEP",
    "CHANGE_DOWN", "CROUCH", "CROUCH_A", "CROUCH_B", "CROUCH_FA",
    "CROUCH_FB", "CROUCH_GUARD", "CROUCH_GUARD_RECOV", "CROUCH_RECOV", "DASH",
    "DOWN", "FOR_JUMP", "FORWARD_WALK", "JUMP", "LANDING",
    "NEUTRAL", "RISE", "STAND", "STAND_A", "STAND_B",
    "STAND_D_DB_BA", "STAND_D_DB_BB", "STAND_D_DF_FA", "STAND_D_DF_FB", "STAND_D_DF_FC",
    "STAND_F_D_DFA", "STAND_F_D_DFB", "STAND_FA", "STAND_FB", "STAND_GUARD",
    "STAND_GUARD_RECOV", "STAND_RECOV", "THROW_A", "THROW_B", "THROW_HIT",
    "THROW_SUFFER",
]

ALL_SPECIAL_TOKENS = STRUCTURE_TOKENS + COMMANDABLE_ACTIONS


def build_tokenizer(model_name: str) -> AutoTokenizer:
    """
    Load tokenizer and add all domain tokens as atomic special tokens.
    Each token (e.g. 'STAND_A') is guaranteed to encode as a single token ID.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.add_special_tokens({"additional_special_tokens": ALL_SPECIAL_TOKENS})
    logger.info(
        f"Tokenizer vocab size after adding domain tokens: {len(tokenizer)}"
    )
    return tokenizer


def get_action_token_ids(tokenizer) -> torch.Tensor:
    """
    Returns a 1-D LongTensor of the token IDs that correspond to
    COMMANDABLE_ACTIONS, in the same order as the list.
    Because they were added as special tokens, each encodes as a single ID.
    """
    ids = [tokenizer.convert_tokens_to_ids(a) for a in COMMANDABLE_ACTIONS]
    assert all(i != tokenizer.unk_token_id for i in ids), \
        "Some action tokens were not found in the vocabulary."
    return torch.tensor(ids, dtype=torch.long)  # (57,)



class SmolDataset(Dataset):
    """
    Sequence format:
        [BOS] <structure-token input> <action output token> [EOS]

    Labels:  -100 for input portion; action token ID for the output portion.

    soft_probs:  probability distribution over COMMANDABLE_ACTIONS (57 classes),
                 derived from the "logits" dict in each example.
                 The order matches COMMANDABLE_ACTIONS exactly.
    """

    def __init__(
            self,
            path: str,
            tokenizer,
            max_length: int = 512,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.examples: List[Dict] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

        logger.info(f"Dataset loaded: {len(self.examples)} examples")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]

        input_ids_raw = self.tokenizer.encode(ex["input"], add_special_tokens=False)
        output_ids_raw = self.tokenizer.encode(ex["output"], add_special_tokens=False)

        bos = [self.tokenizer.bos_token_id] if self.tokenizer.bos_token_id is not None else []
        eos = [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else []

        # Full sequence: BOS + input + output + EOS
        all_ids = bos + input_ids_raw + output_ids_raw + eos
        output_start = len(bos) + len(input_ids_raw)

        if len(all_ids) > self.max_length:
            keep_output = self.max_length - output_start
            if keep_output <= 0:
                all_ids = all_ids[:self.max_length]
                output_start = self.max_length
            else:
                all_ids = all_ids[:output_start] + all_ids[output_start: output_start + keep_output]

        seq_len = len(all_ids)

        # Labels: -100 for input, actual IDs for output
        labels = [-100] * output_start + all_ids[output_start:]

        # Pad to max_length
        pad_id = self.tokenizer.pad_token_id or 0
        pad_len = self.max_length - seq_len
        attention_mask = [1] * seq_len + [0] * pad_len
        all_ids = all_ids + [pad_id] * pad_len
        labels = labels + [-100] * pad_len

        # --- Soft targets: map logit dict → fixed-order COMMANDABLE_ACTIONS vector ---
        raw_logits = ex.get("logits", {})
        soft_logits = torch.tensor(
            [float(raw_logits.get(a, 0.0)) for a in COMMANDABLE_ACTIONS],
            dtype=torch.float32,
        )
        # Soft probability distribution over the 57 actions
        soft_probs = F.softmax(soft_logits, dim=-1)  # (57,)

        return {
            "input_ids": torch.tensor(all_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "soft_probs": soft_probs,  # (57,)
            "output_start": torch.tensor(output_start, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

def combined_loss(
        logits: torch.Tensor,
        labels: torch.Tensor,
        soft_probs: torch.Tensor,
        output_starts: torch.Tensor,
        action_token_ids: torch.Tensor,
        alpha: float = 0.5,
        temperature: float = 2.0,
) -> torch.Tensor:
    """
    L = alpha * hard_loss + (1 - alpha) * soft_loss

    Both losses operate ONLY on the 57 COMMANDABLE_ACTION vocab positions.

    hard_loss
    ---------
    We mask the full vocabulary down to 57 positions and compute CE.
    The label for each output position must be remapped to its index in
    action_token_ids (0-56) rather than the raw vocab ID.

    soft_loss
    ---------
    At each example's first output token position we extract the model's
    57-dim slice (indexed by action_token_ids) and compute KL vs soft_probs.
    """
    B, T, V = logits.shape
    device = logits.device
    action_ids = action_token_ids.to(device)  # (57,)
    N_ACT = action_ids.shape[0]  # 57

    shift_logits = logits[:, :-1, :].contiguous()  # (B, T-1, V)
    shift_labels = labels[:, 1:].contiguous()  # (B, T-1)


    action_logits = shift_logits[:, :, action_ids]

    reverse_map = torch.full((V,), -1, dtype=torch.long, device=device)
    reverse_map[action_ids] = torch.arange(N_ACT, device=device)

    active_mask = shift_labels != -100
    remapped = shift_labels.clone()
    remapped[active_mask] = reverse_map[shift_labels[active_mask]]

    non_action_mask = active_mask & (remapped == -1)
    remapped[non_action_mask] = -100

    hard_loss = F.cross_entropy(
        action_logits.reshape(-1, N_ACT),
        remapped.reshape(-1),
        ignore_index=-100,
    )

    if alpha >= 1.0:
        return hard_loss


    gather_pos = (output_starts - 1).clamp(min=0).to(device)

    out_action_logits = shift_logits[
        torch.arange(B, device=device), gather_pos
    ][:, action_ids]

    log_model_probs = F.log_softmax(out_action_logits / temperature, dim=-1)
    target_probs = soft_probs.to(device)

    soft_loss = F.kl_div(log_model_probs, target_probs, reduction="batchmean")

    return alpha * hard_loss + (1.0 - alpha) * soft_loss




def train(
        model_name: str = "HuggingFaceTB/SmolLM2-135M",
        data_path: str = "transformed_dataset.jsonl",
        eval_path: Optional[str] = None,
        output_dir: str = "./checkpoints/smollm2-ft",
        epochs: int = 3,
        batch_size: int = 16,
        grad_accum: int = 4,
        lr: float = 3e-4,
        warmup_ratio: float = 0.05,
        max_length: int = 256,
        alpha: float = 0.5,
        temperature: float = 2.0,
        save_every_n_steps: int = 500,
        fp16: bool = True,
        seed: int = 42,
):
    torch.manual_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    # --- Tokenizer (with domain special tokens) ---
    tokenizer = build_tokenizer(model_name)

    # Pre-compute the action token IDs once; shared by dataset + loss
    action_token_ids = get_action_token_ids(tokenizer)
    logger.info(f"Action token IDs (first 5): {action_token_ids[:5].tolist()}")

    # --- Datasets ---
    train_ds = SmolDataset(data_path, tokenizer, max_length=max_length)
    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True,
    )

    eval_dl = None
    if eval_path and Path(eval_path).exists():
        eval_ds = SmolDataset(eval_path, tokenizer, max_length=max_length)
        eval_dl = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    logger.info(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
    )

    model.resize_token_embeddings(len(tokenizer))
    model = model.to(device)
    model.train()
    logger.info(f"Embedding table resized to {len(tokenizer)} tokens")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(train_dl) / grad_accum) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=fp16 and device.type == "cuda")

    global_step = 0
    best_eval_loss = float("inf")

    for epoch in range(1, epochs + 1):
        logger.info(f"=== Epoch {epoch}/{epochs} ===")
        epoch_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_dl, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            soft_probs = batch["soft_probs"].to(device)
            output_starts = batch["output_start"].to(device)

            with torch.amp.autocast(device_type="cuda", enabled=fp16 and device.type == "cuda"):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = combined_loss(
                    outputs.logits, labels, soft_probs, output_starts,
                    action_token_ids=action_token_ids,
                    alpha=alpha,
                    temperature=temperature,
                )
                loss = loss / grad_accum

            scaler.scale(loss).backward()
            epoch_loss += loss.item() * grad_accum

            if step % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                current_scale = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                if current_scale == scaler.get_scale():
                    scheduler.step()

                optimizer.zero_grad()
                global_step += 1

                if global_step % 50 == 0:
                    logger.info(
                        f"step {global_step} | loss {epoch_loss / step:.4f} | "
                        f"lr {scheduler.get_last_lr()[0]:.2e}"
                    )

                if save_every_n_steps > 0 and global_step % save_every_n_steps == 0:
                    ckpt = Path(output_dir) / f"step-{global_step}"
                    model.save_pretrained(ckpt)
                    tokenizer.save_pretrained(ckpt)
                    logger.info(f"Checkpoint saved: {ckpt}")

                    step_ckpts = sorted(
                        Path(output_dir).glob("step-*"),
                        key=lambda x: int(x.name.split("-")[1])
                    )

                    max_to_keep = 1
                    if len(step_ckpts) > max_to_keep:
                        for old_ckpt in step_ckpts[:-max_to_keep]:
                            import shutil
                            shutil.rmtree(old_ckpt)
                            logger.info(f"Removed old step checkpoint to save space: {old_ckpt}")

        avg_loss = epoch_loss / len(train_dl)
        logger.info(f"Epoch {epoch} avg train loss: {avg_loss:.4f}")

        if eval_dl is not None:
            model.eval()
            eval_loss = 0.0
            with torch.no_grad():
                for batch in eval_dl:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)
                    soft_probs = batch["soft_probs"].to(device)
                    output_starts = batch["output_start"].to(device)
                    with torch.cuda.amp.autocast(enabled=fp16 and device.type == "cuda"):
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                        loss = combined_loss(
                            outputs.logits, labels, soft_probs, output_starts,
                            action_token_ids=action_token_ids,
                            alpha=alpha, temperature=temperature,
                        )
                    eval_loss += loss.item()
            avg_eval = eval_loss / len(eval_dl)
            logger.info(f"Epoch {epoch} eval loss: {avg_eval:.4f}")
            if avg_eval < best_eval_loss:
                best_eval_loss = avg_eval
                best_path = Path(output_dir) / "best"
                model.save_pretrained(best_path)
                tokenizer.save_pretrained(best_path)
                logger.info(f"New best model saved: {best_path}")
            model.train()

    # Final save — tokenizer must be saved alongside model so SmolLMWrapper
    # reloads the expanded vocabulary correctly.
    final_path = Path(output_dir) / "final"
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info(f"Training complete. Final model saved to: {final_path}")
    return str(final_path)

# Wrapper to fit constraints
class SmolLMWrapper:
    def __init__(
            self,
            model_path: str,
            device: str = "cuda",
            max_new_tokens: int = 8,
            temperature: float = 0.0,  # greedy
            top_p: float = 1.0,
            **kwargs,
    ):
        self.model_path = model_path
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        logger.info(f"SmolLMWrapper: loading from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()

        # Cache valid action token IDs for constrained decoding
        self._action_token_ids = get_action_token_ids(self.tokenizer).tolist()
        logger.info(
            f"SmolLMWrapper ready — {len(self._action_token_ids)} action tokens available"
        )

    # ------------------------------------------------------------------
    def _action_logits_processor(self, input_ids, scores):
        """
        Logits processor that masks all non-action tokens to -inf so the
        model can only emit one of the 57 COMMANDABLE_ACTIONS.
        """
        mask = torch.full_like(scores, float("-inf"))
        mask[:, self._action_token_ids] = scores[:, self._action_token_ids]
        return mask

    def get_actions(self, prompt: str) -> list:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1]
        action_logits = logits[self._action_token_ids]
        best_idx = torch.argmax(action_logits).item()

        return [COMMANDABLE_ACTIONS[best_idx]]

    # ------------------------------------------------------------------
    def generate(self, prompt: str, max_new_tokens: Optional[int] = None, **kwargs) -> str:
        """
        Takes a raw game-state string (already structured with STRUCTURE_TOKENS)
        and returns the chosen action name as a string, e.g. 'STAND_B'.
        """
        max_new_tokens = max_new_tokens or self.max_new_tokens

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=(self.temperature > 0),
                temperature=self.temperature if self.temperature > 0 else 1.0,
                top_p=self.top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                logits_processor=[self._action_logits_processor],
            )

        new_tokens = output_ids[0, enc["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def __call__(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)

    def shutdown(self):
        """Called by GlobalModelManager.cleanup_all_models()."""
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("SmolLMWrapper shut down")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune SmolLM2-135M with soft+hard targets")
    p.add_argument("--model_name", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--data_path", required=True)
    p.add_argument("--eval_path", default=None)
    p.add_argument("--output_dir", default="./checkpoints/smollm2-ft")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--alpha", type=float, default=0.5,
                   help="0 = pure soft-target KL, 1 = pure hard CE")
    p.add_argument("--temperature", type=float, default=2.0,
                   help="Distillation temperature for soft KL loss")
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--no_fp16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        model_name=args.model_name,
        data_path=args.data_path,
        eval_path=args.eval_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_length=args.max_length,
        alpha=args.alpha,
        temperature=args.temperature,
        save_every_n_steps=args.save_every,
        fp16=not args.no_fp16,
        seed=args.seed,
    )