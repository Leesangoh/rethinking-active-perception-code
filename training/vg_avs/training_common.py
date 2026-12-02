"""Lazy training imports and common multimodal/LoRA configuration."""
from __future__ import annotations

import os
from pathlib import Path

from common import ROOT, policy, read_jsonl, require_disjoint, resolve, validate_states


def add_common_args(parser):
    parser.add_argument("--model", default=os.environ.get("ESI_VGAVS_MODEL_PATH"),
                        help="local Qwen weights; alternatively set ESI_VGAVS_MODEL_PATH")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT,
                        help="root for relative image paths (the pack_images.py output directory)")
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--max-pixels", type=int, default=524288)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (short test runs)")
    parser.add_argument("--max-eval-examples", type=int, help="evaluate on the first N validation examples (short test runs)")


def read_training_rows(args):
    train = validate_states(list(read_jsonl(args.train)), "train")
    val = validate_states(list(read_jsonl(args.val)), "val")
    require_disjoint(train, val)
    if not train or not val:
        raise ValueError("Nonempty training and held-out validation states are required")
    if args.batch_size < 1 or args.grad_accum < 1 or args.lora_rank < 1 or args.max_pixels < 1024:
        raise ValueError("Invalid training size")
    if args.epochs is not None and args.epochs <= 0:
        raise ValueError("Epoch count must be positive")
    for row in train + val:
        path = resolve(row["image"], args.data_root)
        if not path.is_file():
            raise FileNotFoundError(path)
    return train, val


def structured_messages(messages):
    # Arrow needs a single content type across roles. This conversion changes
    # no text and makes mixed text/image conversations portable across datasets.
    return [{**m, "content": [{"type": "text", "text": m["content"]}]
             if isinstance(m["content"], str) else m["content"]} for m in messages]


def make_dataset(rows, data_root, sft=False):
    from datasets import Dataset, Image

    records = []
    for row in rows:
        prompt = policy.policy_messages(row["question"], row["options"], row["actions"])
        item = {"prompt": structured_messages(prompt), "image": str(resolve(row["image"], data_root)),
                "state_id": row["state_id"], "chat_template_kwargs": {"enable_thinking": False}}
        if sft:
            policy.parse_action(row["completion"][0]["content"], row["actions"])
            item["completion"] = structured_messages(row["completion"])
        records.append(item)
    return Dataset.from_list(records).cast_column("image", Image())


def language_lora_targets(named_modules, linear_class):
    # Explicit full paths avoid accidentally adapting a vision q_proj/v_proj.
    # The standard projections are supported by vLLM's Qwen LoRA loader;
    # Gated DeltaNet fused projections and the vision merger stay frozen.
    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    targets = [name for name, module in named_modules
               if "language_model" in name.split(".") and name.rsplit(".", 1)[-1] in suffixes
               and isinstance(module, linear_class)]
    if not targets:
        raise ValueError("No language-model LoRA targets found; inspect the local model architecture")
    return targets


def load_model(args, adapter=None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not args.model:
        raise ValueError("Set --model or ESI_VGAVS_MODEL_PATH")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    image_processor = processor.image_processor
    if hasattr(image_processor, "max_pixels"):
        image_processor.max_pixels = args.max_pixels
    if hasattr(image_processor, "size") and isinstance(image_processor.size, dict):
        image_processor.size["longest_edge"] = args.max_pixels
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation=args.attention,
        device_map={"": local_rank}, local_files_only=True,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True, local_files_only=True)
    else:
        targets = language_lora_targets(model.named_modules(), torch.nn.Linear)
        config = LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.0,
                            target_modules=targets, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and ("language_model" not in name.split(".") or "lora_" not in name):
            raise ValueError("Unexpected trainable parameter outside language LoRA: " + name)
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("Empty LoRA parameter set")
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, processor


def common_config(args, epochs):
    return dict(
        output_dir=str(args.output_dir), num_train_epochs=epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused", lr_scheduler_type="cosine", warmup_steps=0.03,   # transformers 5: a float < 1 is a ratio
        logging_steps=10, report_to="none", save_strategy="epoch", eval_strategy="epoch",
        load_best_model_at_end=True, seed=args.seed, data_seed=args.seed,
        remove_unused_columns=False, ddp_find_unused_parameters=False,
        dataloader_num_workers=0,
    )
