"""Offline outcomes, on-policy action sampling: one-step GRPO after SFT."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from common import read_jsonl
from rewards import RewardTable
from training_common import add_common_args, common_config, load_model, make_dataset, read_training_rows


def generation_batch(world_size, batch_size, accumulation, group=16):
    size = world_size * batch_size * accumulation
    if min(world_size, batch_size, accumulation) < 1 or size % group:
        raise ValueError("Effective generation batch must be divisible by G=16 (3 GPUs: batch 1, accumulation 16)")
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True, help="frozen train AND val outcome tables")
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=0.04)
    args = parser.parse_args()
    train, val = read_training_rows(args)
    if args.max_eval_examples:
        val = val[:args.max_eval_examples]
    table = RewardTable((row for path in args.scores for row in read_jsonl(path)), train + val)
    scored_ids = {s for s, _ in table.correctness}
    # States with no outcomes at all supply only a format reward and are not
    # useful for this phase. Actions missing *within* a state still score zero.
    train = [s for s in train if s["state_id"] in scored_ids]
    val = [s for s in val if s["state_id"] in scored_ids]
    if not train or not val:
        raise ValueError("At least one scored training AND validation state is required")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    batch = generation_batch(world, args.batch_size, args.grad_accum)
    epochs = args.epochs if args.epochs is not None else 1
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(args.seed)
    model, processor = load_model(args, adapter=args.sft_adapter)
    config = GRPOConfig(**common_config(args, epochs), learning_rate=args.learning_rate,
                        beta=args.beta, num_generations=16, generation_batch_size=batch,
                        per_device_eval_batch_size=16, num_generations_eval=16,
                        max_completion_length=128, temperature=1.0, top_p=1.0,
                        loss_type="grpo", scale_rewards="group", num_iterations=1,
                        chat_template_kwargs={"enable_thinking": False},
                        use_vllm=False, disable_dropout=True, mask_truncated_completions=True,
                        metric_for_best_model="eval_reward", greater_is_better=True)
    # Pass the pretrained PeftModel WITHOUT peft_config. TRL 1.15 creates a
    # frozen `ref` adapter from the SFT weights, preserving the intended KL
    # reference instead of reverting to the unadapted base model.
    trainer = GRPOTrainer(model=model, processing_class=processor, args=config,
                          reward_funcs=table.reward, train_dataset=make_dataset(train, args.data_root),
                          eval_dataset=make_dataset(val, args.data_root))
    if args.beta and "ref" not in model.peft_config:
        raise RuntimeError("TRL did not create the frozen SFT reference adapter")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    # Save only the updated default adapter. The reference is training-only.
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        trainer.accelerator.unwrap_model(trainer.model).save_pretrained(
            args.output_dir / "best_adapter", selected_adapters=["default"])
        processor.save_pretrained(args.output_dir / "best_adapter")
    trainer.save_metrics("validation", trainer.evaluate())


if __name__ == "__main__":
    main()
