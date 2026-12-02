"""TRL VLM SFT, language-only LoRA, with held-out action accuracy selection."""
from __future__ import annotations

import argparse

from training_common import add_common_args, common_config, load_model, make_dataset, read_training_rows


def action_accuracy(prediction):
    # Causal logits at t predict labels at t+1. Requiring every supervised
    # completion token (including EOS) to match is greedy exact completion
    # accuracy; prompt and image tokens have label -100 and do not contribute.
    predicted, labels = prediction.predictions[:, :-1], prediction.label_ids[:, 1:]
    mask = labels != -100
    valid = mask.any(axis=1)
    correct = ((predicted == labels) | ~mask).all(axis=1) & valid
    return {"action_accuracy": float(correct.sum() / max(1, valid.sum()))}


def token_argmax(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    # Two epochs by default; the checkpoint is chosen per epoch.
    parser.set_defaults(epochs=2.0)
    args = parser.parse_args()
    train, val = read_training_rows(args)
    if args.max_eval_examples:
        val = val[:args.max_eval_examples]
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(args.seed)
    model, processor = load_model(args)
    config = SFTConfig(**common_config(args, args.epochs), learning_rate=args.learning_rate,
                       per_device_eval_batch_size=1, max_length=None, packing=False,
                       completion_only_loss=True, metric_for_best_model="eval_action_accuracy",
                       greater_is_better=True, eval_accumulation_steps=1)
    trainer = SFTTrainer(model=model, processing_class=processor, args=config,
                         train_dataset=make_dataset(train, args.data_root, sft=True),
                         eval_dataset=make_dataset(val, args.data_root, sft=True),
                         compute_metrics=action_accuracy, preprocess_logits_for_metrics=token_argmax)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(args.output_dir / "best_adapter"))
    if trainer.is_world_process_zero():
        processor.save_pretrained(args.output_dir / "best_adapter")
    trainer.save_metrics("validation", trainer.evaluate())


if __name__ == "__main__":
    main()
