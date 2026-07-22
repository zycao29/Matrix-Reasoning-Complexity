import os
import re
import csv
import json
import math
import random
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List

import torch # type: ignore
from PIL import Image
from datasets import Dataset # type: ignore
from sklearn.model_selection import KFold # type: ignore

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model # type: ignore
from trl import SFTTrainer, SFTConfig # type: ignore


FIXED_PROMPT = """You are solving an RPM (Raven's Progressive Matrices) puzzle.

The image shows a matrix puzzle with one missing cell and several answer options.

Your task:
- Choose EXACTLY ONE option that best completes the pattern.

Output rules (VERY IMPORTANT):
- Output EXACTLY one answer label.
- Put it on the first line only.
- Do not output any explanation.
- Do not output any extra words.
- Do not output punctuation.
"""


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_answer(ans: str) -> str:
    return str(ans).strip().upper()


def extract_pred(text: str) -> str:
    text = text.strip()
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    first_line = lines[0] if lines else text

    m = re.search(r"[A-Za-z0-9]+", first_line)
    if m:
        return normalize_answer(m.group(0))

    m = re.search(r"[A-Za-z0-9]+", text)
    if m:
        return normalize_answer(m.group(0))

    return ""


def make_messages(sample: Dict[str, Any], prompt_text: str) -> List[Dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample["image"]},
                {"type": "text", "text": prompt_text},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": str(sample["answer"])},
            ],
        },
    ]


@dataclass
class RPMCollator:
    processor: Any
    prompt_text: str

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = []
        images = []

        for feature in features:
            messages = make_messages(feature, self.prompt_text)

            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(text)

            image = Image.open(feature["image"]).convert("RGB")
            images.append(image)

        batch = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )

        labels = batch["input_ids"].clone()

        pad_token_id = self.processor.tokenizer.pad_token_id
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100

        image_token_id = getattr(self.processor.tokenizer, "image_token_id", None)
        if image_token_id is not None:
            labels[labels == image_token_id] = -100

        batch["labels"] = labels
        return batch


def build_model_and_processor(
    model_id: str,
    use_4bit: bool,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    min_pixels: int,
    max_pixels: int,
):
    processor = AutoProcessor.from_pretrained(
        model_id,
        use_fast=False,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )

    if hasattr(processor, "tokenizer") and processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    quant_config = None
    if use_4bit and torch.cuda.is_available():
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        )

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
    )

    model = get_peft_model(model, lora_config)
    return model, processor


def evaluate_accuracy(model, processor, val_samples: List[Dict[str, Any]], prompt_text: str) -> float:
    correct = 0
    total = 0

    for sample in val_samples:
        image = Image.open(sample["image"]).convert("RGB")
        gt = normalize_answer(sample["answer"])

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sample["image"]},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = processor(
            text=[text],
            images=[image],
            return_tensors="pt"
        )

        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False
            )

        generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
        raw = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0].strip()

        pred = extract_pred(raw)
        correct += int(pred == gt)
        total += 1

    return correct / total if total > 0 else 0.0


def run_cv_search(
    all_samples: List[Dict[str, Any]],
    args,
    prompt_text: str,
):
    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    # You can edit / expand this grid
    param_grid = [
        # {
        #     "name": "cfg1",
        #     "num_train_epochs": 8,
        #     "learning_rate": 1e-4,
        #     "gradient_accumulation_steps": 8,
        #     "per_device_train_batch_size": 1,
        #     "per_device_eval_batch_size": 1,
        #     "lora_r": 16,
        #     "lora_alpha": 32,
        #     "lora_dropout": 0.05,
        # },
        {
            "name": "cfg2",
            "num_train_epochs": 12,
            "learning_rate": 1e-4,
            "gradient_accumulation_steps": 8,
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
        },
        {
            "name": "cfg3",
            "num_train_epochs": 8,
            "learning_rate": 2e-4,
            "gradient_accumulation_steps": 8,
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
        },
    ]

    all_results = []

    cv_root = os.path.join(args.output_root, "cv_search")
    os.makedirs(cv_root, exist_ok=True)

    for cfg in param_grid:
        print("=" * 100)
        print(f"Running config: {cfg['name']}")
        fold_scores = []

        cfg_dir = os.path.join(cv_root, cfg["name"])
        os.makedirs(cfg_dir, exist_ok=True)

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(all_samples), start=1):
            print("-" * 100)
            print(f"Config {cfg['name']} | Fold {fold_idx}/{args.n_splits}")

            train_samples = [all_samples[i] for i in train_idx]
            val_samples = [all_samples[i] for i in val_idx]

            train_ds = Dataset.from_list(train_samples)
            val_ds = Dataset.from_list(val_samples)

            model, processor = build_model_and_processor(
                model_id=args.model_id,
                use_4bit=args.use_4bit,
                lora_r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
            )

            collator = RPMCollator(processor=processor, prompt_text=prompt_text)

            fold_out = os.path.join(cfg_dir, f"fold_{fold_idx}")
            os.makedirs(fold_out, exist_ok=True)

            training_args = SFTConfig(
                output_dir=fold_out,
                num_train_epochs=cfg["num_train_epochs"],
                learning_rate=cfg["learning_rate"],
                per_device_train_batch_size=cfg["per_device_train_batch_size"],
                per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
                gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
                logging_steps=1,
                eval_strategy="no",
                save_strategy="epoch",
                save_total_limit=1,
                warmup_ratio=0.1,
                lr_scheduler_type="cosine",
                bf16=torch.cuda.is_available(),
                fp16=False,
                remove_unused_columns=False,
                report_to="none",
                max_length=None,
                dataset_text_field="answer",
            )

            trainer = SFTTrainer(
                model=model,
                args=training_args,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                data_collator=collator,
                processing_class=processor,
            )

            trainer.train()

            acc = evaluate_accuracy(model, processor, val_samples, prompt_text)
            fold_scores.append(acc)

            with open(os.path.join(fold_out, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump({"fold": fold_idx, "accuracy": acc}, f, indent=2)

            print(f"Fold {fold_idx} accuracy: {acc:.4f}")

            del trainer
            del model
            del processor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mean_acc = sum(fold_scores) / len(fold_scores)
        std_acc = math.sqrt(sum((x - mean_acc) ** 2 for x in fold_scores) / len(fold_scores))

        result = {
            "config_name": cfg["name"],
            "mean_accuracy": mean_acc,
            "std_accuracy": std_acc,
            **cfg
        }
        all_results.append(result)

        print(f"Config {cfg['name']} | mean_acc={mean_acc:.4f}, std={std_acc:.4f}")

    all_results = sorted(all_results, key=lambda x: x["mean_accuracy"], reverse=True)

    with open(os.path.join(cv_root, "cv_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    csv_path = os.path.join(cv_root, "cv_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
        writer.writeheader()
        writer.writerows(all_results)

    best_cfg = all_results[0]
    print("\nFinished CV search.")
    print(f"Best config: {best_cfg['config_name']} with mean_accuracy={best_cfg['mean_accuracy']:.4f}")
    return best_cfg


def train_final_model(
    all_samples: List[Dict[str, Any]],
    best_cfg: Dict[str, Any],
    args,
    prompt_text: str,
):
    print("=" * 100)
    print("Training final model on ALL data with best config")
    print(json.dumps(best_cfg, indent=2))

    final_dir = os.path.join(args.output_root, "final_model")
    os.makedirs(final_dir, exist_ok=True)

    train_ds = Dataset.from_list(all_samples)

    model, processor = build_model_and_processor(
        model_id=args.model_id,
        use_4bit=args.use_4bit,
        lora_r=best_cfg["lora_r"],
        lora_alpha=best_cfg["lora_alpha"],
        lora_dropout=best_cfg["lora_dropout"],
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    collator = RPMCollator(processor=processor, prompt_text=prompt_text)

    training_args = SFTConfig(
        output_dir=final_dir,
        num_train_epochs=best_cfg["num_train_epochs"],
        learning_rate=best_cfg["learning_rate"],
        per_device_train_batch_size=best_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=best_cfg["gradient_accumulation_steps"],
        logging_steps=1,
        eval_strategy="no",
        save_strategy="epoch",
        save_total_limit=1,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=torch.cuda.is_available(),
        fp16=False,
        remove_unused_columns=False,
        report_to="none",
        max_length=None,
        dataset_text_field="answer",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
        processing_class=processor,
    )

    trainer.train()

    trainer.model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)

    with open(os.path.join(final_dir, "best_config.json"), "w", encoding="utf-8") as f:
        json.dump(best_cfg, f, indent=2)

    print(f"Final model saved to: {final_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_jsonl", type=str, required=True)
    parser.add_argument("--output_root", type=str, required=True)

    parser.add_argument(
        "--model_id",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="HF model id"
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_splits", type=int, default=3)
    parser.add_argument("--use_4bit", action="store_true")

    parser.add_argument("--prompt_file", type=str, default=None)
    parser.add_argument("--min_pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--max_pixels", type=int, default=1024 * 28 * 28)

    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_root, exist_ok=True)

    if args.prompt_file is not None:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            prompt_text = f.read().strip()
    else:
        prompt_text = FIXED_PROMPT

    all_samples = load_jsonl(args.data_jsonl)

    best_cfg = run_cv_search(
        all_samples=all_samples,
        args=args,
        prompt_text=prompt_text,
    )

    train_final_model(
        all_samples=all_samples,
        best_cfg=best_cfg,
        args=args,
        prompt_text=prompt_text,
    )


if __name__ == "__main__":
    main()