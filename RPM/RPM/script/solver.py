import os
import re
import csv
import glob
import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel


def natural_sort_key(s):
    """
    Sort filenames like:
    L1_Q2.png before L1_Q10.png
    """
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r'(\d+)', str(s))
    ]


def load_prompt(prompt_file: str) -> str:
    with open(prompt_file, "r", encoding="utf-8") as f:
        return f.read().strip()


def extract_answer(output_text: str, choice_type: str) -> str:
    """
    Extract answer according to choice_type:
    - digit  -> first digit-like token
    - letter -> first letter-like token
    """
    text = output_text.strip()
    if not text:
        return ""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first_line = lines[0] if lines else text

    if choice_type == "digit":
        if re.fullmatch(r"\d", first_line):
            return first_line

        m = re.search(r"\b(\d)\b", first_line)
        if m:
            return m.group(1)

        m = re.search(r"(\d)", text)
        if m:
            return m.group(1)

        return ""

    elif choice_type == "letter":
        if re.fullmatch(r"[A-Za-z]", first_line):
            return first_line.upper()

        m = re.search(r"\b([A-Za-z])\b", first_line)
        if m:
            return m.group(1).upper()

        m = re.search(r"([A-Za-z])", text)
        if m:
            return m.group(1).upper()

        return ""

    else:
        raise ValueError(f"Unsupported choice_type: {choice_type}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Folder containing RPM images"
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        required=True,
        help="Path to prompt text file"
    )
    parser.add_argument(
        "--choice_type",
        type=str,
        #required=True,
        default="digit",
        choices=["digit", "letter"],
        help="Answer type: digit or letter"
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="answers.csv",
        help="Path to save output CSV"
    )
    parser.add_argument(
        "--base_model_id",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Base Hugging Face model id"
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="Path to fine-tuned LoRA adapter folder (e.g. ./final_model)"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=16,
        help="Maximum number of generated tokens"
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    prompt_file = Path(args.prompt_file)
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    adapter_path = Path(args.adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter path not found: {adapter_path}")

    prompt = load_prompt(str(prompt_file))

    # Find image files
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"]
    image_paths = []
    for ext in exts:
        image_paths.extend(glob.glob(str(data_dir / ext)))

    image_paths = sorted(image_paths, key=natural_sort_key)

    if len(image_paths) == 0:
        raise ValueError(f"No image files found in {data_dir}")

    print(f"Found {len(image_paths)} images in {data_dir}")
    print(f"choice_type = {args.choice_type}")
    print(f"Base model = {args.base_model_id}")
    print(f"Adapter path = {adapter_path}")

    # processor 可以直接从 adapter 目录加载
    # 因为你保存 final_model 时已经 save_pretrained(processor)
    processor = AutoProcessor.from_pretrained(
        str(adapter_path),
        min_pixels=256 * 28 * 28,
        max_pixels=1024 * 28 * 28,
        use_fast=False
    )

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print("Loading base model...")
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model_id,
        torch_dtype=dtype,
        device_map="auto"
    )

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path)
    )
    model.eval()

    results = []

    for idx, image_path in enumerate(image_paths, start=1):
        image_path = str(image_path)
        image_name = os.path.basename(image_path)

        print(f"[{idx}/{len(image_paths)}] Processing {image_name}")

        image = Image.open(image_path).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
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

        for k, v in inputs.items():
            if hasattr(v, "to"):
                inputs[k] = v.to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False
            )

        generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]

        output_text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0].strip()

        answer = extract_answer(output_text, args.choice_type)

        print(f"  raw output: {repr(output_text)}")
        print(f"  parsed answer: {answer}")

        results.append({
            "image_name": image_name,
            "answer": answer
        })

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "answer"])
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved results to: {output_csv.resolve()}")


if __name__ == "__main__":
    main()