import os
import re
import csv
import glob
import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def natural_sort_key(s):
    """
    Sort filenames like:
    L1_Q2.png before L1_Q10.png
    """
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", str(s))
    ]


def load_prompt(prompt_file: str) -> str:
    with open(prompt_file, "r", encoding="utf-8") as f:
        return f.read().strip()


def extract_answer(output_text: str) -> str:
    """
    Extract the first valid digit answer (1-6) from model output.
    """
    text = output_text.strip()
    if not text:
        return ""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first_line = lines[0] if lines else text

    # Case 1: first line is exactly one valid digit
    if re.fullmatch(r"[1-6]", first_line):
        return first_line

    # Case 2: first standalone valid digit in first line
    m = re.search(r"\b([1-6])\b", first_line)
    if m:
        return m.group(1)

    # Case 3: first valid digit anywhere in the text
    m = re.search(r"([1-6])", text)
    if m:
        return m.group(1)

    return ""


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
        "--output_csv",
        type=str,
        default="answers.csv",
        help="Path to save output CSV"
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Hugging Face model id"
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

    processor = AutoProcessor.from_pretrained(
        args.model_id,
        min_pixels=256 * 28 * 28,
        max_pixels=1024 * 28 * 28,
        use_fast=False
    )

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        device_map="auto"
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
                #do_sample=False
                do_sample=True,      
                temperature=0.7,     
                top_p=0.9            
            )
            

        generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]

        output_text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0].strip()

        answer = extract_answer(output_text)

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