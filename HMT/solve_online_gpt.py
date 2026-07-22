# solve_online_gpt.py
# -*- coding: utf-8 -*-


import os
import re
import json
import base64
import argparse
from pathlib import Path
from typing import List
from openai import OpenAI  # type: ignore # pip install --upgrade openai

def encode_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def detect_allowed_labels_from_key(key_json: dict) -> List[str]:
    opts = key_json.get("options", {})
    if isinstance(opts, dict) and opts:
        labels = [k for k in opts.keys() if isinstance(k, str) and len(k) == 1 and k.isalpha()]
        labels = sorted({s.upper() for s in labels})
        if labels:
            return labels
    
    return list("ABCDEF")

def ask_gpt_image(question_image: str, allowed: List[str], model: str, client: OpenAI) -> str:
    b64 = encode_image_b64(question_image)
    letters_span = f"{allowed[0]}–{allowed[-1]}" if len(allowed) > 1 else allowed[0]
    instruction = (
        "You are solving a Raven/HMT-style matrix puzzle. "
        f"Look at the image and choose the single correct option from {letters_span}. "
        f"IMPORTANT: Answer with ONE LETTER ONLY ({', '.join(allowed)}). No explanation."
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=8,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "low"}},
            ],
        }],
    )
    text = (resp.choices[0].message.content or "").strip()


    pattern = r"\b(" + "|".join(re.escape(a) for a in allowed) + r")\b"
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return m.group(1).upper() if m else text  

def evaluate_once(png_path: str, key_json_path: str, model: str, api_key: str | None):
    meta = json.loads(Path(key_json_path).read_text(encoding="utf-8"))
    allowed = detect_allowed_labels_from_key(meta)
    gold = meta.get("correct_label")

    client = OpenAI(api_key=api_key) if api_key else OpenAI()
    pred = ask_gpt_image(png_path, allowed, model, client)

    print("=== GPT Solve Result ===")
    print(f"Model:   {model}")
    print(f"Image:   {png_path}")
    print(f"Key:     {key_json_path}")
    print(f"Allowed: {allowed}")
    print(f"Pred:    {pred}")
    print(f"Gold:    {gold}")
    if isinstance(pred, str) and len(pred) == 1 and gold:
        print(f"Correct?: {pred == gold}")
    else:
        print("Correct?: N/A (prediction not a single valid label or gold missing)")

def parse_args():
    ap = argparse.ArgumentParser(description="Use GPT (vision) to solve a Raven/HMT puzzle.")
    ap.add_argument("--image", "-i", required=True, help="Path to puzzle image (PNG/JPG).")
    ap.add_argument("--key",   "-k", required=True, help="Path to *_key.json.")
    ap.add_argument("--model", "-m", default=os.getenv("MODEL", "gpt-4o-mini"),
                    help="Vision-capable OpenAI model, e.g., gpt-4o-mini.")
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"),
                    help="OpenAI API key. If omitted, read from OPENAI_API_KEY env var.")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    if not args.api_key and not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Please set OPENAI_API_KEY or pass --api-key.")
    evaluate_once(args.image, args.key, args.model, args.api_key)
