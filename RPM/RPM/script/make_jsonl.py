import re
import json
import argparse
from pathlib import Path


def parse_answer_key(answer_key_path: str):
    """
    Supports lines like:
      L1_Q1.png A
      L1_Q1.png,A
      L1_Q1.png: A
      L1_Q1.png\tA
    """
    pairs = []

    with open(answer_key_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip().replace("\ufeff", "")
            if not line:
                continue

            match = re.match(
                r"^(.+?\.(?:png|jpg|jpeg|bmp|webp))\s*[,:\t ]\s*([A-Za-z0-9]+)\s*$",
                line,
                re.IGNORECASE
            )
            if not match:
                raise ValueError(f"Cannot parse line in answer key: {line}")

            filename = match.group(1).strip()
            answer = match.group(2).strip()
            pairs.append((filename, answer))

    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--answer_key", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    pairs = parse_answer_key(args.answer_key)

    samples = []
    missing = []

    for filename, answer in pairs:
        image_path = image_dir / filename
        if not image_path.exists():
            missing.append(str(image_path))
            continue

        samples.append({
            "image": str(image_path.resolve()),
            "answer": str(answer)
        })

    if not samples:
        raise ValueError("No valid samples found.")

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"Saved {len(samples)} samples to {out_path}")

    if missing:
        print("\nMissing images:")
        for x in missing:
            print(x)


if __name__ == "__main__":
    main()