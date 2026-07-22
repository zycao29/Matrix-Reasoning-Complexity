import os, re, base64, mimetypes, argparse, time, csv, sys
from pathlib import Path
from typing import List, Tuple, Dict

from openai import OpenAI  # pip install openai>=1.0.0


PROMPT = """You are solving a Hagen Matrices Test (HMT) problem.

You will be given:
1) The question image (a 3×3 matrix with the bottom-right cell missing).
2) Six answer option images labeled 1 to 6.

Your task:
Choose the single correct option (1–6) that best completes the matrix.

STRICT OUTPUT FORMAT (IMPORTANT):
- You MAY write brief reasoning above.
- The LAST LINE must be EXACTLY one character: 1 or 2 or 3 or 4 or 5 or 6.
- Do NOT write words like "Option", "Answer", bullets, markdown, or punctuation on the last line.
"""


def img_to_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def extract_strict_digit(text: str) -> Tuple[str, str]:
    """
    Returns (answer_digit, reasoning_text)

    - answer_digit must be EXACTLY one of '1'..'6' on the last non-empty line
    - otherwise raises ValueError
    """
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        raise ValueError("Empty model output")

    last_line = lines[-1]
    if not re.fullmatch(r"[1-6]", last_line):
        raise ValueError(f"Invalid answer format. Last line='{last_line}'")

    reasoning = "\n".join(lines[:-1]) if len(lines) > 1 else ""
    return last_line, reasoning


def call_gpt_multi_images(
    client: OpenAI,
    model: str,
    question_img_url: str,
    option_img_urls: List[str],
    timeout_s: int = 60,
) -> Tuple[str, str]:
    """
    Returns (answer_digit, reasoning_text)
    answer_digit is STRICTLY '1'..'6', otherwise raises.
    """
    content = [{"type": "text", "text": PROMPT}]

    content.append({"type": "text", "text": "Question image:"})
    content.append({"type": "image_url", "image_url": {"url": question_img_url}})

    for i, u in enumerate(option_img_urls, 1):
        content.append({"type": "text", "text": f"Option {i}:"})
        content.append({"type": "image_url", "image_url": {"url": u}})

    resp = client.chat.completions.create(
        model=model,
        max_tokens=220,
        temperature=0,  # 强烈建议：减少格式违规
        messages=[{"role": "user", "content": content}],
        timeout=timeout_s,
    )

    raw = (resp.choices[0].message.content or "").strip()
    return extract_strict_digit(raw)


def find_question_option_pairs(folder: Path) -> List[Tuple[Path, List[Path]]]:
    """
    Strict filename rules:
      Question:  <ID>r.(png|jpg|jpeg), name must NOT contain '_Sol_'
      Options:   <ID>_Sol_1r .. <ID>_Sol_6r (all must exist)
    """
    files = [p for p in folder.iterdir() if p.is_file()]
    name2path: Dict[str, Path] = {p.name: p for p in files}

    q_pattern = re.compile(r"^(?P<id>.+)r\.(png|jpg|jpeg)$", re.IGNORECASE)

    questions: List[Path] = []
    for p in files:
        if "_Sol_" in p.name:
            continue
        if q_pattern.match(p.name):
            questions.append(p)

    questions.sort(key=lambda p: p.name.lower())

    pairs: List[Tuple[Path, List[Path]]] = []
    for q in questions:
        m = q_pattern.match(q.name)
        if not m:
            continue
        pid = m.group("id")

        opts: List[Path] = []
        ok = True
        for k in range(1, 7):
            candidates = [
                f"{pid}_Sol_{k}r.png",
                f"{pid}_Sol_{k}r.jpg",
                f"{pid}_Sol_{k}r.jpeg",
            ]
            found = None
            for cand in candidates:
                if cand in name2path:
                    found = name2path[cand]
                    break
            if found is None:
                ok = False
                break
            opts.append(found)

        if ok:
            pairs.append((q, opts))

    return pairs


def main():
    ap = argparse.ArgumentParser(
        description="Batch solve HMT: <ID>r.* with options <ID>_Sol_1r..6r.* ; output digit 1–6 only."
    )
    ap.add_argument("folder", help="Path to the folder containing HMT images.")
    ap.add_argument("--model", default=os.getenv("MODEL", "gpt-4o-mini"))
    ap.add_argument("--pause", type=float, default=1.0, help="Seconds to sleep between requests.")
    ap.add_argument("--csv", default="hmt_answers.csv", help="Output CSV filename.")
    ap.add_argument("--retries", type=int, default=1, help="Retries if output format is invalid.")
    args = ap.parse_args()

    folder = Path(args.folder).expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        print(f"[ERROR] Folder not found: {folder}", file=sys.stderr)
        sys.exit(1)

    pairs = find_question_option_pairs(folder)
    if not pairs:
        print("[ERROR] No valid (question + 6 options) pairs found.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI()
    rows = []

    for i, (q_path, opt_paths) in enumerate(pairs, 1):
        q_url = img_to_data_url(q_path)
        opt_urls = [img_to_data_url(p) for p in opt_paths]

        ans = None
        last_err = None

        for attempt in range(args.retries + 1):
            try:
                ans, _reasoning = call_gpt_multi_images(
                    client, args.model, q_url, opt_urls
                )
                break
            except Exception as e:
                last_err = e
                print(
                    f"[WARN] {q_path.name} attempt {attempt+1}/{args.retries+1}: {e}",
                    file=sys.stderr,
                )
                time.sleep(max(1.0, args.pause))

        if ans is None:
            raise RuntimeError(
                f"Failed to get valid digit 1–6 for {q_path.name}. Last error: {last_err}"
            )

        print(f"\n{'='*60}")
        print(f"[{i}/{len(pairs)}] {q_path.name}")
        print(f"{'='*60}")
        print(f"Answer: {ans}")

        rows.append([q_path.name, ans])
        time.sleep(args.pause)

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "answer"])
        writer.writerows(rows)

    print(f"\n[OK] Saved answers to {args.csv}")


if __name__ == "__main__":
    main()
