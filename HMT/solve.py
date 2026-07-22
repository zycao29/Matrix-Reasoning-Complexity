# solve_online_gpt.py



import os, base64, json, re
from pathlib import Path
from openai import OpenAI  # type: ignore # pip install openai

MODEL = "gpt-4o-mini"  

client = OpenAI()

def encode_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def ask_gpt_image(question_image: str) -> str:
    b64 = encode_image_b64(question_image)
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text",
                 "text": ("You are solving a Raven/HMT-style matrix puzzle. "
                          "Look at the image and choose the single correct option "
                          "from A–F that completes the 3×3 matrix. "
                          "Answer with ONE LETTER only (A–F), no explanation.")},
                {"type": "image_url",
                 "image_url": {
                     "url": f"data:image/png;base64,{b64}",
                     "detail": "low" 
                 }},
            ],
        }],
        temperature=0.0,
    )
    text = resp.choices[0].message.content.strip()
    m = re.search(r"\b([A-F])\b", text, re.I)
    return m.group(1).upper() if m else text  

def evaluate_once(png_path: str, key_json: str):
    meta = json.loads(Path(key_json).read_text())
    gold = meta["correct_label"]
    pred = ask_gpt_image(png_path)
    print(f"GPT predicted: {pred} | Gold: {gold} | Correct? {pred == gold}")

if __name__ == "__main__":
    png = "./out/hmt_puzzle_icon.png"
    key = "./out/hmt_puzzle_icon_key.json"
    evaluate_once(png, key)
