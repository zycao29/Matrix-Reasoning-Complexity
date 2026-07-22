import argparse
import base64
import csv
import json
import mimetypes
import os
import re
import sys
from pathlib import Path
from urllib import error, request


PROMPT = """You will be given a series of Raven’s Progressive Matrices (RPM) problems. 
Raven’s Progressive Matrices is a standard nonverbal reasoning task used to measure abstract reasoning and pattern recognition. In each problem, a matrix of visual figures contains one missing cell. The goal is to infer the underlying rules or patterns, then choose the single best option from the candidate figures to complete the matrix.

For each RPM problem:

Carefully examine the figures in the matrix.
Identify the visual patterns or rules governing the changes across rows and columns.
Compare the candidate options.
Select the one option that best completes the missing cell.

Output format:
Answer: [option]

Requirements:
Choose only one final answer.
Do not provide multiple possible answers.
Base your choice only on the visual information in the matrix and options."""

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DEFAULT_API_URL = "https://api.openai.com/v1/responses"
SCRIPT_VERSION = "2026-04-06-rpm-openai-v10"
def natural_sort_key(value: str):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


def resolve_default_image_path() -> Path:
    script_dir = Path(__file__).resolve().parent
    return script_dir.parent / "rpm_gemini_2"


def load_image_paths(image_path: Path) -> list[Path]:
    if not image_path.exists():
        raise FileNotFoundError(f"Image path not found: {image_path}")

    if image_path.is_file():
        if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image file: {image_path}")
        return [image_path]

    image_paths = sorted(
        [
            child
            for child in image_path.iterdir()
            if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS
        ],
        key=lambda path: natural_sort_key(path.name),
    )

    if not image_paths:
        raise ValueError(f"No supported image files found in {image_path}")

    return image_paths


def encode_image_as_data_url(image_path: Path) -> str:
    mime_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def use_structured_mode(model: str) -> bool:
    return model.lower().startswith("gpt-5.4")


def get_answer_options(choice_type: str) -> list[str]:
    if choice_type == "digit":
        return ["1", "2", "3", "4", "5", "6"]
    if choice_type == "letter":
        return ["A", "B", "C", "D", "E", "F"]
    raise ValueError(f"Unsupported choice_type: {choice_type}")


def build_response_format(answer_options: list[str]) -> dict:
    return {
        "type": "json_schema",
        "name": "rpm_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "enum": answer_options,
                }
            },
            "required": ["answer"],
            "additionalProperties": False,
        },
    }


def build_prompt(choice_type: str, answer_options: list[str]) -> str:
    if choice_type == "digit":
        option_text = "The answer options are labeled with digits 1 through 6."
        output_text = "Output format:\nAnswer: [digit from 1 to 6]"
    else:
        option_text = "The answer options are labeled with letters A through F."
        output_text = "Output format:\nAnswer: [letter from A to F]"

    return f"{PROMPT}\n\n{option_text}\n\n{output_text}"


def build_payload(
    model: str,
    data_url: str,
    max_output_tokens: int,
    reasoning_effort: str,
    choice_type: str,
) -> dict:
    answer_options = get_answer_options(choice_type)
    prompt_text = build_prompt(choice_type, answer_options)

    if not use_structured_mode(model):
        payload = {
            "model": model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt_text},
                        {
                            "type": "input_image",
                            "image_url": data_url,
                        },
                    ],
                }
            ],
            "max_output_tokens": max_output_tokens,
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        return payload

    payload = {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            f"{prompt_text}\n\n"
                            "Return a JSON object with exactly one field named "
                            f'"answer", and set it to exactly one value from: '
                            f"{', '.join(answer_options)}."
                        ),
                    },
                    {
                        "type": "input_image",
                        "image_url": data_url,
                    },
                ],
            }
        ],
        "max_output_tokens": max_output_tokens,
        "text": {
            "format": build_response_format(answer_options),
            "verbosity": "low",
        },
    }
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}
    return payload


def call_openai(api_key: str, api_url: str, payload: dict, timeout: int) -> dict:
    req = request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"OpenAI API request failed with status {exc.code}: {error_body}"
        ) from exc
    except error.URLError as exc:
        raise RuntimeError(f"Failed to reach the OpenAI API: {exc}") from exc


def run_request_for_model_family(
    api_key: str,
    api_url: str,
    payload: dict,
    timeout: int,
    structured_mode: bool,
) -> dict:
    return call_openai(
        api_key=api_key,
        api_url=api_url,
        payload=payload,
        timeout=timeout,
    )


def extract_output_text(response_json: dict) -> str:
    output_text = response_json.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    text_chunks = []
    for output_item in response_json.get("output", []):
        for content_item in output_item.get("content", []):
            if content_item.get("type") == "output_text":
                text_value = content_item.get("text", "")
                if text_value:
                    text_chunks.append(text_value)

    return "\n".join(text_chunks).strip()


def extract_answer(output_text: str, answer_options: list[str]) -> str:
    if not output_text:
        return ""

    try:
        parsed = json.loads(output_text)
        answer = str(parsed.get("answer", "")).strip().upper()
        if answer in answer_options:
            return answer
    except json.JSONDecodeError:
        pass

    match = re.search(r"(?im)^answer:\s*([A-Za-z0-9]+)\s*$", output_text.strip())
    if not match:
        match = re.search(r"(?i)answer:\s*([A-Za-z0-9]+)", output_text)
    if match:
        answer = match.group(1).upper()
        if answer in answer_options:
            return answer
        return answer

    first_line = output_text.strip().splitlines()[0].strip()
    if re.fullmatch(r"[A-Za-z0-9]+", first_line):
        normalized = first_line.upper()
        if normalized in answer_options:
            return normalized
        return normalized

    digit_pattern = "|".join(re.escape(option) for option in answer_options)
    match = re.search(rf"\b({digit_pattern})\b", output_text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()

    return ""


def response_diagnostics(response_json: dict) -> str:
    status = response_json.get("status")
    incomplete_details = response_json.get("incomplete_details")
    error_details = response_json.get("error")
    usage = response_json.get("usage") or {}
    output_tokens = usage.get("output_tokens")
    reasoning_tokens = (usage.get("output_tokens_details") or {}).get("reasoning_tokens")

    parts = [f"status={status!r}"]
    if incomplete_details:
        parts.append(f"incomplete_details={incomplete_details!r}")
    if error_details:
        parts.append(f"error={error_details!r}")
    if output_tokens is not None:
        parts.append(f"output_tokens={output_tokens}")
    if reasoning_tokens is not None:
        parts.append(f"reasoning_tokens={reasoning_tokens}")

    output_items = response_json.get("output", [])
    if output_items:
        item_summaries = []
        for item in output_items:
            item_summaries.append(
                f"{item.get('type')}:{item.get('status', 'n/a')}"
            )
        parts.append(f"output_items={item_summaries}")

    return ", ".join(parts)


def default_output_csv(model: str) -> Path:
    safe_model = re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_").lower()
    script_dir = Path(__file__).resolve().parent
    return script_dir.parent / "out" / f"answers_openai_{safe_model}.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Solve RPM images with the OpenAI Responses API."
    )
    parser.add_argument(
        "--image_path",
        "--image-path",
        "--data_dir",
        dest="image_path",
        type=str,
        default=str(resolve_default_image_path()),
        help="Path to an RPM image or a directory of RPM images.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5-mini",
        help="OpenAI model name. Defaults to gpt-5-mini.",
    )
    parser.add_argument(
        "--output_csv",
        "--output-csv",
        dest="output_csv",
        type=str,
        default=None,
        help="CSV path for results. Defaults to rpm/out/answers_openai_<model>.csv.",
    )
    parser.add_argument(
        "--max_output_tokens",
        "--max-output-tokens",
        dest="max_output_tokens",
        type=int,
        default=2000,
        help="Maximum number of output tokens returned by the API.",
    )
    parser.add_argument(
        "--detail",
        type=str,
        choices=["none", "low", "medium", "high", "xhigh","minimal"],
        default="minimal",
        help="Reasoning effort passed to the OpenAI API. Defaults to low.",
    )
    parser.add_argument(
        "--choice_type",
        "--choice-type",
        dest="choice_type",
        type=str,
        choices=["digit", "letter"],
        default="digit",
        help="Whether the answer options are 1-6 or A-F.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Request timeout in seconds.",
    )
    parser.add_argument(
        "--api_url",
        "--api-url",
        dest="api_url",
        type=str,
        default=DEFAULT_API_URL,
        help="OpenAI Responses API URL.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    image_path = Path(args.image_path).expanduser().resolve()
    image_paths = load_image_paths(image_path)
    output_csv = (
        Path(args.output_csv).expanduser().resolve()
        if args.output_csv
        else default_output_csv(args.model)
    )

    print(f"Model: {args.model}")
    print(f"Script version: {SCRIPT_VERSION}")
    structured_mode = use_structured_mode(args.model)
    print(
        "Mode: "
        + ("structured (gpt-5.4 path)" if structured_mode else "original legacy (gpt-5-mini path)")
    )
    print(f"Image path: {image_path}")
    print(f"Found {len(image_paths)} image(s)")
    print(f"Output CSV: {output_csv}")
    print(f"Reasoning effort: {args.detail}")
    print(f"Choice type: {args.choice_type}")

    answer_options = get_answer_options(args.choice_type)

    results = []

    for idx, current_image in enumerate(image_paths, start=1):
        print(f"[{idx}/{len(image_paths)}] Processing {current_image.name}")

        current_max_output_tokens = args.max_output_tokens
        payload = build_payload(
            model=args.model,
            data_url=encode_image_as_data_url(current_image),
            max_output_tokens=current_max_output_tokens,
            reasoning_effort=args.detail,
            choice_type=args.choice_type,
        )
        response_json = run_request_for_model_family(
            api_key=api_key,
            api_url=args.api_url,
            payload=payload,
            timeout=args.timeout,
            structured_mode=structured_mode,
        )

        output_text = extract_output_text(response_json)
        answer = extract_answer(output_text, answer_options)
        print(f"  raw output: {repr(output_text)}")
        print(f"  parsed answer: {answer}")
        if answer not in answer_options:
            print(f"  diagnostics: {response_diagnostics(response_json)}")

        results.append({"image_name": current_image.name, "answer": answer})

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_name", "answer"])
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved results to: {output_csv}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
