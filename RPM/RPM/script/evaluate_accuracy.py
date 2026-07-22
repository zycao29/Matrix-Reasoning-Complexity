import argparse
import csv
from pathlib import Path


def normalize_answer(answer: str) -> str:
    return answer.strip().upper()


def extract_level(image_name: str) -> str:
    stem = Path(image_name).stem
    if "_" in stem:
        return stem.split("_", 1)[0]
    return "UNKNOWN"


def load_answer_key(answer_key_path: Path) -> dict[str, str]:
    answers = {}
    with answer_key_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Invalid answer key line: {line!r}")
            image_name, answer = parts[0], normalize_answer(parts[1])
            answers[image_name] = answer
    return answers


def load_predictions(pred_csv_path: Path) -> dict[str, str]:
    predictions = {}
    with pred_csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required_columns = {"image_name", "answer"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Prediction CSV must contain columns: image_name, answer"
            )

        for row in reader:
            image_name = (row.get("image_name") or "").strip()
            answer = normalize_answer(row.get("answer") or "")
            if image_name:
                predictions[image_name] = answer

    return predictions


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_pred_csv = script_dir.parent / "out" / "answers_openai_gpt_5_mini.csv"
    default_answer_key = script_dir.parent / "rpm_gemini_2" / "answer_key.text"

    parser = argparse.ArgumentParser(
        description="Compare RPM predictions with answer_key.text and report accuracy."
    )
    parser.add_argument(
        "--pred_csv",
        "--pred-csv",
        dest="pred_csv",
        type=str,
        default=str(default_pred_csv),
        help="Path to the predictions CSV with image_name,answer columns.",
    )
    parser.add_argument(
        "--answer_key",
        "--answer-key",
        dest="answer_key",
        type=str,
        default=str(default_answer_key),
        help="Path to answer_key.text.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    pred_csv_path = Path(args.pred_csv).expanduser().resolve()
    answer_key_path = Path(args.answer_key).expanduser().resolve()

    if not pred_csv_path.exists():
        raise FileNotFoundError(f"Prediction CSV not found: {pred_csv_path}")
    if not answer_key_path.exists():
        raise FileNotFoundError(f"Answer key not found: {answer_key_path}")

    predictions = load_predictions(pred_csv_path)
    gold_answers = load_answer_key(answer_key_path)

    total = len(gold_answers)
    correct = 0
    wrong = 0
    missing = 0
    level_stats = {}
    per_problem_rows = []

    for image_name, gold_answer in gold_answers.items():
        predicted_answer = predictions.get(image_name, "")
        level = extract_level(image_name)
        if level not in level_stats:
            level_stats[level] = {"total": 0, "correct": 0, "wrong": 0, "missing": 0}

        level_stats[level]["total"] += 1

        if not predicted_answer:
            missing += 1
            level_stats[level]["missing"] += 1
            per_problem_rows.append(
                (image_name, level, gold_answer, predicted_answer, "MISSING")
            )
            continue
        if predicted_answer == gold_answer:
            correct += 1
            level_stats[level]["correct"] += 1
            per_problem_rows.append(
                (image_name, level, gold_answer, predicted_answer, "CORRECT")
            )
        else:
            wrong += 1
            level_stats[level]["wrong"] += 1
            per_problem_rows.append(
                (image_name, level, gold_answer, predicted_answer, "WRONG")
            )

    accuracy = correct / total if total else 0.0

    print(f"Prediction CSV: {pred_csv_path}")
    print(f"Answer key: {answer_key_path}")
    print(f"Total questions: {total}")
    print(f"Correct: {correct}")
    print(f"Wrong: {wrong}")
    print(f"Missing predictions: {missing}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Accuracy (%): {accuracy * 100:.2f}%")

    print("\nPer-level accuracy:")
    for level in sorted(level_stats):
        stats = level_stats[level]
        level_accuracy = stats["correct"] / stats["total"] if stats["total"] else 0.0
        print(
            f"{level}: correct={stats['correct']}, wrong={stats['wrong']}, "
            f"missing={stats['missing']}, total={stats['total']}, "
            f"accuracy={level_accuracy:.4f} ({level_accuracy * 100:.2f}%)"
        )

    print("\nPer-problem results:")
    for image_name, level, gold_answer, predicted_answer, status in per_problem_rows:
        shown_prediction = predicted_answer if predicted_answer else "-"
        print(
            f"{image_name} [{level}] "
            f"gold={gold_answer} pred={shown_prediction} status={status}"
        )


if __name__ == "__main__":
    main()
