import argparse
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

from .challenge import page_catalog, read_jsonl, validate
from .paths import DATA_DIR, ROOT, RUNS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", nargs="?", type=Path, default=RUNS_DIR / "test.jsonl"
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--history", action="store_true", help="Мои попытки")
    actions.add_argument(
        "--check", action="store_true", help="Проверить локально без отправки"
    )
    args = parser.parse_args()
    payload = {}

    if not args.history:
        try:
            predictions = list(read_jsonl(args.file))
            validate(
                list(read_jsonl(DATA_DIR / "test.jsonl")),
                predictions,
                page_catalog(),
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if args.check:
            print(f"Формат проверен. Вопросов: {len(predictions)}.")
            return
        payload["predictions"] = predictions

    load_dotenv(ROOT / ".env")
    url = os.getenv("CHALLENGE_URL", "http://127.0.0.1:8000").rstrip("/")
    key = os.getenv("CHALLENGE_KEY")

    if not key:
        parser.error("Укажите CHALLENGE_KEY в .env")

    payload["full_name"] = os.getenv("STUDENT_FULL_NAME") or input("ФИО: ")
    payload["group"] = os.getenv("STUDENT_GROUP") or input("Группа: ")
    endpoint = "/history" if args.history else "/submit"

    try:
        response = httpx.post(
            url + endpoint,
            json=payload,
            headers={"Authorization": f"Bearer {key}"},
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()
    except httpx.HTTPStatusError as error:
        try:
            detail = error.response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = None
        if not isinstance(detail, str):
            detail = "Проверьте ФИО, группу и формат файла."
        parser.exit(
            1, f"Ошибка сервера HTTP {error.response.status_code}. {detail}\n"
        )
    except (httpx.RequestError, httpx.InvalidURL, ValueError):
        parser.exit(
            1,
            "Сервер недоступен или вернул неверный ответ.\n",
        )

    if args.history:
        if not result:
            print("Принятых попыток пока нет.")
        attempts = result
    else:
        print(
            "Эта выдача уже сдана."
            if result["repeated"]
            else "Решение принято."
        )
        attempts = [result]

    for row in attempts:
        print(
            f"#{row['id']} "
            f"{row['submitted_at']} "
            f"Recall@5 {row['recall@5']:.4f} "
            f"nDCG@5 {row['ndcg@5']:.4f} "
            f"MRR@5 {row['mrr@5']:.4f} "
            f"AllEvidence@5 {row['all_evidence@5']:.4f}"
        )

    print("Рейтинг", url + "/")


if __name__ == "__main__":
    main()
