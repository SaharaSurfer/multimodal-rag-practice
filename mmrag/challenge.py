import json
from pathlib import Path

from .paths import DATA_DIR


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{i}: invalid JSON") from exc
            if type(row) is not dict:
                raise ValueError(f"{path}:{i}: expected a JSON object")
            yield row


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=file)


def page_catalog(path=DATA_DIR / "pages.jsonl"):
    catalog = {}
    for page in read_jsonl(path):
        pages = catalog.setdefault(page["doc_id"], set())
        if page["page_id"] in pages:
            raise ValueError(
                f"Duplicate page {page['doc_id']}/{page['page_id']}"
            )
        pages.add(page["page_id"])
    return catalog


def validate(questions, predictions, catalog):
    expected = {q["question_id"]: q["doc_id"] for q in questions}

    if not expected or len(expected) != len(questions):
        raise ValueError("Empty question set or duplicate question_id")

    result = {}

    for row in predictions:
        if set(row) != {"question_id", "page_ids"}:
            raise ValueError("Expected fields question_id and page_ids")

        key, ids = row["question_id"], row["page_ids"]

        if not isinstance(key, str) or key not in expected or key in result:
            raise ValueError(f"Unknown or repeated question_id: {key}")

        allowed = catalog[expected[key]]
        k = min(5, len(allowed))

        if (
            not isinstance(ids, list)
            or len(ids) != k
            or any(type(i) is not int for i in ids)
            or len(set(ids)) != k
            or not set(ids) <= allowed
        ):
            raise ValueError(
                f"{key}: need {k} distinct integer page_ids "
                f"from {expected[key]}"
            )

        result[key] = ids

    if missing := expected.keys() - result.keys():
        raise ValueError(f"No predictions for {sorted(missing)}")

    return result
