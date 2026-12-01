"""Validation and saving utilities for NLP Lab 4 RAG experiment results.

Students generate experiment_results themselves; this module checks only
structural requirements, not factual correctness of generated answers.
"""

import json
from collections import Counter
from pathlib import Path

METHODS = ("no_rag", "dense_e5", "hybrid_rrf")
CATEGORIES = ("exact", "semantic", "multi_evidence", "unanswerable", "partially_answerable")


def validate_results(data, variant, valid_chunk_ids=None):
    """Validate final results against an individual variant.

    Args:
        data: Final experiment_results dictionary (including manual scores).
        variant: Loaded variant_VXXX.json dictionary.
        valid_chunk_ids: Optional iterable of IDs from the student's `chunks`.
            If omitted, only ID format/nonemptiness/uniqueness is checked.

    Raises:
        ValueError: Detailed list of validation failures.
    Returns:
        True on success.
    """
    errors = []
    if not isinstance(data, dict) or not isinstance(variant, dict):
        raise ValueError("data и variant должны быть словарями.")
    variant_id = variant.get("variant_id")
    if not isinstance(variant_id, str) or not variant_id.strip():
        errors.append("variant.variant_id: требуется непустая строка")
    if data.get("variant_id") != variant_id:
        errors.append("variant_id: не совпадает с индивидуальным вариантом")

    expected = variant.get("questions")
    actual = data.get("questions")
    if not isinstance(expected, list) or len(expected) != 10:
        errors.append("variant.questions: требуется ровно 10 вопросов")
        expected = []
    if not isinstance(actual, list) or len(actual) != 10:
        errors.append("questions: требуется ровно 10 вопросов")
        actual = []

    expected_ids = [q.get("question_id") for q in expected if isinstance(q, dict)]
    if len(expected_ids) != 10 or any(not isinstance(x, str) or not x for x in expected_ids) or len(set(expected_ids)) != 10:
        errors.append("variant.questions: некорректные или повторяющиеся question_id")
    if len(expected) == 10:
        counts = Counter(q.get("category") for q in expected if isinstance(q, dict))
        if any(counts[c] != 2 for c in CATEGORIES) or sum(counts.values()) != 10:
            errors.append("variant.questions: должно быть по два вопроса каждой категории")

    if len(actual) == 10 and len(expected) == 10:
        actual_ids = [q.get("question_id") for q in actual if isinstance(q, dict)]
        if len(actual_ids) != 10 or len(set(actual_ids)) != 10 or set(actual_ids) != set(expected_ids):
            errors.append("questions: идентификаторы вопросов не совпадают с вариантом или повторяются")
        expected_by_id = {q["question_id"]: q for q in expected if isinstance(q, dict) and isinstance(q.get("question_id"), str)}
        chunk_set = set(valid_chunk_ids) if valid_chunk_ids is not None else None
        for i, q in enumerate(actual, 1):
            loc = f"questions[{i}]"
            if not isinstance(q, dict):
                errors.append(f"{loc}: требуется объект")
                continue
            original = expected_by_id.get(q.get("question_id"))
            if original is None:
                errors.append(f"{loc}.question_id: неизвестный идентификатор")
            else:
                for field in ("category", "question"):
                    if q.get(field) != original.get(field):
                        errors.append(f"{loc}.{field}: не совпадает с вариантом")
            results = q.get("results")
            if not isinstance(results, dict) or set(results) != set(METHODS):
                errors.append(f"{loc}.results: требуются ровно методы {', '.join(METHODS)}")
                continue
            for method in METHODS:
                result = results[method]
                p = f"{loc}.results.{method}"
                if not isinstance(result, dict):
                    errors.append(f"{p}: требуется объект")
                    continue
                required = {"retrieved_chunk_ids", "answer", "correctness_score", "explanation"}
                if not required.issubset(result):
                    errors.append(f"{p}: отсутствуют поля {sorted(required - set(result))}")
                ids = result.get("retrieved_chunk_ids")
                if not isinstance(ids, list):
                    errors.append(f"{p}.retrieved_chunk_ids: требуется список")
                else:
                    required_len = 0 if method == "no_rag" else 5
                    if len(ids) != required_len:
                        errors.append(f"{p}.retrieved_chunk_ids: требуется {required_len} элементов")
                    if any(not isinstance(x, str) or not x.strip() for x in ids):
                        errors.append(f"{p}.retrieved_chunk_ids: все ID должны быть непустыми строками")
                    if len(set(x for x in ids if isinstance(x, str))) != len(ids):
                        errors.append(f"{p}.retrieved_chunk_ids: повторяющиеся ID")
                    if chunk_set is not None and any(x not in chunk_set for x in ids if isinstance(x, str)):
                        errors.append(f"{p}.retrieved_chunk_ids: есть ID, отсутствующие в chunks")
                if not isinstance(result.get("answer"), str) or not result["answer"].strip():
                    errors.append(f"{p}.answer: требуется непустая строка")
                score = result.get("correctness_score")
                if type(score) is not int or score not in (0, 1, 2):
                    errors.append(f"{p}.correctness_score: требуется целое число 0, 1 или 2")
                if not isinstance(result.get("explanation"), str) or not result["explanation"].strip():
                    errors.append(f"{p}.explanation: требуется непустая строка")

    if errors:
        raise ValueError("Ошибки проверки results.json:\n- " + "\n- ".join(errors))
    return True


def save_results(data, variant, filename="results.json", valid_chunk_ids=None):
    """Validate and save the final results as UTF-8 JSON."""
    validate_results(data, variant, valid_chunk_ids=valid_chunk_ids)
    path = Path(filename)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return str(path)
