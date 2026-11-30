#!/usr/bin/env python3
"""Grade final numeric answers on all 100 official tinyGSM8k test questions."""
import re


def final_boxed(text):
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not matches:
        return text
    match = matches[-1]
    depth = 1
    for position in range(match.end(), len(text)):
        if position and text[position - 1] == "\\":
            continue
        depth += (text[position] == "{") - (text[position] == "}")
        if depth == 0:
            return text[match.start():position + 1]
    return ""


def grade_response(text, answer):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    result = {"correct": False, "prediction": None, "parsed_prediction": [],
              "no_final_answer": True, "unextracted": True, "grading_error": None}
    if "</think>" not in text:
        return result
    final = text.rsplit("</think>", 1)[1]
    final = re.sub(r"<\|(?:im_end|endoftext|eot_id|end_of_text)\|>|</s>", "", final).strip()
    result["no_final_answer"] = not bool(final)
    if not final:
        return result
    try:
        gold = parse("$" + str(answer) + "$", extraction_config=[LatexExtractionConfig()],
                     fallback_mode="no_fallback")
        if not gold:
            raise ValueError("Reference answer extraction failed")
        parsed = parse(final_boxed(final),
                       extraction_config=[LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()],
                       fallback_mode="no_fallback")
        result["parsed_prediction"] = [str(value) for value in parsed]
        result["prediction"] = str(parsed[0]) if parsed else None
        result["unextracted"] = not bool(parsed)
        result["correct"] = bool(verify(gold, parsed)) if parsed else False
    except Exception as error:
        result["grading_error"] = f"{type(error).__name__}: {error}"
    return result
