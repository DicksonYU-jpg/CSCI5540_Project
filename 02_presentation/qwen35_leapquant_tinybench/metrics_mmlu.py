#!/usr/bin/env python3
"""Grade final A-D answers on the 100 official tinyMMLU test questions."""
import re


def grade_response(text, answer):
    result = {"correct": False, "prediction": None, "prediction_letter": None,
              "no_final_answer": True, "unextracted": True, "extraction": None}
    if "</think>" not in text:
        return result
    final = text.rsplit("</think>", 1)[1]
    final = re.sub(r"<\|(?:im_end|endoftext|eot_id|end_of_text)\|>|</s>", "", final).strip()
    result["no_final_answer"] = not bool(final)
    if not final:
        return result
    boxes = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", final))
    letter = None
    if boxes:
        match, depth = boxes[-1], 1
        for position in range(match.end(), len(final)):
            if position and final[position - 1] == "\\":
                continue
            depth += (final[position] == "{") - (final[position] == "}")
            if depth == 0:
                content = final[match.end():position].strip()
                content = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\s*\{\s*([A-D])\s*\}", r"\1", content)
                choice = re.fullmatch(r"\s*\(?([A-D])\)?[.)]?\s*", content)
                if choice:
                    letter, result["extraction"] = choice.group(1), "last_boxed"
                break
    else:
        strategies = (
            ("json_answer", r'"answer"\s*:\s*"([A-D])"'),
            ("answer_label", r"(?:final\s+answer|answer|correct\s+(?:answer|option|choice)|choice)\s*(?:is|:|=)\s*\*{0,2}\(?([A-D])\b"),
            ("standalone_choice", r"^\s*\*{0,2}[\(\[]?([A-D])(?:[\)\].:]|\s*$)"),
        )
        for name, pattern in strategies:
            matches = list(re.finditer(pattern, final, flags=re.MULTILINE | re.IGNORECASE))
            if matches:
                letter, result["extraction"] = matches[-1].group(1).upper(), name
                break
    if letter is not None:
        prediction = "ABCD".index(letter)
        result.update(prediction=prediction, prediction_letter=letter,
                      unextracted=False, correct=prediction == int(answer))
    return result
