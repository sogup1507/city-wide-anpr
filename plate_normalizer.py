import re


# Conventional Indian registration format:
# LL DD LL DDDD

LETTER_POSITIONS = {0, 1, 4, 5}
DIGIT_POSITIONS = {2, 3, 6, 7, 8, 9}

# Visually similar characters
TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}

TO_LETTER = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}


def normalize_plate_text(raw_text):
    """
    Normalize OCR output using character-position rules.

    Returns raw text, cleaned text, corrected candidate,
    and a record of every substitution.
    """

    cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())

    result = {
        "raw": raw_text,
        "cleaned": cleaned,
        "corrected": None,
        "corrections": [],
        "status": "needs_review"
    }

    # Do not guess missing or extra characters.
    if len(cleaned) != 10:
        return result

    corrected = list(cleaned)

    for position, character in enumerate(cleaned):

        replacement = character

        if position in DIGIT_POSITIONS:
            replacement = TO_DIGIT.get(character, character)

        elif position in LETTER_POSITIONS:
            replacement = TO_LETTER.get(character, character)

        if replacement != character:
            result["corrections"].append({
                "position": position + 1,
                "original": character,
                "replacement": replacement
            })

            corrected[position] = replacement

    result["corrected"] = "".join(corrected)
    result["status"] = "normalized"

    return result
