"""Find NTU room codes in OCR text. Whether a sign means `here` or `direction` is decided later."""
import re

# The spec's patterns, extended so that a whole real code matches (N3-02c-98, S4.1-B3-01, LT19A).
_CODES = re.compile(
    r"(?<![A-Z0-9])(?:"
    r"LT\s?\d+[A-Z]?"
    r"|TR\s?\+?\d+[A-Z]?"
    r"|[NS]\d(?:\.\d)?-B?\d{1,2}[A-Z]?(?:-\d{1,3}[A-Z]?)*"
    r"|LH[SN]"
    r")(?![A-Z0-9]|-[A-Z0-9])",
    re.IGNORECASE,
)
# "LHS-TR+15" is one plaque: split it so both halves are found.
_JOINED = re.compile(r"(?<![A-Z0-9])(LH[SN])-(?=TR)", re.IGNORECASE)


def find_room_codes(text):
    text = _JOINED.sub(r"\1 ", text)
    return [re.sub(r"\s", "", m[0]).upper() for m in _CODES.finditer(text)]
