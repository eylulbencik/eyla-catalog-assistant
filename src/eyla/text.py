import re


def fold(text: str) -> str:
    """Casefold, then drop the combining dot that "İ".casefold() leaves ("i\u0307"),
    so "İnci", "inci" and "İNCİ" all compare equal."""
    return text.casefold().replace("\u0307", "")



def size_range(options: list[str]) -> str:
    """["17 cm", "18 cm", "20 cm"] -> "17–20 cm". Falls back to joining the options."""
    numbers = [n.replace(",", ".") for o in options for n in re.findall(r"\d+(?:[.,]\d+)?", o)]
    if not numbers:
        return ", ".join(options)
    values = sorted(float(n) for n in numbers)
    lo, hi = f"{values[0]:g}", f"{values[-1]:g}"
    return f"{lo} cm" if lo == hi else f"{lo}–{hi} cm"
