import re

_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosucgiosu")


def lower_tr(text: str) -> str:
    """Lowercase with the Turkish dotted/dotless i rules ("I" -> "ı", "İ" -> "i")."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def ascii_fold(text: str) -> str:
    """Lowercase and drop the Turkish letters' marks (ç ğ ı ö ş ü -> c g i o s u); keeps the length."""
    return lower_tr(text).translate(_ASCII)


def spelling_problems(text: str, words: list[str]) -> list[str]:
    """One message per word of `words` (correctly spelled, with its ç/ğ/ı/ö/ş/ü) that the text writes without them.

    A word is matched at a word start, suffixes allowed, on the ASCII-folded text; it is wrong when
    the text there is not the correct spelling ("tatli" for "tatlı"). Words without such letters
    are skipped: there is nothing to get wrong.
    """
    lowered, plain = lower_tr(text), ascii_fold(text)
    if len(lowered) != len(plain):  # cannot happen with lower_tr, but never index into mismatched strings
        return []
    found: dict[str, str] = {}
    for word in words:
        correct, bare = lower_tr(word), ascii_fold(word)
        if correct == bare:
            continue
        for match in re.finditer(rf"(?<!\w){re.escape(bare)}", plain):
            if not lowered.startswith(correct, match.start()):
                used = re.match(r"\w*", lowered[match.start():]).group()
                found.setdefault(used, f'wrong Turkish characters: "{used}" must be written with {correct!r}')
    return list(found.values())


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
