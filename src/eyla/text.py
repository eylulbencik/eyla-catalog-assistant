def fold(text: str) -> str:
    """Casefold, then drop the combining dot that "İ".casefold() leaves ("i\u0307"),
    so "İnci", "inci" and "İNCİ" all compare equal."""
    return text.casefold().replace("\u0307", "")
