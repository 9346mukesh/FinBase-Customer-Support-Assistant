import re


# Lines matching these patterns represent structural content,
# not ordinary sentence continuations.
_HEADING_PATTERN = re.compile(
    r"^(?:Section\s+\d+\s*:|"
    r"\d+(?:\.\d+)*\s+[A-Z])",
    re.IGNORECASE,
)

_FAQ_PATTERN = re.compile(r"^Q\d{3}\s*:", re.IGNORECASE)

_LIST_PATTERN = re.compile(
    r"^(?:[-•▪●]\s+|\d+[.)]\s+)"
)

# Avoid merging lines that appear to contain table columns.
_TABLE_PATTERN = re.compile(r"\|")


def _is_structural_line(line: str) -> bool:
    """Identify headings and FAQ questions that must remain separate."""
    return bool(
        _HEADING_PATTERN.match(line)
        or _FAQ_PATTERN.match(line)
    )



def _should_join_lines(current: str, following: str) -> bool:
    """Determine whether two adjacent lines are likely one sentence."""
    if not current or not following:
        return False

    # Never merge headings or FAQ questions with adjacent content.
    if _is_structural_line(current) or _is_structural_line(following):
        return False

    # Never merge two separate list entries.
    if _LIST_PATTERN.match(following):
        return False

    # Preserve table rows.
    if _TABLE_PATTERN.search(current) or _TABLE_PATTERN.search(following):
        return False

    # Do not merge lines that already end a sentence.
    if current.endswith((".", "?", "!", ":")):
        return False

    # Handle incomplete references and expressions.
    if current.count("[") > current.count("]"):
        return True

    if current.count("(") > current.count(")"):
        return True

    if current.endswith("&"):
        return True

    # Repair words split across PDF lines.
    if re.search(r"[A-Za-z]-$", current) and following[0].islower():
        return True

    # Join likely sentence continuations.
    return following[0].islower()
def _join_paragraph_lines(lines: list[str]) -> str:
    """Join only lines that appear to be continuations of each other."""
    if not lines:
        return ""

    joined_lines = [lines[0]]

    for following in lines[1:]:
        current = joined_lines[-1]

        if _should_join_lines(current, following):
            # Remove a hyphen only when it splits a word across lines.
            if re.search(r"[A-Za-z]-$", current) and following[0].islower():
                joined_lines[-1] = current[:-1] + following
            else:
                joined_lines[-1] = f"{current} {following}"
        else:
            joined_lines.append(following)

    return "\n".join(joined_lines)


def clean_text(text: str) -> str:
    """
    Normalize whitespace and conservatively join PDF-wrapped sentences.

    Preserves paragraph boundaries, headings, FAQ entries, table rows,
    financial values, percentages, currency symbols, and source references.

    Args:
        text: Raw extracted document text.

    Returns:
        Cleaned text with unnecessary whitespace normalized.
    """
    if not text:
        return ""

    # Normalize Windows and old Mac line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines = []

    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line)
        cleaned_lines.append(line.strip())

    # Preserve blank lines as paragraph boundaries.
    normalized_text = "\n".join(cleaned_lines)
    normalized_text = re.sub(r"\n{3,}", "\n\n", normalized_text)

    paragraphs = normalized_text.split("\n\n")

    cleaned_paragraphs = []

    for paragraph in paragraphs:
        lines = [
            line.strip()
            for line in paragraph.split("\n")
            if line.strip()
        ]

        if lines:
            cleaned_paragraphs.append(_join_paragraph_lines(lines))

    return "\n\n".join(cleaned_paragraphs).strip()

