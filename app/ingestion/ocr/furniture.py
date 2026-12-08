"""Metadata candidates in a running header or footer line: document ID, version and owner.

The scans print a header "<bank> — <classification> · <DOC-ID> · Version <n>" and a footer
"<DOC-ID> v<n> · Uncontrolled when printed · Owner: <name>". ``furniture_fields`` locates candidate
values in one line of text. Location is tolerant: labels ("Version", "Owner") are matched by
similarity, so a misread label or separator does not hide a value. Values are returned exactly as
written in the line: nothing is corrected, completed or looked up (no registry, no dictionary, no
model). A candidate is therefore not a fact: the accuracy check compares it exactly with the
reference transcription, and metadata extraction must reconcile it with other evidence.
"""

import difflib
import re
from typing import Final

DOCUMENT_ID: Final = re.compile(
    r"(?<![\w-])(?=[A-Za-z0-9-]*\d)([A-Za-z0-9]{2,}(?:-[A-Za-z0-9]+)+)(?![\w-])"
)
SHORT_VERSION: Final = re.compile(r"[vV](\S+)")
LABEL_SIMILARITY: Final = 0.8  # difflib ratio between a token and a label, case-folded
SEPARATORS: Final = " ·•,;:|"  # stripped from the ends of a located value


def _is_label(token: str, label: str) -> bool:
    word = token.strip(SEPARATORS).casefold()
    return difflib.SequenceMatcher(a=word, b=label, autojunk=False).ratio() >= LABEL_SIMILARITY


def furniture_fields(text: str) -> dict[str, str]:
    """Candidate ``document_id``, ``version`` and ``owner`` values found in one line of text."""
    tokens = text.split()
    fields: dict[str, str] = {}

    owner_at = next((i for i, token in enumerate(tokens) if _is_label(token, "owner")), None)
    before_owner = tokens if owner_at is None else tokens[:owner_at]
    if owner_at is not None:
        owner = " ".join(tokens[owner_at + 1 :]).strip(SEPARATORS)
        if owner:
            fields["owner"] = owner

    id_at = next((i for i, token in enumerate(before_owner) if DOCUMENT_ID.search(token)), None)
    if id_at is not None:
        match = DOCUMENT_ID.search(before_owner[id_at])
        assert match is not None
        fields["document_id"] = match.group(1)

    label_at = next(
        (i for i, token in enumerate(before_owner) if _is_label(token, "version")), None
    )
    if label_at is not None and label_at + 1 < len(before_owner):
        value = before_owner[label_at + 1].strip(SEPARATORS)
        if value:
            fields["version"] = value
    elif id_at is not None and id_at + 1 < len(before_owner):
        short = SHORT_VERSION.fullmatch(before_owner[id_at + 1].strip(SEPARATORS))
        if short is not None:
            fields["version"] = short.group(1)
    return fields
