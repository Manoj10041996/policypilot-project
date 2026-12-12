"""The only thing accepted from the model: a short list of offered span ids (Phase 6)."""

import json
import re
from collections.abc import Collection
from typing import Final

MAX_SELECTED: Final = 6
_FENCE: Final = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.DOTALL)


class MalformedSelectionError(ValueError):
    """The model's reply is not a list of offered span ids (the reply is never echoed)."""


def parse_selection(raw: str, offered: Collection[str]) -> tuple[str, ...]:
    """``{"span_ids": [...]}`` and nothing else; unknown ids are an invention, not evidence."""
    text = raw.strip()
    fenced = _FENCE.fullmatch(text)
    try:
        data = json.loads(fenced.group(1) if fenced else text)
    except json.JSONDecodeError:
        raise MalformedSelectionError("the reply is not JSON") from None
    if not isinstance(data, dict) or set(data) != {"span_ids"}:
        raise MalformedSelectionError("the reply must hold span_ids and nothing else")
    ids = data["span_ids"]
    if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
        raise MalformedSelectionError("span_ids must be a list of strings")
    unique = tuple(dict.fromkeys(ids))
    if len(unique) > MAX_SELECTED or any(item not in offered for item in unique):
        raise MalformedSelectionError("span_ids names too many or unknown spans")
    return unique
