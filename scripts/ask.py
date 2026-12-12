"""Ask one question and print the structured answer as JSON.

Usage:
    uv run python -m scripts.ask --question "..." [--as-of YYYY-MM-DD] [--case-id HL-...]
                                 [--allow-paid]

Case and deadline questions are answered from local files. Regulation and document questions
need paid model calls, which run only with ``--allow-paid`` and a configured run budget.

Exit codes: 0 an answer or a refusal was printed; 2 the input or configuration is unusable, a
paid call was not allowed, or the budget would be exceeded.
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from datetime import date

from pydantic import ValidationError

from app.agent.runtime import answer_question
from app.agent.services import SettingsServices
from app.core.config import ConfigurationError, load_settings
from app.core.structured_logging import configure_logging
from app.retrieval.openai_models import BudgetError
from app.schemas.query import AskRequest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ask PolicyPilot a disputes or compliance question.",
        epilog="exit codes: 0 answer or refusal printed, 2 unusable input or configuration",
    )
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--as-of",
        help="YYYY-MM-DD; default: the case notice date for case questions, else today",
    )
    parser.add_argument("--case-id", help="HL-YYYY-NNNNNN, if not written in the question")
    parser.add_argument(
        "--allow-paid",
        action="store_true",
        help="permit paid model calls and the live sample index (needs a run budget)",
    )
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:  # quotes hold characters a Windows code page cannot write
            reconfigure(encoding="utf-8")

    try:
        settings = load_settings()
        configure_logging(settings.log_level)
        request = AskRequest.model_validate(
            {"question": args.question, "as_of": args.as_of, "case_id": args.case_id}
        )
        services = SettingsServices(settings, allow_paid=args.allow_paid)
        response = asyncio.run(answer_question(request, services, today=date.today()))
    except ValidationError as error:
        # Name the fields only: the message would repeat the question.
        fields = ", ".join(sorted({str(part) for e in error.errors() for part in e["loc"]}))
        print(f"invalid input: {fields}", file=sys.stderr)
        return 2
    except (ConfigurationError, BudgetError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps(response.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
