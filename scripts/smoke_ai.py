"""Opt-in live-provider smoke test using only original fictional example material."""

import argparse
import json
import sys
import tempfile
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modulemate.assistant import AIBackend, ProviderError, answer_question, generate_cards  # noqa: E402
from modulemate.db import Database, Store  # noqa: E402
from modulemate.ingest import parse_upload  # noqa: E402
from modulemate.search import overview  # noqa: E402
from modulemate.settings import ROOT  # noqa: E402
from scripts.provider_args import add_provider_arguments, prompt_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-provider",
        action="store_true",
        help="Send original demo excerpts to your provider; API charges may apply.",
    )
    add_provider_arguments(parser, default="OpenAI")
    args = parser.parse_args()
    if not args.allow_provider:
        parser.error("Supply --allow-provider to explicitly enable live requests")
    config = prompt_config(parser, args)
    results = {"provider": config.host, "model": config.model, "answers": {}}
    with tempfile.TemporaryDirectory() as tmp, closing(AIBackend(config)) as backend:
        db = Database(Path(tmp) / "smoke.sqlite3")
        store = Store(db)
        course = store.create_course("Original Learning Lab")
        store.add_document(
            course,
            parse_upload("Learning Lab.md", (ROOT / "examples/learning-lab.md").read_bytes()),
        )
        backend.check_connection()
        for mode, question in [
            ("Explain", "What is retrieval practice?"),
            ("Compare", "Compare retrieval practice and rereading."),
            ("Summarize", "Summarize my notes"),
            ("Socratic tutor", "Help me understand spacing with one guiding question."),
        ]:
            answer = answer_question(
                store, course, question, mode=mode, use_ai=True, backend=backend
            )
            results["answers"][mode] = answer.kind
            print(f"{mode}: {answer.kind} ({answer.notice})", flush=True)
        try:
            results["validated_cards"] = len(generate_cards(overview(store, course), backend))
        except (ProviderError, ValueError, TypeError, KeyError) as exc:
            results["validated_cards"] = 0
            results["card_fallback"] = type(exc).__name__
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    try:
        main()
    except ProviderError as exc:
        raise SystemExit(exc.public_message) from None
