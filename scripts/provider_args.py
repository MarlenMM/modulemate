"""Shared command-line provider options. Never take a key on the command line."""

import getpass
import warnings

from modulemate.providers import PROVIDERS, ProviderConfig


def add_provider_arguments(parser, *, default=None):
    parser.add_argument(
        "--provider",
        choices=list(PROVIDERS),
        default=default,
        help="Use your API account for these fictional fixtures. Charges may apply.",
    )
    parser.add_argument("--model", help="A text model ID available to your key.")
    parser.add_argument("--base-url", default="", help="Required for a custom compatible provider.")
    parser.add_argument("--workspace-id", default="", help="Anthropic workspace, if required.")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="")
    parser.add_argument("--max-response-tokens", type=int, default=4096)


def prompt_config(parser, args):
    if not args.model:
        parser.error("Supply --model when using an API provider")
    try:
        # Refuse getpass's plain-text fallback in redirected shells.
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("Your API key (leave blank for keyless loopback): ")
        return ProviderConfig(
            args.provider,
            args.model,
            key,
            args.base_url,
            workspace_id=args.workspace_id,
            reasoning_effort=args.reasoning_effort,
            max_output_tokens=args.max_response_tokens,
        )
    except (getpass.GetPassWarning, EOFError):
        parser.error("Use an interactive terminal with hidden key input.")
    except ValueError as exc:
        parser.error(str(exc))
