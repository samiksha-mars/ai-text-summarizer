"""Summarize text with Claude."""

import argparse
import sys

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
SYSTEM_PROMPT = (
    "You summarize documents accurately. Only use information that appears in the "
    "document, keep names and numbers exact, and reply with the summary only."
)
STYLES = {
    "bullets": "Summarize the document as 3-7 concise bullet points, each starting with '- '.",
    "paragraph": "Summarize the document in one clear, well-structured paragraph.",
    "tldr": "Summarize the document in a single sentence starting with 'TL;DR:'.",
}


class SummaryRefused(Exception):
    """Raised when Claude declines to summarize the text."""


class SummaryIncomplete(Exception):
    """Raised when Claude's reply is cut off or holds no summary."""


def build_prompt(text, style="bullets", max_words=None):
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}, choose from {', '.join(STYLES)}")
    if not text.strip():
        raise ValueError("there is no text to summarize")
    if max_words is not None and max_words < 1:
        raise ValueError("--max-words must be a positive number")
    instruction = STYLES[style]
    if max_words:
        instruction += f" Use at most {max_words} words."
    return f"<document>\n{text.strip()}\n</document>\n\n{instruction}"


def summarize(client, text, style="bullets", max_words=None):
    """Return Claude's summary of `text`."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(text, style, max_words)}],
        output_config={"effort": "low"},
    )
    if response.stop_reason == "refusal":
        raise SummaryRefused("Claude declined to summarize this text.")
    if response.stop_reason == "max_tokens":
        raise SummaryIncomplete(f"The summary was cut off at the {MAX_TOKENS}-token output limit.")
    summary = "".join(block.text for block in response.content if block.type == "text").strip()
    if not summary:
        raise SummaryIncomplete("Claude returned an empty summary. Try again.")
    return summary


def has_credentials(client):
    """True if the client found an API key, auth token or credentials profile."""
    return any(getattr(client, name, None) for name in ("api_key", "auth_token", "credentials"))


def read_input(path, stdin=None):
    """Return the UTF-8 text of `path`, or of stdin when `path` is None or "-"."""
    from_stdin = path in (None, "-")
    try:
        if not from_stdin:
            # utf-8-sig drops the byte-order mark some editors (e.g. Notepad) write.
            with open(path, encoding="utf-8-sig") as f:
                return f.read()
        stdin = stdin or sys.stdin
        if not hasattr(stdin, "buffer"):  # already decoded, e.g. io.StringIO
            return stdin.read()
        # Decode the bytes ourselves: sys.stdin follows the locale and smuggles
        # invalid bytes through as surrogates, which crash the API client later.
        return stdin.buffer.read().decode("utf-8-sig")
    except UnicodeDecodeError as e:
        source = "standard input" if from_stdin else path
        raise ValueError(f"{source} is not UTF-8 text (bad byte at position {e.start})") from None


class ArgumentParser(argparse.ArgumentParser):
    """Exit with 1 on bad arguments, as exit code 2 means Claude declined."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def main(argv=None):
    parser = ArgumentParser(description="Summarize a text file with Claude.")
    parser.add_argument("file", nargs="?", help="text file to summarize (default: stdin)")
    parser.add_argument("-s", "--style", choices=sorted(STYLES), default="bullets")
    parser.add_argument("-w", "--max-words", type=int, help="maximum length of the summary")
    args = parser.parse_args(argv)

    try:
        text = read_input(args.file)
        build_prompt(text, args.style, args.max_words)  # validate before calling the API
    except (OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    try:
        import anthropic
    except ImportError:
        print("The anthropic package is missing. Run: pip install -r requirements.txt",
              file=sys.stderr)
        return 1

    client = anthropic.Anthropic()
    if not has_credentials(client):
        print("No API key found. Set ANTHROPIC_API_KEY and try again.", file=sys.stderr)
        return 1

    try:
        print(summarize(client, text, args.style, args.max_words))
    except SummaryRefused as e:
        print(e, file=sys.stderr)
        return 2
    except SummaryIncomplete as e:
        print(e, file=sys.stderr)
        return 1
    except anthropic.AuthenticationError:
        print("Authentication failed. Set a valid ANTHROPIC_API_KEY.", file=sys.stderr)
        return 1
    except anthropic.RateLimitError:
        print("Rate limited by the API. Wait a moment and try again.", file=sys.stderr)
        return 1
    except anthropic.APIStatusError as e:
        print(f"API error ({e.status_code}): {e.message}", file=sys.stderr)
        return 1
    except anthropic.APIConnectionError:
        print("Could not reach the API. Check your internet connection.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
