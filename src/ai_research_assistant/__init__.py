"""AI Research Assistant package."""

__all__ = ["main"]


def main() -> None:
    """Run the command-line interface."""
    from ai_research_assistant.cli import main as cli_main

    cli_main()
