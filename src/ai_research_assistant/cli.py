"""Command-line tools for querying the research-paper collection."""

import argparse
from collections.abc import Sequence

from ai_research_assistant.config import Settings
from ai_research_assistant.generation.answer import Answer, GroundedAnswerGenerator
from ai_research_assistant.generation.llm import CloudflareWorkersAIChatModel
from ai_research_assistant.retrieval.embeddings import CloudflareWorkersAIEmbeddings
from ai_research_assistant.retrieval.reranker import CloudflareWorkersAIReranker
from ai_research_assistant.retrieval.search import HybridSearcher
from ai_research_assistant.retrieval.vector_store import PGVectorStore


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(prog="ai-research-assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="Ask a question about indexed papers")
    ask.add_argument("question", help="Question to answer from the paper collection")
    ask.add_argument("-k", type=int, default=5, help="Number of passages to retrieve")
    ask.add_argument(
        "--candidate-k",
        type=int,
        help="Candidate passages to fuse before reranking (defaults to 2 * k)",
    )
    ask.add_argument("--paper-id", help="Restrict retrieval to an arXiv paper ID")
    ask.add_argument("--section", help="Restrict retrieval to a paper section")
    ask.add_argument(
        "--year", type=int, help="Restrict retrieval to a publication year"
    )
    return parser


def ask_question(
    question: str,
    settings: Settings,
    *,
    k: int = 5,
    candidate_k: int | None = None,
    paper_id: str | None = None,
    section: str | None = None,
    year: int | None = None,
) -> Answer:
    """Run hybrid retrieval, reranking, and grounded answer generation."""
    if not settings.cloudflare_account_id:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID is required")
    if not settings.cloudflare_api_token:
        raise RuntimeError("CLOUDFLARE_API_TOKEN is required")
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required")

    embeddings = CloudflareWorkersAIEmbeddings(
        account_id=settings.cloudflare_account_id,
        api_token=settings.cloudflare_api_token,
        model=settings.embedding_model,
        expected_dimensions=settings.embedding_dimensions,
    )
    reranker = CloudflareWorkersAIReranker(
        account_id=settings.cloudflare_account_id,
        api_token=settings.cloudflare_api_token,
        model=settings.reranker_model,
    )
    vector_store = PGVectorStore(
        connection_string=settings.database_url,
        embedding_dimensions=settings.embedding_dimensions,
    )
    searcher = HybridSearcher(
        embeddings=embeddings,
        vector_store=vector_store,
        reranker=reranker,
    )
    retrieved = searcher.search(
        question,
        k=k,
        candidate_k=candidate_k,
        paper_id=paper_id,
        section=section,
        year=year,
    )
    language_model = CloudflareWorkersAIChatModel(
        account_id=settings.cloudflare_account_id,
        api_token=settings.cloudflare_api_token,
        model=settings.generation_model,
    )
    return GroundedAnswerGenerator(language_model).generate(question, retrieved)


def format_answer(answer: Answer) -> str:
    """Format an answer and its verified citations for terminal output."""
    lines = [
        answer.answer,
        f"\nConfidence: {answer.confidence}",
    ]
    if answer.abstained:
        lines.append("Status: abstained")
    if answer.citations:
        lines.append("\nSources:")
        for citation in answer.citations:
            lines.append(
                f"[{citation.source_id}] {citation.title} ({citation.paper_id}), "
                f'{citation.section}: "{citation.quote}"'
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "ask":
        answer = ask_question(
            args.question,
            settings,
            k=args.k,
            candidate_k=args.candidate_k,
            paper_id=args.paper_id,
            section=args.section,
            year=args.year,
        )
        print(format_answer(answer))
