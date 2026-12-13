An open-source RAG assistant for one subfield (3D Gaussian Splatting compression) that answers questions with passage-level citations, extracts structured results (datasets, metrics, numbers) across papers, and ships with a published evaluation harness that measures how well it works.

## Asking questions

Put `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, and `DATABASE_URL` in the
repository-root `.env` file. The `.env` file is git-ignored.

Parse and index the papers once:

```bash
make parse-papers
make index-papers
```

Ask a question against the indexed papers:

```bash
uv run ai-research-assistant ask "Which methods report results on Tanks and Temples?"
```

You can also use `make ask QUESTION='your question'`. The command prints the
answer, confidence, abstention status when applicable, and verified passage
citations. Optional filters include `--paper-id`, `--section`, and `--year`;
use `--help` for all options. Each question calls Cloudflare Workers AI for
query embedding, reranking, and answer generation.
