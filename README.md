An open-source RAG assistant for one subfield (3D Gaussian Splatting compression) that answers questions with passage-level citations, extracts structured results (datasets, metrics, numbers) across papers, and ships with a published evaluation harness that measures how well it works.

## Asking questions

Put `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, and `DATABASE_URL` in the
repository-root `.env` file. The `.env` file is git-ignored.

Parse and index the papers once:

```bash
make parse-papers
make index-papers
```

`make parse-papers` normalizes each paper in memory and writes chunks directly
to `data/chunks.jsonl`; it does not save intermediate normalized JSON. The
standalone `make normalize-json` command is optional and is only for converting
existing token JSON files for inspection.

Each successful `make index-papers` run replaces all rows in the PostgreSQL
`paper_chunks` table with the chunks from `data/chunks.jsonl`.

Ask a question against the indexed papers:

```bash
uv run ai-research-assistant ask "Which methods report results on Tanks and Temples?"
```

You can also use `make ask QUESTION='your question'`. The command prints the
answer, confidence, abstention status when applicable, and verified passage
citations. Optional filters include `--paper-id`, `--section`, and `--year`;
use `--help` for all options. Each question calls Cloudflare Workers AI for
query embedding, reranking, and answer generation.

Extract reported results from indexed chunks into JSONL:

```bash
uv run ai-research-assistant extract-results
```

By default this processes both text and table chunks and writes
`data/extracted_results.jsonl`. Use `--paper-id`, `--year`, or
`--chunk-type table` to narrow the extraction; `--help` lists all options. Each
record includes the paper, method, dataset, metric, value, units, and a
source-chunk quote.

## Web app

Start the Django workspace from the repository root:

```bash
uv sync
uv run python manage.py runserver
```

Open <http://127.0.0.1:8000/> to ask questions about indexed papers and add,
edit, or remove papers in `manifest.csv`. Querying uses the same hybrid
retrieval and citation-checked answer generation as the CLI, so the collection
must be indexed and the Cloudflare and database settings above must be present
in `.env`. Manifest edits are written back to the configured manifest file.
