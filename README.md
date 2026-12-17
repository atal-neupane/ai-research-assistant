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

Open <http://127.0.0.1:8000/> for the workspace overview. The dashboard has
separate pages for asking questions (`/ask/`) and managing paper metadata
(`/papers/`). Adding a paper downloads its arXiv LaTeX source, parses and chunks
it, creates Cloudflare embeddings, and upserts the chunks into PGVector. The
paper's manifest status changes to `indexed` after success; if indexing fails,
the paper remains in the manifest with an error message and `indexing failed`
status. Adding a paper requires the Cloudflare and database settings above in
`.env`. The papers page also supports editing and removing manifest entries;
editing existing metadata does not reindex the paper. PDF upload is not
supported. Querying uses the same hybrid retrieval and citation-checked answer
generation as the CLI.

## Deploying to Heroku

The app is configured for Heroku's Python buildpack. Create a Heroku app and
attach a PostgreSQL database that supports the `vector` extension (database
plans may incur charges):

```bash
heroku login
heroku create YOUR_APP_NAME
```

Set the app's config vars, replacing the host and credentials with your own.
Generate a unique Django secret key and keep it private:

```bash
heroku config:set \
  DJANGO_DEBUG=false \
  DJANGO_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(50))')" \
  DJANGO_ALLOWED_HOSTS=YOUR_APP_NAME.herokuapp.com \
  CLOUDFLARE_ACCOUNT_ID=your-cloudflare-account-id \
  CLOUDFLARE_API_TOKEN=your-cloudflare-api-token
```

Configure `DATABASE_URL` with the connection URL for that PostgreSQL database.
The app's data must be indexed in that database before question answering will
work. `data/` is git-ignored, so run parsing and indexing from a machine that
has the source data, with `DATABASE_URL` and the Cloudflare credentials set to
the production values. The indexer creates the vector extension and tables.

Deploy the current branch and open the app:

```bash
heroku git:remote -a YOUR_APP_NAME
git push heroku HEAD:main
heroku open
```

Heroku runs the Django app with Gunicorn and serves collected static files with
WhiteNoise. The app's manifest is currently a CSV file in the slug; edits to it
are ephemeral and can be lost when Heroku restarts or replaces a dyno. Use a
persistent store before relying on manifest edits in production.
