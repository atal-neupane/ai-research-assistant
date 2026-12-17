# RAG Architecture

## Goal

Build an open-source retrieval-augmented generation assistant for 3D Gaussian
Splatting compression papers. Answers must be grounded in retrieved passages,
include passage-level citations, and abstain when the indexed evidence is
insufficient.

## Pipeline

```text
LaTeX/PDF sources
      |
      v
Download and parse
      |
      v
Normalize paper structure
      |
      v
Semantic chunking
      |
      v
Embedding generation
      |
      v
Hybrid index (dense vectors + full text)
      |
      v
Question retrieval and reranking
      |
      v
Grounded answer generation
      |
      v
Cited response or abstention
```

## Package Structure

```text
src/ai_research_assistant/
├── __init__.py
├── cli.py
├── config.py
├── api/
│   ├── __init__.py
│   └── app.py
├── evaluation/
│   ├── __init__.py
│   ├── dataset.py
│   └── metrics.py
├── generation/
│   ├── __init__.py
│   ├── answer.py
│   ├── extraction.py
│   ├── llm.py
│   └── prompts.py
├── ingestion/
│   ├── __init__.py
│   ├── chunker.py
│   ├── discover.py
│   ├── models.py
│   └── parser.py
├── retrieval/
    ├── __init__.py
    ├── embeddings.py
    ├── reranker.py
    ├── search.py
    └── vector_store.py
└── webapp/
    ├── forms.py
    ├── manifest.py
    ├── settings.py
    ├── urls.py
    └── views.py
```

## Component Responsibilities

### Ingestion

- Discover papers from `manifest.csv`.
- Download arXiv LaTeX sources.
- Parse LaTeX first and PDF as a fallback.
- Normalize paper metadata and source sections.
- Produce deterministic, citation-aware chunks.
- Use a 500-word target with 50-word overlap for prose; keep tables intact as
  individual table chunks.
- Write normalized chunks to `data/chunks.jsonl` for embedding/indexing.

### Retrieval

- Embed chunks and queries with Cloudflare Workers AI `@cf/baai/bge-m3`.
- Store dense vectors and PostgreSQL full-text representations in PGVector.
- Support metadata filters for paper, year, section, and technique.
- Embed each query, search both indexes, and combine their rankings with
  reciprocal-rank fusion (RRF).
- Optionally rerank fused passages with Cloudflare Workers AI
  `@cf/baai/bge-reranker-base` before generation.

Set `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, and `DATABASE_URL` in the
environment before running `make index-papers`. The reranker can be configured
with `CLOUDFLARE_RERANKER_MODEL`. Credentials are read only from the environment
and are never written to the index. Run `make parse-papers` first to generate
`data/chunks.jsonl`.

### Generation

- Send only retrieved passages to Cloudflare Workers AI
  `@cf/meta/llama-3.3-70b-instruct-fp8-fast` in JSON mode.
- Require citations to reference retrieved chunk IDs and include exact quotes
  verified against the source chunk.
- Preserve numeric values and units.
- Abstain when no passages are retrieved or evidence is insufficient.
- Keep structured result extraction separate from free-form answers.

Configure the generation model with `CLOUDFLARE_GENERATION_MODEL`. The default
model can be changed without modifying application code.

The `extract-results` CLI extracts method/dataset/metric/value records from
indexed prose and table chunks. Each record retains its paper and chunk IDs,
plus a quote checked against the source chunk. Records are written to
`data/extracted_results.jsonl`; use `--paper-id`, `--year`, and `--chunk-type`
to scope a run.

### Evaluation

- Test lookup, method, comparison, and unanswerable questions.
- Measure retrieval recall and precision.
- Verify citation correctness and answer factuality.
- Verify abstention behavior and table extraction.

### Web interface

- Run the Django app with `uv run python manage.py runserver`.
- The dashboard submits questions to the existing hybrid retrieval and
  citation-validated answer pipeline.
- Adding a paper downloads its arXiv LaTeX source, parses and chunks it, embeds
  the chunks, and upserts them into PGVector before marking the manifest row
  indexed. Editing or removing papers updates the CSV manifest only.

## MVP Implementation Order

1. Parse and normalize papers.
2. Implement deterministic semantic chunking and metadata.
3. Add a vector store and embedding interface.
4. Implement hybrid retrieval and reranking.
5. Add grounded answer generation.
6. Validate citations and abstention.
7. Add structured result extraction.
8. Add evaluation and CI checks.
9. Add a Django web interface for questions and manifest management.

## Data Contracts

### Chunk

Each chunk should include:

- Paper title and arXiv ID
- Publication year
- Section and subsection
- Chunk text
- Source location
- Deterministic chunk ID
- Optional table or figure metadata

### Answer

```json

### Extracted result

Each structured result contains the paper ID and title, method, dataset,
metric, reported value, optional unit and experimental condition, source chunk
ID, and a supporting quote. Numeric values remain strings to preserve the
paper's reported formatting.json
{
  "answer": "Grounded answer text",
  "citations": [
    {
      "paper_id": "2311.17245",
      "title": "LightGaussian",
      "section": "Experimental Results",
      "chunk_id": "2311.17245:s7:c2",
      "quote": "Relevant exact passage"
    }
  ],
  "confidence": "high",
  "abstained": false
}
