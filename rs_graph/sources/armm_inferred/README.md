# armm_inferred: GitHub links found in paper text, scored by the ARMM

This package finds GitHub repositories mentioned in the text of papers from nine sources that
RS-Graph's other sources do not cover, then asks the article-repository matching model (the
ARMM, `binary-article-repo-em`, "optimized") whether each article and repository really belong
together. Pairs the ARMM accepts at a confidence of 0.9994 or higher, and that RS-Graph does not
already hold, are candidates for new RS-Graph links.

The nine sources are PMC, arXiv, bioRxiv, medRxiv, Europe PMC, PsyArXiv, SocArXiv, ChemRxiv and
EarthArXiv. Each source module only answers "what are the articles, and how do I get one
article's text and links?" Every other step is shared.

## What it produces

Per source, in `../rs-graph-<source>/outputs/armm-inferred/` (one folder beside `rs-graph/`):

| File | Holds |
|---|---|
| `<source>-frame.parquet` | the articles in the sample |
| `<source>-links.parquet` | every GitHub link found, with its context and cleaned `owner/repo` |
| `<source>-fetch.parquet` | whether each paper could be fetched and read |
| `<source>-enriched.parquet` | one row per (article, repository) pair, with a `status` |
| `<source>-armm-inputs.parquet` | the text the ARMM reads for each pair |
| `<source>-armm-scores.parquet` | the ARMM label and score for each pair |
| `<source>-results.parquet` | the final table: pairs, DOIs, ARMM confidence and `pass_09994` |
| `<source>-api-responses.parquet` | every API call made, successful or not |

The `results` table is the one to read. `status` says how far each pair got: `already_in_rs_graph`,
`semantic_scholar_failed`, `openalex_failed`, `github_failed`, `scored`, `scoring_failed` or
`not_scored_after_doi_change` (see `enrich.enrich` for what each means).

## The steps, and where each one runs

| Step | What happens | Code | Runs on |
|---|---|---|---|
| 1. Frame | Pick the sample of articles from saved scan tables | `run_sample.py frame` | the Mac |
| 2. Fetch and read | Fetch each paper, read it to text, find every GitHub link | `extract.py`, `documents.py`, `links.py`, the source module | an EC2 instance |
| 3. Clean links | Reduce each raw link to `owner/repo`; drop bad ones; group into pairs | `enrich.reclean_links`, `enrich.build_pairs`, `rs_graph.utils.code_host_parsing` | the Mac |
| 4. DOIs and RS-Graph check | Find each article's DOIs, drop pairs RS-Graph already holds | `enrich.resolve_dois_and_flag` | the Mac |
| 5. OpenAlex, GitHub, ARMM input | Fetch article and repository data and build the ARMM text | `enrich.enrich` | the Mac |
| 6. Score | Run the ARMM over every input text | `instance.score_pairs` | an EC2 instance |
| 7. Results | Merge the scores, write results, summaries and annotation sheets | `enrich.merge_armm_scores`, `annotation_sheet.py` | the Mac |

Why two places: the fetch and scoring instances are short-lived EC2 servers with no AWS keys, no
API tokens and no RS-Graph tables. They get only presigned URLs, so they import only the small
part of rs-graph in `aws.CODE_PATHS`. That is why `extract.py`, `documents.py`, `links.py`,
`http_fetch.py` and the source modules must not import `enrich.py`, `sqlmodel`, `pyalex` or
`sci_soft_models`. Steps 3 to 5 and 7 need those, so they live in `enrich.py` and run on the Mac.
`aws.py` is the Mac side of the instance runs and `instance.py` is what the instance runs.

## Files

| File | Purpose |
|---|---|
| `run_sample.py` | command line: `frame`, `remote-fetch`, `enrich`, `remote-score`, `finish`, `teardown`, and the published-DOI follow-up commands |
| `sources.py` | the registry of the nine sources, by name |
| `<source>.py` | one adapter per source: list articles, fetch, read, look up the published DOI |
| `extract.py` | the `Source` type and step 2's driver |
| `documents.py` | format readers: JATS XML, MECA zip, LaTeX, PDF, Word |
| `links.py` | find GitHub URLs in text |
| `http_fetch.py` | one retrying GET, a shared rate limiter, OSF downloads, ranged S3 reads |
| `api_cache.py` | cache every API response on disk and record it in the response table |
| `enrich.py` | steps 3 to 5 and 7 |
| `instance.py`, `aws.py` | the EC2 server's code, and the Mac code that launches it |
| `annotation_sheet.py`, `combine_annotation_sheets.py` | the blind annotation sheets for checking pairs just below the threshold |

Cleaning a link to `owner/repo` is done by `rs_graph.utils.code_host_parsing` (also used by the
main ingestion pipeline), so both pipelines read links the same way.

## Adding a source

1. Write `<name>.py` with `list_articles`, `fetch` and `read` (or `read_in_bulk` for a source like
   arXiv that reads many papers per download), and a `SOURCE = extract.Source(...)`. Copy the
   closest existing adapter. `read` returns a `documents.Paper`.
2. If the source can name the published version of a preprint, add a `published_dois` function
   (see `psyarxiv.py`); it is preferred over Semantic Scholar.
3. Register the module in `sources.py`.
4. Add a frame builder to `run_sample.py` (`FRAMES`) if it needs a sample drawn from saved tables.

## Running

From `rs-graph/`, with the data folders beside it:

```bash
python -m rs_graph.sources.armm_inferred.run_sample --help
```

`remote-fetch` and `remote-score` launch EC2 instances and need AWS credentials. Everything else
runs on the Mac. Presigned URLs are secrets: nothing prints or logs them.
