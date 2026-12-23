# armm_inferred: GitHub links found in paper text, scored by the ARMM

This package finds GitHub repositories mentioned in the text of papers from nine sources that
RS-Graph's other sources do not cover, then asks the article-repository matching model (the
ARMM, `binary-article-repo-em`, "optimized") whether each article and repository really belong
together. Pairs the ARMM accepts at a confidence of 0.9994 or higher, and that RS-Graph does not
already hold, are candidates for new RS-Graph links.

The nine sources are PMC, arXiv, bioRxiv, medRxiv, Europe PMC, PsyArXiv, SocArXiv, ChemRxiv and
EarthArXiv. Each source module only answers "what are the articles, and how do I get one
article's text and links?" Every other step is shared.

One command runs everything, like RS-Graph's other pipelines: `rs_graph/bin/armm_inferred_pipeline.py`
(a typer command with `--use-coiled`). The 1,000-article sample and the full run are the same
command; `--sample` picks the sample.

## The steps

| Step | What happens | Where it runs | Code |
|---|---|---|---|
| 1. Frame | List the source's articles (or build the 1,000-article sample) | Mac | `<source>.list_articles`, `sample_frames.py` |
| 2. Fetch and read | Fetch each paper, read it to text, find every GitHub link | Coiled CPU for PMC, arXiv, bioRxiv, medRxiv (they read AWS buckets); the Mac for the rest | `extract.py`, `documents.py`, `links.py`, `sources.fetch_chunk` |
| 3. Clean links | Reduce each raw link to `owner/repo`; drop bad ones; group into pairs | Mac | `enrich.reclean_links`, `enrich.build_pairs`, `rs_graph.utils.code_host_parsing` |
| 4. DOIs and RS-Graph check | Find each article's DOIs; drop pairs RS-Graph already holds | Mac | `enrich.resolve_dois_and_flag` |
| 5. OpenAlex, GitHub, ARMM input | Fetch article and repository data and build the ARMM text | Mac | `enrich.enrich_tables` |
| 6. Score | Run the ARMM over every input text | Coiled GPU | `scoring.py` |
| 7. Results | Merge the scores into `results.parquet`; write `manifest.json` | Mac | `enrich.merge_scores` |

Steps 3 to 5 are one function, `enrich.enrich_tables`, which works on dataframes. Lookups (steps
3 to 5) stay on the Mac because they use your API tokens and a shared on-disk cache, and their
rate limits set the pace wherever they run.

`status` says how far each pair got: `already_in_rs_graph`, `semantic_scholar_failed`,
`openalex_failed`, `github_failed`, `scored`, `scoring_failed` or `superseded_version` (an older
bioRxiv or medRxiv version of a pair). See `enrich.enrich_tables` for what each means.

## Running it

From `rs-graph/`, with the environment active (the Coiled client is this machine, so it must stay
connected until the command finishes):

```bash
# One source, everything on this machine (the sample, or a small test)
python -m rs_graph.bin.armm_inferred_pipeline run --sample --source chemrxiv

# A full run on Coiled (fetch on CPU workers, scoring on GPU workers)
caffeinate -i python -m rs_graph.bin.armm_inferred_pipeline run --use-coiled --source medrxiv

# How far has each source got?
python -m rs_graph.bin.armm_inferred_pipeline status
```

Useful options: `--until fetch|lookups|score|finish` stops after a stage; `--limit N` keeps only
the first N frame rows (a pilot) and should go with `--run-name` so a pilot never becomes the
full run's frame; `--fetch-workers` and `--gpu-workers` size the Coiled clusters; `--cache-dir`
moves the shared API cache. `--use-coiled` refuses to start with uncommitted changes in
`rs_graph/` or `pyproject.toml` (Coiled copies your environment), unless `--allow-dirty`.

The first time, seed the shared cache from the sample runs' caches so the sample's lookups are
not repeated: `cp -Rn research/rs-graph-*/cache/armm-inferred/. research/rs-graph-armm-inferred-cache/`.

## Restarting after a disconnect

The command can be killed, the Mac can sleep, or Coiled can lose the connection at any time.
Run the **same command again**. Nothing is lost except the chunks that were running:

- Every stage writes small **chunks** (a fixed slice of the work) as each one finishes. A file is
  written to `<name>.parquet.tmp` and renamed, so it is complete or missing, never half-written.
  A chunk with several tables writes the marker table last; a chunk counts as done only when
  that file exists (`run_layout.py`).
- A rerun deletes leftover `.tmp` files, lists the finished chunks and does only the rest.
  `status` shows the counts per stage.
- Lookups are cached one file per key (`api_cache.py`). A rerun reads them from disk and never
  repeats a call that worked. A definite failure (a repository that does not exist) is cached
  too; a temporary one (rate limit, timeout) is not, so the next run tries it again.
- Coiled clusters stop a few minutes after the client disconnects (keepalive and idle timeout),
  so a disconnect overnight costs minutes of machine time, not hours.
- Chunk names come from the saved frame (`frame/frame.parquet`), so the same chunk always holds
  the same articles. Lookups start only after every fetch chunk is done, for the same reason.
- If some chunks fail (a worker died), the command says how many and stops before the next
  stage; the same command retries them.

## What a run writes

Each source gets one folder, `research/rs-graph-<source>/outputs/<run name>/`
(`armm-inferred-full` for a full run, `armm-inferred-sample` for `--sample`):

```text
frame/frame.parquet  every article in the frame
fetch/               per chunk: was the paper read, any error, its DOI, characters, links found
links/               per chunk: every raw GitHub link with its context and where it was found
articles-with-links/ per chunk: the frame rows of articles with at least one link
pairs/               per lookup chunk: article x repository with DOIs, RS-Graph flag and status
api-responses/       per lookup chunk: every lookup made or read from the cache
armm-inputs/         per lookup chunk: pair_id and the text the ARMM reads
armm-scores/         per scoring chunk: pair_id, label and score
results.parquet      pairs joined with scores, title, year and the ARMM model name and version
manifest.json        commit, ARMM model, settings and counts
```

The shared API cache (`research/rs-graph-armm-inferred-cache/`) holds one gzipped JSON file per
Semantic Scholar, OpenAlex, GitHub and published-DOI answer, shared by every source and run.
`dataset.get_dataset(source_name)` reads `results.parquet` and hands the accepted pairs to the
ingestion pipeline (`armm-<source>` in its source map); the cutoff is a parameter.

## How a source is described

Each `<source>.py` fills in an `extract.Source`:
- `list_articles(cache_dir)` returns the frame: one row per article with its ID, DOI and fetch
  keys (arXiv's rows are whole tars, since the papers in a tar are only known once it is read;
  bioRxiv's and medRxiv's are packages, and `enrich.keep_latest_version` keeps the newest per DOI);
- `fetch(row)` returns the document's bytes and `read(row, data)` turns them into a
  `documents.Paper`; or `read_in_bulk(rows, workers)` for arXiv;
- `published_dois(rows, cache_dir, responses)` finds the published version's DOI, preferred
  over Semantic Scholar;
- `chunk_size` (frame rows per chunk) and `reads_from_s3` (run the fetch on Coiled).

## Files

| File | Purpose |
|---|---|
| `sources.py` | the registry of the nine sources, by name, and `fetch_chunk`, the task Coiled CPU workers run |
| `<source>.py` | one adapter per source (`osf.py` holds what PsyArXiv and SocArXiv share) |
| `extract.py` | the `Source` type and step 2's driver |
| `documents.py` | format readers: JATS XML, MECA zip, LaTeX, PDF, Word |
| `links.py` | find GitHub URLs in text |
| `http_fetch.py` | one retrying GET, a shared rate limiter, ranged reads of S3 objects |
| `api_cache.py` | cache every API answer on disk (definite failures too) and record it in the response table |
| `enrich.py` | steps 3 to 5, the GitHub token check and pacing, and the merge in step 7 |
| `scoring.py` | `score_chunk`, the task Coiled GPU workers run |
| `run_layout.py` | chunk names, atomic writes, finished-chunk listing |
| `sample_frames.py` | the 1,000-article sample frames, rebuilt from the first runs' scan tables |
| `dataset.py` | `get_dataset`, the hand-off to the ingestion pipeline |
| `annotation_sheet.py`, `combine_annotation_sheets.py` | the blind annotation sheets for the sample |

Cleaning a link to `owner/repo` is done by `rs_graph.utils.code_host_parsing` (also used by the
main ingestion pipeline), so both pipelines read links the same way.

## Adding a source

1. Write `<name>.py` with `list_articles`, `fetch` and `read` (or `read_in_bulk`), and a
   `SOURCE = extract.Source(...)`. Copy the closest existing adapter. `read` returns a
   `documents.Paper`. Set `reads_from_s3=True` only if it reads from an AWS bucket in us-east-1.
2. If the source can name the published version of a preprint, add `published_dois` (see
   `psyarxiv.py`).
3. Register the module in `sources.py`.
4. For the sample, add a frame builder to `sample_frames.py`.

## Checks

The unit tests are in `rs_graph/tests/` (`python -m pytest rs_graph/tests`). To check that a code
change did not change the sample's results, seed an `armm-inferred-offline-check` run folder from
the saved sample tables, run `run --sample --until lookups` with the network off, and compare the
`pairs` tables with the saved `*-enriched-published-doi.parquet` tables.
