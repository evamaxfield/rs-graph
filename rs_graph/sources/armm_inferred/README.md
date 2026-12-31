# armm_inferred: GitHub links found in paper text, ingested after the ARMM scores them

This package finds GitHub repositories mentioned in the text of papers from nine sources that
RS-Graph's other sources do not cover. The article-repository matching model (the ARMM,
`binary-article-repo-em`, "optimized") then says whether each article and repository really
belong together, and the pairs it labels "match" are stored in the RS-Graph database.

The nine sources are PMC, arXiv, bioRxiv, medRxiv, Europe PMC, PsyArXiv, SocArXiv, ChemRxiv and
EarthArXiv. Each source module only answers "what are the articles, and how do I get one
article's text and links?" Every other step is shared.

There are two pieces, both commands of `rs_graph/bin/armm_inferred_source_pipeline.py`
(`rs-graph-armm-inferred-source-pipeline`), with one parquet between them:

1. `extract-links` runs one source's `extract_github_links` function. It writes a parquet with
   three columns: `paper_doi` (the paper's primary DOI), `alternate_dois` (a list of strings:
   the preprint DOI when a published version was found, otherwise empty) and `github_link` (one
   cleaned `https://github.com/owner/repo`). A paper with three repositories has three rows.
2. `ingest` reads any parquet with those columns (it knows nothing about sources) and works like
   the snowball sampling pipeline, one batch of rows at a time.

## Extracting links

```bash
# A pilot: 20 frame rows of ChemRxiv, everything on this machine
python -m rs_graph.bin.armm_inferred_source_pipeline extract-links chemrxiv links.parquet --sample 20

# A full source on Coiled (S3 sources run on CPU workers in us-east-1, the web sources on one worker)
caffeinate -i python -m rs_graph.bin.armm_inferred_source_pipeline extract-links pmc links.parquet --use-coiled
```

`extract.extract_github_links(source, output_path, use_coiled, sample, coiled_region)` does:

1. List the source's articles (the "frame") and apply `sample`, a fixed-seed random draw.
2. Split the frame into chunks and read each chunk's papers (`extract.fetch_chunk`), on Coiled
   workers when `use_coiled` is set. Papers in the AWS buckets (PMC, arXiv, bioRxiv, medRxiv)
   use many workers in `us-east-1`. The web sources use one worker, because their rate limits
   only hold inside one process.
3. Clean each raw link with `rs_graph.utils.code_host_parsing` (`extract.reclean_links`), build
   one row per (article, repository) (`extract.build_pairs`) and keep only the newest bioRxiv or
   medRxiv version of a DOI (`extract.keep_latest_version`).
4. Run the source's own published-DOI lookup (`published_dois`). A published DOI becomes
   `paper_doi` and the preprint DOI goes into `alternate_dois` (`extract.build_github_links_table`).
5. Write the parquet.

Finished chunks are saved in `<output name>-chunks/` beside the output, so after a disconnect
the same command redoes only the unfinished chunks (`run_layout.py`). That folder also keeps
every raw link with the text around it (`links/`) and every published-DOI lookup
(`api-responses/`). The published-DOI lookups cache their answers, one file per key, in
`research/rs-graph-armm-inferred-cache/` (`api_cache.py`).

### Europe PMC's bulk files are downloaded with curl first

Europe PMC preprints are read from Europe PMC's full-text dump
(`https://ftp.ebi.ac.uk/pub/databases/pmc/preprints/`, eight `PPR<first>_PPR<last>.xml.gz`
files and `pprid.txt.gz`, about 1.6 GB), not the REST API. `europepmc.bulk_files` can download
them itself, but EBI's HTTPS server often refuses connections or drops transfers partway
(their side, not a block on us), and one refusal fails a whole chunk. So download them with curl
before running `extract-links europepmc`: over plain HTTP, one file at a time, resuming partial
files. The 2026-12-30 run read a dump dated 2026-12-26 and finished all 79 chunks in 25 minutes:

```bash
B=../rs-graph-europepmc/cache/preprints-fulltext   # europepmc.BULK_FOLDER, beside this repo
U=http://ftp.ebi.ac.uk/pub/databases/pmc/preprints
mkdir -p $B
for f in $(curl -fsS --retry 5 --retry-delay 60 $U/ | grep -o 'PPR[0-9]*_PPR[0-9]*\.xml\.gz' | sort -u) pprid.txt.gz; do
  [ -f $B/$f ] && continue
  curl -fsS -C - --retry 30 --retry-all-errors --retry-delay 60 -o $B/$f.part $U/$f \
    && gzip -t $B/$f.part && mv $B/$f.part $B/$f
done
```

`pprid.txt.gz` comes last because its presence tells `bulk_files` the dump is complete. A newer
dump goes in a new folder, so a rerun reads the same files.

## Ingesting

```bash
# Dry run: no database; still runs the lookups and the ARMM and writes the predictions
python -m rs_graph.bin.armm_inferred_source_pipeline ingest links.parquet armm-inferred-pmc --dry-run

# A real run
python -m rs_graph.bin.armm_inferred_source_pipeline ingest links.parquet armm-inferred-pmc path/to/rs-graph.db --use-coiled

# Resume a stopped run: pass the version it printed (without any .d<date> part) every time
python -m rs_graph.bin.armm_inferred_source_pipeline ingest links.parquet armm-inferred-pmc path/to/rs-graph.db --use-coiled --source-version 0.1.dev890+g467aedee9
```

With `--use-coiled`, the OpenAlex, GitHub and GPU clusters are started before the first batch,
one after another (coiled starts them in turn), instead of as each is first used.

For each batch of rows (500 by default; a paper whose rows straddle two batches is looked up
once in each), the flow does:

1. Parse the links into pairs (`code_host_parsing.filter_repo_paper_pairs`).
2. Early database check: drop pairs the database already holds, under the paper's DOI or any
   alternate DOI (`db_utils.filter_stored_pairs`). Pairs already held cost no API calls.
3. Stage-one lookups, once per unique paper and once per unique repository (GitHub metadata,
   README, commit count), on the `open_alex_cluster` and `github_cluster` at the same time.
   Every paper first goes through Semantic Scholar DOI resolution, stored or not, to catch a
   published version. A paper whose resolved DOI, given DOI or any alternate DOI is already in
   the database (from any earlier batch, run or source) is rebuilt from it
   (`db_utils.get_stored_papers`) and used as stored, title and abstract included, with no
   OpenAlex call; the DOIs it was found under are added to it as alternate DOIs. Other papers
   are fetched from OpenAlex, falling back to the alternate DOIs. A repository already in the
   database is rebuilt from it likewise (`db_utils.get_stored_repositories`), README and commit
   count included, with no GitHub call. A dry run has no database, so everything comes from
   the APIs. Non-matches are never stored, so they are looked up again when they recur.
   Repositories that returned 404 are saved in `missing-repositories.parquet` and skipped on
   later batches and runs.
4. Join the results onto the pairs and summarize errors. A paper's alternate DOIs are every
   other DOI it is known by (its first row's alternates, Semantic Scholar's resolved DOI and
   the one OpenAlex lacked), never the stored DOI itself.
5. Second database check with the resolved DOI, then drop duplicate (DOI, repository) pairs.
6. Score every pair with the ARMM on the `gpu_cluster`, one group per GPU worker (`entity_matching.predict_article_repository_pairs`).
7. Stage-two lookups for matches only: authors, institutions and grants, for papers fetched
   fresh this run only (a paper rebuilt from the database keeps its stored ones); repository languages,
   contributor logins and files, for repositories fetched fresh from GitHub this run only. A
   repository rebuilt from the database keeps its stored languages, contributors and files, even
   empty ones, and gets no call. Then one profile lookup per unique contributor login in the
   batch, skipping developer accounts the database already holds.
8. Store each match with its confidence (`db_utils.store_full_details`).
9. Match developers and researchers (the ADAMM) and store the links. Matches are split into
   four groups per GPU worker (`ADAMM_TASKS_PER_GPU`), balanced by their number of
   developer-author combinations. Each group is stored, then sent to the `gpu_cluster` as one
   model call while the next group is stored; the links are stored once every group is back.
10. Record the batch's rows. After storage they go to the processed-rows cache, so a rerun
    skips them; a pair whose storage failed alone is skipped, with its reason in
    `pair-errors.parquet`, and the rest of the batch counts. If a whole step fails (the flow
    raises, or an ARMM or ADAMM GPU task fails), the rows go to `failed-rows.parquet` instead,
    with the error and an attempt count. The next run retries them once (attempt 2); a batch
    that fails twice is skipped with a log line and stays in the failed-rows file. Three failed
    batches in a row stop the run (after recording the third), as something is likely broken.
    A batch is
    not recorded at all when Ctrl+C stopped it, or when GitHub asked for a wait over 20 minutes
    (which stops the whole run), so it is redone. Each batch also prints a `Batch N api stats:`
    line with its API call counts.
11. Keep the run within GitHub's hourly quota. After each batch and its 1 s pause (but not
    after the last batch), wait until the batch's GitHub requests (lookups plus details)
    average at most `GITHUB_PACING_SHARE` (0.85) of the tokens' 5,000 an hour, printing
    `Batch N github pacing: ...`. Then ask GitHub for each token's remaining requests
    (`GET /rate_limit`, not counted against the quota), printing `Batch N github remaining: ...`.
    If any token is under `GITHUB_PAUSE_BELOW_SHARE` (0.10) of its limit, print
    `Batch N github pause: ...` and wait for the latest of those resets. Ctrl+C ends either wait.

`--gpu-workers` defaults to 4 GPU machines.

Every match is stored whatever its confidence, so it can be subset later. A paper may have
several repositories and a repository several papers. Results go to
`rs_graph/data/files/armm-inferred-source-pipeline/<dataset source name>-v<version>/`
(`dry-run/` below it for a dry run):

```text
predictions.parquet            every match: DOI, repository, label, confidence, model name and version
non-match-predictions.parquet  every non-match, for logging only (never stored in the database)
processed-rows.parquet         paper_doi and github_link of every input row already run
failed-rows.parquet            rows of failed batches: error, attempt, batch index and time
pair-errors.parquet            pairs that failed alone in storage: step, error, batch and time
```

To retry rows the run set aside after two failed attempts, remove them from the failed-rows file
while that source's ingest is stopped, then resume (they get two new attempts):

```python
import polars as pl

failed_file = "rs_graph/data/files/armm-inferred-source-pipeline/<versioned source>/failed-rows.parquet"
pl.read_parquet(failed_file).filter(pl.col("attempt") < 2).write_parquet(failed_file)
```

To redo pairs listed in `pair-errors.parquet` (once their cause is fixed), anti-join them out of
`processed-rows.parquet` the same way (its `paper_doi` is the resolved DOI, so match on `github_link` and the DOIs the input links used).

Ctrl+C stops at the next safe point (before storage); press it twice to force quit.

## How a source is described

Each `<source>.py` fills in an `extract.Source` and ends with
`extract_github_links = functools.partial(extract.extract_github_links, SOURCE)`:
- `list_articles(cache_dir)` returns the frame: one row per article with its ID, DOI and fetch
  keys (arXiv's rows are whole tars, since the papers in a tar are only known once it is read;
  bioRxiv's and medRxiv's are packages, and `extract.keep_latest_version` keeps the newest per
  DOI);
- `fetch(row)` returns the document's bytes and `read(row, data)` turns them into a
  `documents.Paper`; or `read_in_bulk(rows, workers)` for arXiv and Europe PMC (which reads its bulk
  files and falls back to the API for preprints they lack);
- `published_dois(rows, cache_dir, responses)` finds the published version's DOI;
- `chunk_size` (frame rows per chunk) and `reads_from_s3` (run the fetch on many Coiled
  workers in `us-east-1`).

## Files

| File | Purpose |
|---|---|
| `sources.py` | the registry of the nine sources, by name |
| `<source>.py` | one adapter per source (`osf.py` holds what PsyArXiv and SocArXiv share) |
| `extract.py` | the `Source` type, the fetch and read driver, link cleaning and `extract_github_links` |
| `documents.py` | format readers: JATS XML, MECA zip, LaTeX, PDF, Word |
| `links.py` | find GitHub URLs in text |
| `http_fetch.py` | one retrying GET, a shared rate limiter, ranged reads of S3 objects |
| `api_cache.py` | cache every API answer on disk (definite failures too) and record it in the response table |
| `run_layout.py` | chunk names, atomic writes, finished-chunk listing |

## Adding a source

1. Write `<name>.py` with `list_articles`, `fetch` and `read` (or `read_in_bulk`), a
   `SOURCE = extract.Source(...)` and the `extract_github_links` partial. Copy the closest
   existing adapter. `read` returns a `documents.Paper`. Set `reads_from_s3=True` only if it
   reads from an AWS bucket in us-east-1.
2. If the source can name the published version of a preprint, add `published_dois` (see
   `psyarxiv.py`).
3. Register the module in `sources.py`.

## Checks

The unit tests are in `rs_graph/tests/` (`python -m pytest rs_graph/tests`).
