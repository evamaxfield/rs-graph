# armm_inferred: GitHub links found in paper text, scored by the ARMM

This package finds GitHub repositories mentioned in the text of papers from nine sources that
RS-Graph's other sources do not cover, then asks the article-repository matching model (the
ARMM, `binary-article-repo-em`, "optimized") whether each article and repository really belong
together. Pairs the ARMM accepts at a confidence of 0.9994 or higher, and that RS-Graph does not
already hold, are candidates for new RS-Graph links.

The nine sources are PMC, arXiv, bioRxiv, medRxiv, Europe PMC, PsyArXiv, SocArXiv, ChemRxiv and
EarthArXiv. Each source module only answers "what are the articles, and how do I get one
article's text and links?" Every other step is shared.

There are two ways to run it, and they share all the logic:
- the **1,000-article sample** (`run_sample.py`), which produced the first estimates;
- the **full run** (`full_run.py` on the Mac, then `orchestrator.py` on AWS), which processes
  every article of a source.

## The steps

| Step | What happens | Code |
|---|---|---|
| 1. Frame | List the source's articles (the sample draws 1,000; the full run lists them all) and split them into shards | `<source>.list_articles`, `run_sample.py frame`, `full_run.py frames`, `run_layout.py` |
| 2. Fetch and read | Fetch each paper, read it to text, find every GitHub link, look up the published DOI | `extract.py`, `documents.py`, `links.py`, `instance.py`, the source module |
| 3. Clean links | Reduce each raw link to `owner/repo`; drop bad ones; group into pairs | `enrich.reclean_links`, `enrich.build_pairs`, `rs_graph.utils.code_host_parsing` |
| 4. DOIs and RS-Graph check | Find each article's DOIs; drop pairs RS-Graph already holds | `enrich.resolve_dois_and_flag` |
| 5. OpenAlex, GitHub, ARMM input | Fetch article and repository data and build the ARMM text | `enrich.enrich_tables` |
| 6. Score | Run the ARMM over every input text | `scoring.py` (GPU server) |
| 7. Results | Merge the scores, write the results and, for the sample, the annotation sheets | `enrich.merge_scores`, `annotation_sheet.py` |

Steps 3 to 5 are one function, `enrich.enrich_tables`, which works on dataframes. The sample
calls it on a whole source (`enrich.enrich`); the orchestrator calls it on one shard at a time.

`status` says how far each pair got: `already_in_rs_graph`, `semantic_scholar_failed`,
`openalex_failed`, `github_failed`, `scored`, `scoring_failed` or `superseded_version` (an older
bioRxiv or medRxiv version of a pair). See `enrich.enrich_tables` for what each means.

## The full run, on AWS

After the launch, nothing needs the Mac. One small server, the **orchestrator**, runs the whole
run; it starts and stops the other servers and keeps the API keys.

| Server | Does | Gets |
|---|---|---|
| Orchestrator (`m7i.large`, `orchestrator.py`) | Steps 3-5 per shard, launches and ends the other servers, writes `status.json`, emails alerts, enforces the cost cap | the API keys, from Parameter Store |
| Fetch servers (`c7i`, `instance.py`) | Step 2 per shard | read the paper buckets, use the run bucket |
| GPU servers (`g4dn.xlarge`, `scoring.py`) | Step 6 per shard | use the run bucket |

How it stays safe and cheap, and where to read about it:
- **Keys.** The GitHub tokens, OpenAlex tokens and Semantic Scholar key sit in AWS Parameter Store
  as encrypted values, readable only by the orchestrator's role (`run_secrets.py`,
  `aws_setup.orchestrator_policy`). Logs are redacted. The parameters are deleted at teardown.
- **Roles.** Fetch and GPU servers have a role that reads the three paper buckets, uses the
  run bucket and reads the two deploy keys, nothing else (`aws_setup.worker_policy`). They hold
  no API keys.
- **Resumable.** A shard's work is skipped when its `DONE` marker is in the run bucket
  (`run_layout.py`). The orchestrator restarts itself (systemd) and resumes. The API cache is
  one shared folder, backed up to the bucket every night (`cache_backup.py`).
- **Cost.** `run_status.CostLedger` refuses a launch that would push projected spend over the
  cap. Every server shuts itself down at a timer, and the orchestrator also terminates servers
  that pass 1.5 times their expected time.
- **Stop conditions.** Each pauses only the source it affects and sends an email: spend over the
  cap, a server past its timer, fewer than three working GitHub tokens, fetch failures well
  above the sample's.
- **Code.** Each server clones rs-graph over SSH at one pushed commit, and sci-soft-models at
  the ref `pyproject.toml` pins (`ai-detection`), using read-only deploy keys from Parameter
  Store. The key files are written with mode 600, github.com's host key is pinned in
  `known_hosts` (never `StrictHostKeyChecking=no`), and the keys are deleted after the clones
  (`aws._install_block`). The launcher refuses uncommitted or unpushed code
  (`aws.check_code_is_pushed`) and records the commit, which goes into `manifest.json`.

### One-time setup: two deploy keys

The launcher never creates deploy keys on GitHub. Before the first launch, make two keypairs
and add each public key as a **read-only** deploy key on its repository (repository Settings,
Deploy keys, leave "Allow write access" unticked):

```bash
ssh-keygen -t ed25519 -N "" -C rsg-fullrun-rs-graph -f ~/.ssh/rsg-deploy-rs-graph
ssh-keygen -t ed25519 -N "" -C rsg-fullrun-sci-soft-models -f ~/.ssh/rsg-deploy-sci-soft-models
# add rsg-deploy-rs-graph.pub to evamaxfield/rs-graph, and
# rsg-deploy-sci-soft-models.pub to WeberLab-UW/sci-soft-models
```

Then pass the private-key files to `launch --confirm` with `--rs-graph-deploy-key` and
`--sci-soft-models-deploy-key`. They go to Parameter Store (names and sizes only are printed)
and are deleted at teardown; delete the deploy keys on GitHub when the run is over.

### Running it

From `rs-graph/`:

```bash
M=rs_graph.sources.armm_inferred.full_run
python -m $M frames --source chemrxiv socarxiv        # list articles and save the frames
python -m $M export-check                              # the slim RS-Graph check table
python -m $M launch --source chemrxiv socarxiv --email you@example.org --cap-usd 10
                                                       # prints the plan, creates nothing
python -m $M launch ... --confirm \\
  --rs-graph-deploy-key KEYFILE --sci-soft-models-deploy-key KEYFILE   # creates, starts
python -m $M status                                    # reads status.json from the bucket
python -m $M pull --source chemrxiv socarxiv           # download finished sources
python -m $M teardown                                  # remove everything but the run bucket
```

Each finished source is a folder in the run bucket (and, after `pull`, in
`research/rs-graph-<source>/outputs/armm-inferred-full/`): `manifest.json` (commit, ARMM model,
counts, cost), `frame`, `fetch`, `links`, `pairs`, `api-responses`, `armm-inputs`,
`armm-scores` and `results` parquet files.

## How a source is described

Each `<source>.py` fills in an `extract.Source`:
- `list_articles(cache_dir)` returns the frame: one row per article with its ID, DOI and fetch
  keys (arXiv's rows are whole tars, since the papers in a tar are only known once it is read;
  bioRxiv's and medRxiv's are packages, and `enrich.keep_latest_version` keeps the newest per DOI);
- `fetch(row)` returns the document's bytes and `read(row, data)` turns them into a
  `documents.Paper`; or `read_in_bulk(rows, workers)` for arXiv;
- `published_dois(rows, cache_dir, responses)` finds the published version's DOI, preferred
  over Semantic Scholar.

## Files

| File | Purpose |
|---|---|
| `sources.py` | the registry of the nine sources, by name |
| `<source>.py` | one adapter per source (`osf.py` holds what PsyArXiv and SocArXiv share) |
| `extract.py` | the `Source` type and step 2's driver |
| `documents.py` | format readers: JATS XML, MECA zip, LaTeX, PDF, Word |
| `links.py` | find GitHub URLs in text |
| `http_fetch.py` | one retrying GET, a shared rate limiter, ranged reads of S3 objects |
| `api_cache.py` | cache every API answer on disk (definite failures too) and record it in the response table |
| `tokens.py` | the OpenAlex and GitHub token pools, with the hourly pacing |
| `enrich.py` | steps 3 to 5, and the merge in step 7 |
| `run_layout.py` | where a full run keeps its files in the bucket; shards |
| `run_store.py`, `run_secrets.py`, `run_status.py`, `cache_backup.py` | bucket access, keys, the cost ledger and status, cache backup |
| `aws.py`, `aws_setup.py` | launching servers and start-up scripts; creating and removing the AWS resources |
| `full_run.py`, `orchestrator.py`, `instance.py`, `scoring.py` | the Mac's command line, and what runs on each server |
| `run_sample.py`, `annotation_sheet.py`, `combine_annotation_sheets.py` | the sample experiment and its blind annotation sheets |

Cleaning a link to `owner/repo` is done by `rs_graph.utils.code_host_parsing` (also used by the
main ingestion pipeline), so both pipelines read links the same way.

## Adding a source

1. Write `<name>.py` with `list_articles`, `fetch` and `read` (or `read_in_bulk`), and a
   `SOURCE = extract.Source(...)`. Copy the closest existing adapter. `read` returns a
   `documents.Paper`.
2. If the source can name the published version of a preprint, add `published_dois` (see
   `psyarxiv.py`).
3. Register the module in `sources.py` and give it a `FetchPlan` in `orchestrator.py`.
4. For the sample, add a frame builder to `run_sample.py` (`FRAMES`).

## Checks

`python -m rs_graph.sources.armm_inferred.run_sample check-rebuild --source <name>` reruns step
3 to 5 from the sample's saved caches and compares with the saved tables; run it with the network
off. The unit tests are in `rs_graph/tests/` (`python -m pytest rs_graph/tests`).
