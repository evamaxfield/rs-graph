"""What a GPU server runs: score the ARMM input texts of some shards.

`python -m rs_graph.sources.armm_inferred.scoring score --bucket B --item pmc:shard-0003 ...`
loads the ARMM through `sci_soft_models` (its weights come from the run bucket, so the server
needs no Hugging Face access), scores each shard's texts in batches, and writes the scores and
a `DONE` marker to the bucket. A shard with the marker is skipped, so a relaunched server
carries on where the last one stopped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from sci_soft_models.binary_article_repo_em import load_binary_article_repository_em_model
from tqdm import tqdm

from . import run_layout
from .run_store import RunStore, upload_log_while_running

###############################################################################

JOB_LOG = Path("/var/log/job.log")
# The offline Hugging Face cache the weights are copied into
HF_HUB_DIR = Path("/work/hf/hub")
WEIGHTS_PREFIX = "weights/"
BATCH_SIZE = 64

app = typer.Typer(add_completion=False, help="Scoring servers: run the ARMM over input texts.")


def download_weights(store: RunStore) -> None:
    """Copy the ARMM files from the run bucket into the offline Hugging Face cache."""
    for key in store.list_keys(WEIGHTS_PREFIX):
        store.download_file(key, HF_HUB_DIR / key.removeprefix(WEIGHTS_PREFIX))


def score_texts(classifier, texts: list[str]) -> tuple[list[str], list[float]]:
    """Return the ARMM's label and score for each text, in order, scoring in batches."""
    labels: list[str] = []
    scores: list[float] = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), mininterval=30):
        for result in classifier(texts[start : start + BATCH_SIZE]):
            labels.append(result["label"])
            scores.append(float(result["score"]))
    return labels, scores


@app.command()
def score(
    bucket: Annotated[str, typer.Option(help="The run bucket.")],
    item: Annotated[list[str], typer.Option(help="`source:shard` to score; repeat for more.")],
) -> None:
    """Score the given shards (the launch script sets `HF_HOME` and `HF_HUB_OFFLINE=1`)."""
    store = RunStore(bucket)
    with upload_log_while_running(
        store, JOB_LOG, f"logs/score-{item[0].replace(':', '-')}.log"
    ):
        download_weights(store)
        classifier = load_binary_article_repository_em_model(
            use_available_device=True, model_choice="optimized", cache_dir=str(HF_HUB_DIR)
        )
        for entry in item:
            source_name, shard = entry.split(":")
            if store.exists(run_layout.done_key(source_name, run_layout.SCORE, shard)):
                continue
            inputs = store.read_parquet(
                run_layout.table_key(source_name, run_layout.ENRICH, shard, "armm-inputs")
            )
            # Shortest texts first, so each batch pads to a similar length
            inputs = inputs.sort(pl.col("text").str.len_chars())
            labels, scores = score_texts(classifier, inputs["text"].to_list())
            store.write_parquet(
                pl.DataFrame({"pair_id": inputs["pair_id"], "label": labels, "score": scores}),
                run_layout.table_key(source_name, run_layout.SCORE, shard, "armm-scores"),
            )
            store.write_bytes(b"", run_layout.done_key(source_name, run_layout.SCORE, shard))
            print(f"{entry}: scored {len(inputs)}", flush=True)


if __name__ == "__main__":
    app()
