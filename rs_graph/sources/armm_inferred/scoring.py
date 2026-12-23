"""Step 6, runs on Coiled GPU workers (or the Mac with `use_coiled` off): score ARMM texts.

`score_chunk` is the one task the pipeline sends to the GPUs. It loads the ARMM once per worker
(`entity_matching._get_article_repo_model` caches it), scores a chunk's texts in batches, and
returns the labels and scores for the Mac to write to disk.
"""

from __future__ import annotations

import polars as pl
from tqdm import tqdm

from ...enrichment import entity_matching

###############################################################################

BATCH_SIZE = 64


def score_texts(classifier, texts: list[str]) -> tuple[list[str], list[float]]:
    """Return the ARMM's label and score for each text, in order, scoring in batches."""
    labels: list[str] = []
    scores: list[float] = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), mininterval=30):
        for result in classifier(texts[start : start + BATCH_SIZE]):
            labels.append(result["label"])
            scores.append(float(result["score"]))
    return labels, scores


def score_chunk(inputs: pl.DataFrame) -> pl.DataFrame:
    """Score a chunk of (pair_id, text) rows; return (pair_id, label, score)."""
    # Shortest texts first, so each batch pads to a similar length
    inputs = inputs.sort(pl.col("text").str.len_chars())
    labels, scores = score_texts(
        entity_matching._get_article_repo_model(), inputs["text"].to_list()
    )
    return pl.DataFrame(
        {"pair_id": inputs["pair_id"], "label": labels, "score": scores},
        schema={"pair_id": pl.String, "label": pl.String, "score": pl.Float64},
    )
