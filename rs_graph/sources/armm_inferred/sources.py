"""The registry of the nine sources, by name. Add a new source here.

A source is a module with a `SOURCE` (see `extract.Source`). Registering it here makes it
available to `run_sample.py` and to the fetch instance, which looks sources up by name.
"""

from __future__ import annotations

from . import arxiv, biorxiv, chemrxiv, eartharxiv, europepmc, medrxiv, pmc, psyarxiv, socarxiv
from .extract import Source

###############################################################################

SOURCES: dict[str, Source] = {
    source.name: source
    for source in (
        pmc.SOURCE,
        arxiv.SOURCE,
        biorxiv.SOURCE,
        medrxiv.SOURCE,
        europepmc.SOURCE,
        psyarxiv.SOURCE,
        socarxiv.SOURCE,
        chemrxiv.SOURCE,
        eartharxiv.SOURCE,
    )
}
