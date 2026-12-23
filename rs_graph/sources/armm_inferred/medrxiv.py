"""medRxiv: full-text XML, read from the MECA zips on S3 (requester pays, us-east-1).

The same service and package layout as bioRxiv, so this only names the medRxiv bucket and URLs.
Outputs and run scripts live in research/rs-graph-medrxiv/.
"""

from __future__ import annotations

from . import biorxiv

###############################################################################

SOURCE_NAME = "medrxiv"
BUCKET = "medrxiv-src-monthly"

SOURCE = biorxiv.meca_source(
    SOURCE_NAME, BUCKET, "https://www.medrxiv.org/content/{source_doi}"
)
