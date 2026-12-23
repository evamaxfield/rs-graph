"""What the orchestrator reports while a full run goes: the cost ledger, `status.json` and
email alerts.

- `CostLedger` adds up what every server has cost and will cost, and refuses a launch that
  would push the projected spend past the run's cap.
- `RunStatus` is the dictionary written to `status.json` in the run bucket every 15 minutes,
  so a person (or a home tab) can read progress without logging in to anything.
- `Alerter` emails through an SNS topic when a stage finishes, a stop condition fires or the
  run ends. Messages are redacted first.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import boto3

from . import run_secrets
from .run_store import RunStore

###############################################################################

# On-demand list prices in us-east-1, USD per hour (the cost ledger's only source of prices)
HOURLY_PRICE_USD = {
    "m7i.large": 0.1008,
    "c7i.xlarge": 0.1785,
    "c7i.4xlarge": 0.714,
    "g4dn.xlarge": 0.526,
}
# Storage, requests, queues and a failed launch: a flat reserve counted against the cap
FIXED_OVERHEAD_USD = 10.0
LEDGER_KEY = "control/ledger.json"
STATUS_KEY = "status.json"
STATUS_EVERY_SECONDS = 15 * 60


class SpendCapExceededError(RuntimeError):
    """A launch was refused because projected spend would pass the run's cap."""


@dataclass
class LedgerEntry:
    """One server: what it is, why it was launched, and when it ran."""

    instance_id: str
    instance_type: str
    source: str
    purpose: str
    launched_at: float
    expected_hours: float
    ended_at: float | None = None


@dataclass
class CostLedger:
    """The servers a run launched, and the spend they imply, against a cap."""

    cap_usd: float
    entries: list[LedgerEntry] = field(default_factory=list)
    fixed_overhead_usd: float = FIXED_OVERHEAD_USD

    def _entry_hours(self, entry: LedgerEntry, now: float) -> float:
        return ((entry.ended_at or now) - entry.launched_at) / 3600

    def spent(self, now: float) -> float:
        """Return what has been spent so far on servers (running ones counted to `now`)."""
        return sum(
            self._entry_hours(e, now) * HOURLY_PRICE_USD[e.instance_type] for e in self.entries
        )

    def spent_by_source(self, source: str, now: float) -> float:
        """Return what one source's servers have cost."""
        return sum(
            self._entry_hours(e, now) * HOURLY_PRICE_USD[e.instance_type]
            for e in self.entries
            if e.source == source
        )

    def projected(self, now: float) -> float:
        """Return spent plus what running servers are expected to still cost, plus overhead."""
        remaining = sum(
            max(e.expected_hours - self._entry_hours(e, now), 0.0)
            * HOURLY_PRICE_USD[e.instance_type]
            for e in self.entries
            if e.ended_at is None
        )
        return self.spent(now) + remaining + self.fixed_overhead_usd

    def check_launch(self, instance_type: str, expected_hours: float, now: float) -> None:
        """Raise `SpendCapExceededError` if launching this server would pass the cap."""
        cost = expected_hours * HOURLY_PRICE_USD[instance_type]
        if self.projected(now) + cost > self.cap_usd:
            raise SpendCapExceededError(
                f"launching {instance_type} for about {expected_hours:.1f} h would take the "
                f"projected spend to ${self.projected(now) + cost:.2f}, over the "
                f"${self.cap_usd:.2f} cap"
            )

    def record_launch(self, entry: LedgerEntry) -> None:
        """Add a launched server."""
        self.entries.append(entry)

    def record_end(self, instance_id: str, now: float) -> None:
        """Mark a server as ended."""
        for entry in self.entries:
            if entry.instance_id == instance_id and entry.ended_at is None:
                entry.ended_at = now

    def to_json(self) -> str:
        """Return the ledger as JSON text."""
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, text: str) -> CostLedger:
        """Rebuild a ledger from `to_json`'s text."""
        data = json.loads(text)
        return cls(
            cap_usd=data["cap_usd"],
            entries=[LedgerEntry(**e) for e in data["entries"]],
            fixed_overhead_usd=data["fixed_overhead_usd"],
        )


@dataclass
class SourceStatus:
    """Where one source is: its stage, how many shards are done at each step, and problems."""

    stage: str = "waiting"
    shards_total: int = 0
    shards_fetched: int = 0
    shards_enriched: int = 0
    shards_scored: int = 0
    errors: list[str] = field(default_factory=list)


class RunStatus:
    """The run's progress, safe to update from several threads and written to the bucket."""

    def __init__(self, store: RunStore, ledger: CostLedger, sources: list[str]) -> None:
        self._store = store
        self._ledger = ledger
        self._lock = threading.Lock()
        self.sources = {name: SourceStatus() for name in sources}

    def update(self, source: str, **fields: Any) -> None:
        """Set fields on one source's status."""
        with self._lock:
            for name, value in fields.items():
                setattr(self.sources[source], name, value)

    def add_error(self, source: str, message: str) -> None:
        """Record an error message (kept to the last 20 per source)."""
        with self._lock:
            errors = self.sources[source].errors
            errors.append(f"{datetime.now(UTC).isoformat(timespec='seconds')} {message}")
            del errors[:-20]

    def write(self, now: float) -> None:
        """Write `status.json` and the ledger to the run bucket."""
        with self._lock:
            payload = {
                "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "spent_usd": round(self._ledger.spent(now), 2),
                "projected_usd": round(self._ledger.projected(now), 2),
                "cap_usd": self._ledger.cap_usd,
                "sources": {name: asdict(status) for name, status in self.sources.items()},
            }
        self._store.write_bytes(json.dumps(payload, indent=1).encode(), STATUS_KEY)
        self._store.write_bytes(self._ledger.to_json().encode(), LEDGER_KEY)


class Alerter:
    """Send an email through the run's SNS topic; print instead when there is no topic."""

    def __init__(self, topic_arn: str | None, known_secrets: list[str]) -> None:
        self._topic_arn = topic_arn
        self._known_secrets = known_secrets
        self._sns: Any = boto3.client("sns", region_name="us-east-1") if topic_arn else None

    def send(self, subject: str, message: str) -> None:
        """Publish an alert (redacted; the subject is cut to SNS's 100-character limit)."""
        safe_subject = run_secrets.redact(subject, self._known_secrets)[:100]
        safe_message = run_secrets.redact(message, self._known_secrets)
        print(f"ALERT {safe_subject}: {safe_message}", flush=True)
        if self._sns is not None:
            self._sns.publish(
                TopicArn=self._topic_arn, Subject=safe_subject, Message=safe_message
            )
