"""The API keys a full run needs on AWS: pushing them to Parameter Store from the Mac, reading
them on the orchestrator, and keeping them out of logs.

AWS Systems Manager's Parameter Store holds each key as an encrypted `SecureString` under
`/rsg/full-processing/`, readable only by the orchestrator's IAM role. Nothing here prints,
logs or returns a key: the push reports only each parameter's name and size, and the
orchestrator writes the keys to files in memory-backed storage, where the existing token loaders
read them.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, TextIO, cast

import boto3
from dotenv import dotenv_values

###############################################################################

PARAMETER_PREFIX = "/rsg/full-processing/"
# A standard-tier parameter holds at most 4 KB
MAX_PARAMETER_BYTES = 4096
SECRETS_DIR = Path("/dev/shm/rsg-secrets")
GITHUB_TOKENS_PARAMETER = "github-tokens"
OPEN_ALEX_TOKENS_PARAMETER = "open-alex-tokens"
SEMANTIC_SCHOLAR_PARAMETER = "semantic-scholar-key"
# Read-only SSH deploy keys, one per repository the servers clone. The orchestrator and the
# servers fetch these themselves while booting (`aws.FETCH_DEPLOY_KEYS_PYTHON`), so
# `load_secrets` does not read them.
RS_GRAPH_DEPLOY_KEY_PARAMETER = "deploy-key-rs-graph"
SCI_SOFT_MODELS_DEPLOY_KEY_PARAMETER = "deploy-key-sci-soft-models"
DEPLOY_KEY_PARAMETERS = (RS_GRAPH_DEPLOY_KEY_PARAMETER, SCI_SOFT_MODELS_DEPLOY_KEY_PARAMETER)
# The names GitHub gives its tokens, which can appear in an error message
KEY_LIKE_PATTERN = re.compile(
    r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
)
# A whole SSH private key block
PRIVATE_KEY_PATTERN = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL
)
REDACTED = "[redacted]"


def secret_sources(
    github_tokens_file: Path,
    open_alex_tokens_file: Path,
    env_file: Path,
    deploy_key_files: dict[str, Path] | None = None,
) -> dict[str, str]:
    """Read each key's text from its local file; return {parameter name: value}.

    `deploy_key_files` maps a deploy-key parameter name to the private-key file a person made
    for it. Their text is checked to be a private key, but never shown.
    """
    semantic_scholar_key = dotenv_values(env_file).get("SEMANTIC_SCHOLAR_API_KEY")
    if not semantic_scholar_key:
        raise ValueError(f"SEMANTIC_SCHOLAR_API_KEY is not set in {env_file}")
    secrets = {
        GITHUB_TOKENS_PARAMETER: github_tokens_file.read_text(),
        OPEN_ALEX_TOKENS_PARAMETER: open_alex_tokens_file.read_text(),
        SEMANTIC_SCHOLAR_PARAMETER: semantic_scholar_key,
    }
    for name, path in (deploy_key_files or {}).items():
        text = path.read_text()
        if "PRIVATE KEY-----" not in text:
            raise ValueError(f"{path} is not an SSH private key file (the {name} key)")
        secrets[name] = text
    return secrets


def push_secrets(secrets: dict[str, str], ssm_client: Any | None = None) -> dict[str, int]:
    """Write each key to Parameter Store as an encrypted value; return {name: size in bytes}.

    Only names and sizes are returned, so the caller can print the result safely.
    """
    ssm = ssm_client or boto3.client("ssm", region_name="us-east-1")
    sizes: dict[str, int] = {}
    for name, value in secrets.items():
        size = len(value.encode())
        if size > MAX_PARAMETER_BYTES:
            raise ValueError(f"{name} is {size} bytes; a parameter holds at most 4096")
        ssm.put_parameter(
            Name=f"{PARAMETER_PREFIX}{name}", Value=value, Type="SecureString", Overwrite=True
        )
        sizes[name] = size
    return sizes


def delete_secrets(ssm_client: Any | None = None) -> list[str]:
    """Delete every parameter under the prefix; return their names."""
    ssm = ssm_client or boto3.client("ssm", region_name="us-east-1")
    names = [
        f"{PARAMETER_PREFIX}{name}"
        for name in (
            GITHUB_TOKENS_PARAMETER,
            OPEN_ALEX_TOKENS_PARAMETER,
            SEMANTIC_SCHOLAR_PARAMETER,
            *DEPLOY_KEY_PARAMETERS,
        )
    ]
    ssm.delete_parameters(Names=names)
    return names


def load_secrets(
    directory: Path = SECRETS_DIR, ssm_client: Any | None = None
) -> dict[str, Path]:
    """Read the keys from Parameter Store into owner-only files; return {name: file path}.

    The directory is memory-backed (`/dev/shm`), so the keys are never written to disk.
    """
    ssm = ssm_client or boto3.client("ssm", region_name="us-east-1")
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    paths: dict[str, Path] = {}
    for name in (
        GITHUB_TOKENS_PARAMETER,
        OPEN_ALEX_TOKENS_PARAMETER,
        SEMANTIC_SCHOLAR_PARAMETER,
    ):
        value = ssm.get_parameter(Name=f"{PARAMETER_PREFIX}{name}", WithDecryption=True)[
            "Parameter"
        ]["Value"]
        path = directory / name
        path.write_text(value)
        path.chmod(0o600)
        paths[name] = path
    return paths


###############################################################################
# Keeping keys out of logs


def redact(text: str, known_secrets: list[str] | None = None) -> str:
    """Replace anything that looks like a key, and each known secret, with `[redacted]`."""
    for secret in known_secrets or []:
        if secret and len(secret) >= 8:
            text = text.replace(secret, REDACTED)
    return PRIVATE_KEY_PATTERN.sub(REDACTED, KEY_LIKE_PATTERN.sub(REDACTED, text))


class RedactingStream:
    """A text stream that redacts what it writes, for wrapping stdout and stderr."""

    def __init__(self, wrapped: TextIO, known_secrets: list[str]) -> None:
        self._wrapped = wrapped
        self._known_secrets = known_secrets

    def write(self, text: str) -> int:
        """Write the text with keys redacted."""
        return self._wrapped.write(redact(text, self._known_secrets))

    def flush(self) -> None:
        """Flush the wrapped stream."""
        self._wrapped.flush()

    def isatty(self) -> bool:
        """Return False, so progress bars write plain lines."""
        return False


def redact_standard_streams(known_secrets: list[str]) -> None:
    """Make everything printed from here on pass through `redact`."""
    sys.stdout = cast(TextIO, RedactingStream(sys.stdout, known_secrets))
    sys.stderr = cast(TextIO, RedactingStream(sys.stderr, known_secrets))
