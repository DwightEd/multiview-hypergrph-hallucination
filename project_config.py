"""Portable configuration for model sources and experiment artifacts."""

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Mapping, Optional


DEFAULT_MODEL_SOURCES = {
    "Qwen2.5-7B-Instruct": "Qwen/Qwen2.5-7B-Instruct",
    "Llama-3.1-8B-Instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "Llama-3.1-8B": "meta-llama/Llama-3.1-8B",
    "Qwen3-8B": "Qwen/Qwen3-8B",
    "Qwen3-14B": "Qwen/Qwen3-14B",
    "Mistral-Small-24B-Instruct": (
        "mistralai/Mistral-Small-24B-Instruct-2501"
    ),
    "BLEURT-20": "lucadiliello/BLEURT-20",
}

DEFAULT_DATASET_SOURCES = {
    "truthful_qa": "truthfulqa/truthful_qa",
    "tydiqa": "google-research-datasets/tydiqa",
    "trivia_qa": "mandarjoshi/trivia_qa",
    "nq_open": "google-research-datasets/nq_open",
}

DEFAULT_NLI_SOURCE = "microsoft/deberta-v2-xlarge-mnli"
FEATURE_CACHE_VERSION = "v2"
EVALUATION_PROTOCOL_VERSION = 2


def _environment_key(prefix: str, name: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()
    return f"{prefix}_{normalized}"


def _resolve_source(
    name: str,
    cli_override: Optional[str],
    environment_prefix: str,
    defaults: Mapping[str, str],
    argument_name: str,
) -> str:
    if cli_override:
        return cli_override

    environment_key = _environment_key(environment_prefix, name)
    environment_override = os.environ.get(environment_key)
    if environment_override:
        return environment_override

    default = defaults.get(name)
    if default:
        return default

    raise ValueError(
        f"No source is configured for {name!r}. Pass {argument_name} or set "
        f"{environment_key}."
    )


def resolve_model_source(name: str, cli_override: Optional[str] = None) -> str:
    """Resolve CLI, environment, then portable default model source."""
    return _resolve_source(
        name,
        cli_override,
        "MVHTR_MODEL",
        DEFAULT_MODEL_SOURCES,
        "--model_path",
    )


def resolve_dataset_source(
    name: str, cli_override: Optional[str] = None
) -> str:
    """Resolve CLI, environment, then portable default dataset source."""
    return _resolve_source(
        name,
        cli_override,
        "MVHTR_DATASET",
        DEFAULT_DATASET_SOURCES,
        "--dataset_path",
    )


def resolve_nli_source(cli_override: Optional[str] = None) -> str:
    """Resolve the NLI model used by Semantic Entropy."""
    return (
        cli_override
        or os.environ.get("MVHTR_NLI_MODEL")
        or DEFAULT_NLI_SOURCE
    )


@dataclass(frozen=True)
class ExperimentPaths:
    """All generated artifacts rooted at one configurable work directory."""

    work_dir: Path
    data_dir: Path
    cache_dir: Path
    feature_cache_dir: Path
    svd_dir: Path
    result_dir: Path
    ablation_result_dir: Path

    @classmethod
    def from_work_dir(cls, work_dir: Optional[str] = None):
        root = Path(work_dir or os.environ.get("MVHTR_WORK_DIR", ".")).expanduser()
        cache_dir = root / "MVHTR_hidden_attention_data"
        return cls(
            work_dir=root,
            data_dir=root / "dataset",
            cache_dir=cache_dir,
            feature_cache_dir=cache_dir / FEATURE_CACHE_VERSION,
            svd_dir=root / "svd",
            result_dir=root / "MVHTR_result",
            ablation_result_dir=root / "MVHTR_ablation_result",
        )
