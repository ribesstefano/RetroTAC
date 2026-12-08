"""TOML-driven configuration for molecule/route chemistry scoring.

Single source of truth for which scores are enabled and their hyperparameters,
read from ``config/scoring_config.toml``. Shared by
``scripts/chem_mol_scoring/molecule_scores.py`` and
``scripts/chem_route_scoring/route_scores.py`` so both CLIs stay in sync
without duplicating flags.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class SAScoreConfig:
    enabled: bool = True


@dataclass
class NPScoreConfig:
    enabled: bool = True


@dataclass
class QEDConfig:
    enabled: bool = True


@dataclass
class DescriptorsConfig:
    enabled: bool = True
    names: List[str] = field(default_factory=list)


@dataclass
class SCScoreConfig:
    enabled: bool = True
    weights_path: str = ""
    fp_radius: int = 2
    fp_length: int = 1024
    score_scale: float = 5.0


@dataclass
class RAscoreConfig:
    enabled: bool = True
    model_path: str = ""
    fp_radius: int = 3
    fp_length: int = 2048


@dataclass
class RouteStructuralConfig:
    enabled: bool = True


@dataclass
class RouteHacWeightedConfig:
    enabled: bool = True
    alpha: float = 0.95
    max_route_length: int = 20


@dataclass
class RouteAggregationConfig:
    enabled: bool = True
    methods: List[str] = field(default_factory=lambda: ["mean", "median", "min", "max", "std"])
    groups: List[str] = field(default_factory=lambda: ["all"])


@dataclass
class ScoringConfig:
    """Fully-resolved scoring configuration: one field per TOML section."""
    sa_score: SAScoreConfig = field(default_factory=SAScoreConfig)
    np_score: NPScoreConfig = field(default_factory=NPScoreConfig)
    qed: QEDConfig = field(default_factory=QEDConfig)
    descriptors: DescriptorsConfig = field(default_factory=DescriptorsConfig)
    scscore: SCScoreConfig = field(default_factory=SCScoreConfig)
    rascore: RAscoreConfig = field(default_factory=RAscoreConfig)
    route_structural: RouteStructuralConfig = field(default_factory=RouteStructuralConfig)
    route_hac_weighted: RouteHacWeightedConfig = field(default_factory=RouteHacWeightedConfig)
    route_aggregation: RouteAggregationConfig = field(default_factory=RouteAggregationConfig)


def load_scoring_config(path: Path) -> ScoringConfig:
    """Parse the scoring TOML into a `ScoringConfig`.

    Args:
        path: Path to a TOML file shaped like ``config/scoring_config.toml``,
            with ``[rule_based.*]``, ``[ai_based.*]``, and ``[route.*]`` tables.

    Returns:
        Populated ScoringConfig. Sections or keys absent from the file fall
        back to each dataclass field's default, so a minimal or partial TOML
        is valid input.
    """
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)

    rule_based = raw.get("rule_based", {})
    ai_based = raw.get("ai_based", {})
    route = raw.get("route", {})

    return ScoringConfig(
        sa_score=SAScoreConfig(**rule_based.get("sa_score", {})),
        np_score=NPScoreConfig(**rule_based.get("np_score", {})),
        qed=QEDConfig(**rule_based.get("qed", {})),
        descriptors=DescriptorsConfig(**rule_based.get("descriptors", {})),
        scscore=SCScoreConfig(**ai_based.get("scscore", {})),
        rascore=RAscoreConfig(**ai_based.get("rascore", {})),
        route_structural=RouteStructuralConfig(**route.get("structural", {})),
        route_hac_weighted=RouteHacWeightedConfig(**route.get("hac_weighted", {})),
        route_aggregation=RouteAggregationConfig(**route.get("aggregation", {})),
    )
