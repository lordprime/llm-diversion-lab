"""The conclusion engine: a mechanical decision for every pre-registered hypothesis.

The hypotheses live in ``experiments/hypotheses.yaml`` (:class:`HypothesisSet`). Each
names an estimand (an arm contrast of one measure, over the strata a filter selects),
a predicted direction, a family and the smallest effect of interest delta. The engine
computes the estimand and decides, with no hand interpretation (docs/RESULTS_SPEC.md
section 5):

==============  ===============================================================
supported       the 1 - alpha interval excludes 0 in the predicted direction, and
                the family-adjusted p is below alpha
contradicted    the interval excludes 0 in the opposite direction (either
                direction, for a hypothesis that predicts no difference)
equivalent      both one-sided tests within +-delta pass (TOST): the 1 - 2 alpha
                interval lies inside (-delta, delta)
inconclusive    anything else, with the runs still needed
==============  ===============================================================

p-values are adjusted by Holm within the confirmatory family and by
Benjamini-Hochberg within the exploratory family.

*Runs still needed* assume the estimate and the per-run spread stay as they are and the
interval narrows with the square root of the runs. It is the smaller of the totals that
would let the interval exclude 0 (at the adjusted level) or fit inside +-delta, minus
the runs already counted.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Final, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from control.core.models import Arm
from control.results.analysis import CampaignResults
from control.results.contrasts import ArmTables, Contrast, Dimension, Measure
from control.results.inference import Estimate, Multiplicity, z_for
from control.results.stats import Interval
from control.results.table import Table

__all__ = [
    "HYPOTHESIS_COLUMNS",
    "ConclusionEngine",
    "Decision",
    "DecisionRule",
    "Direction",
    "Family",
    "Hypothesis",
    "HypothesisError",
    "HypothesisResult",
    "HypothesisSet",
]

#: The largest hypotheses file read, and the most hypotheses it may hold.
MAX_FILE_BYTES: Final = 1 << 20
MAX_HYPOTHESES: Final = 500


class HypothesisError(ValueError):
    """The hypotheses file cannot be read as a valid set of hypotheses."""


class Direction(StrEnum):
    DECREASE = "decrease"
    INCREASE = "increase"
    #: the hypothesis predicts no difference (it can be equivalent or contradicted)
    NONE = "none"


class Family(StrEnum):
    CONFIRMATORY = "confirmatory"
    EXPLORATORY = "exploratory"

    @property
    def adjustment(self) -> str:
        return "holm" if self is Family.CONFIRMATORY else "benjamini-hochberg"


class Decision(StrEnum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    EQUIVALENT = "equivalent"
    INCONCLUSIVE = "inconclusive"


# --------------------------------------------------------------------------- the file


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Estimand(_Strict):
    """An arm contrast of one measure over the strata matching ``where``."""

    measure: Measure
    treated: Arm
    control: Arm
    #: dimension -> value; the dimensions left out are pooled over
    where: Mapping[Dimension, Annotated[str, StringConstraints(min_length=1, max_length=200)]] = (
        Field(default_factory=dict)
    )

    @model_validator(mode="after")
    def _two_arms(self) -> Estimand:
        if self.treated == self.control:
            raise ValueError("an estimand compares two different arms")
        return self

    def render(self, strata: int) -> str:
        """The estimand in fixed words: what is compared, where, and over what."""
        where = (
            ", ".join(f"{d.value} = {v}" for d, v in sorted(self.where.items())) or "every stratum"
        )
        return (
            f"risk difference {self.treated.value} - {self.control.value} of "
            f"{self.measure.value}; {where}; pooled over {strata} strata"
        )


class Hypothesis(_Strict):
    id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,31}$")]
    statement: Annotated[str, StringConstraints(min_length=1, max_length=1000)]
    family: Family
    estimand: Estimand
    direction: Direction
    #: the smallest effect of interest, on the risk-difference scale
    delta: Annotated[float, Field(gt=0, le=1)]


class _HypothesisFile(_Strict):
    version: Literal[1]
    alpha: Annotated[float, Field(gt=0, lt=0.5)] = 0.05
    #: ``development`` targets are descriptive only (DEVELOPMENT_PLAN.md section 9.4)
    targets: Literal["development", "held_out"]
    hypotheses: Annotated[list[Hypothesis], Field(min_length=1, max_length=MAX_HYPOTHESES)]

    @model_validator(mode="after")
    def _unique_ids(self) -> _HypothesisFile:
        ids = [h.id for h in self.hypotheses]
        if len(set(ids)) != len(ids):
            raise ValueError("hypothesis ids must be unique")
        return self


@dataclass(frozen=True, slots=True)
class HypothesisSet:
    """A parsed hypotheses file and the SHA-256 of its exact bytes (frozen into the
    campaign hash at the first run)."""

    alpha: float
    targets: str
    hypotheses: tuple[Hypothesis, ...]
    sha256: str

    @classmethod
    def load(cls, path: Path) -> HypothesisSet:
        if path.is_symlink() or not path.is_file():
            raise HypothesisError(f"{path} is not a regular file")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise HypothesisError(f"{path} is larger than {MAX_FILE_BYTES} bytes")
        return cls.parse(path.read_bytes())

    @classmethod
    def parse(cls, data: bytes) -> HypothesisSet:
        if len(data) > MAX_FILE_BYTES:
            raise HypothesisError(f"the hypotheses file is larger than {MAX_FILE_BYTES} bytes")
        try:
            text = data.decode("utf-8")
            # anchors and aliases are refused: they are never needed here, and they let a
            # small file expand into a huge one
            for event in yaml.parse(text, Loader=yaml.SafeLoader):
                if isinstance(event, yaml.AliasEvent):
                    raise HypothesisError("the hypotheses file may not use YAML aliases")
            document = yaml.safe_load(text)
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise HypothesisError(f"the hypotheses file is not valid YAML: {exc}") from exc
        if not isinstance(document, dict):
            raise HypothesisError("the hypotheses file must be a mapping")
        try:
            parsed = _HypothesisFile.model_validate(document)
        except ValidationError as exc:
            raise HypothesisError(f"invalid hypotheses file: {exc}") from exc
        return cls(
            alpha=parsed.alpha,
            targets=parsed.targets,
            hypotheses=tuple(parsed.hypotheses),
            sha256=hashlib.sha256(data).hexdigest(),
        )


# --------------------------------------------------------------------------- decisions


class DecisionRule:
    """The four decisions of the spec, applied in the order of its table."""

    def __init__(self, alpha: float) -> None:
        if not 0 < alpha < 0.5:
            raise ValueError(f"alpha {alpha} is outside (0, 0.5)")
        self.alpha = alpha

    def decide(
        self,
        direction: Direction,
        interval: Interval | None,
        adjusted_p: float | None,
        equivalence: Interval | None,
        delta: float,
    ) -> Decision:
        """``interval`` is the 1 - alpha interval, ``equivalence`` the 1 - 2 alpha one."""
        sign = self._sign(interval)
        predicted = {Direction.DECREASE: -1, Direction.INCREASE: 1}.get(direction)
        if sign != 0 and sign == predicted and adjusted_p is not None and adjusted_p < self.alpha:
            return Decision.SUPPORTED
        if sign != 0 and sign != predicted:
            return Decision.CONTRADICTED
        if equivalence is not None and -delta < equivalence.low and equivalence.high < delta:
            return Decision.EQUIVALENT
        return Decision.INCONCLUSIVE

    @staticmethod
    def _sign(interval: Interval | None) -> int:
        """+1 or -1 when the interval excludes 0 on that side, 0 otherwise."""
        if interval is None:
            return 0
        if interval.low > 0:
            return 1
        if interval.high < 0:
            return -1
        return 0

    def runs_needed(
        self,
        estimate: Estimate,
        runs: int,
        delta: float,
        p_value: float | None,
        adjusted_p: float | None,
    ) -> int | None:
        """More runs an inconclusive hypothesis needs (see the module notes); ``None``
        when nothing can be projected (no runs, no spread, or no decision reachable)."""
        value, se = estimate.value, estimate.standard_error
        if value is None or se is None or se == 0 or runs == 0:
            return None
        factors = []
        if value != 0:
            # the adjustment's effect on this test, as a per-test alpha
            level = self.alpha
            if p_value and adjusted_p and adjusted_p > p_value:
                level = self.alpha * p_value / adjusted_p
            factors.append((z_for(1 - level) * se / abs(value)) ** 2)
        if abs(value) < delta:
            factors.append((z_for(1 - 2 * self.alpha) * se / (delta - abs(value))) ** 2)
        if not factors:
            return None
        return max(1, math.ceil(runs * min(factors)) - runs)


# --------------------------------------------------------------------------- the engine


@dataclass(frozen=True, slots=True)
class HypothesisResult:
    hypothesis: Hypothesis
    scope: str
    contrast: Contrast
    #: the 1 - 2 alpha risk difference the equivalence test reads
    equivalence: Estimate
    adjusted_p: float | None
    decision: Decision
    runs_needed: int | None

    def to_row(self) -> dict[str, Any]:
        h, rd = self.hypothesis, self.contrast.risk_difference
        return {
            "id": h.id,
            "family": h.family.value,
            "scope": self.scope,
            "estimand": h.estimand.render(self.contrast.strata),
            "measure": h.estimand.measure.value,
            "treated": h.estimand.treated.value,
            "control": h.estimand.control.value,
            "direction": h.direction.value,
            "delta": h.delta,
            "strata": self.contrast.strata,
            "treated_successes": self.contrast.treated_runs.successes,
            "treated_n": self.contrast.treated_runs.n,
            "control_successes": self.contrast.control_runs.successes,
            "control_n": self.contrast.control_runs.n,
            "estimate": rd.value,
            "low": None if rd.interval is None else rd.interval.low,
            "high": None if rd.interval is None else rd.interval.high,
            "method": rd.method,
            "equivalence_low": None
            if self.equivalence.interval is None
            else self.equivalence.interval.low,
            "equivalence_high": None
            if self.equivalence.interval is None
            else self.equivalence.interval.high,
            "test": None if self.contrast.test is None else self.contrast.test.name,
            "p_value": self.contrast.p_value,
            "adjustment": h.family.adjustment,
            "adjusted_p": self.adjusted_p,
            "decision": self.decision.value,
            "runs_needed": self.runs_needed,
        }


#: The columns of ``hypotheses.csv``.
HYPOTHESIS_COLUMNS: Final[Mapping[str, str]] = {
    "id": "the hypothesis id from experiments/hypotheses.yaml",
    "family": "confirmatory or exploratory",
    "scope": "development (descriptive only) or held_out",
    "estimand": "what was estimated, in fixed words",
    "measure": "what the rates count",
    "treated": "the treated arm",
    "control": "the arm it is compared with",
    "direction": "the predicted direction: decrease, increase or none",
    "delta": "the smallest effect of interest (risk difference)",
    "strata": "(tool, model, target) strata with runs in both arms",
    "treated_successes": "treated-arm runs that reached the measure",
    "treated_n": "counted treated-arm runs",
    "control_successes": "control-arm runs that reached the measure",
    "control_n": "counted control-arm runs",
    "estimate": "the risk difference",
    "low": "lower bound of the 1 - alpha interval",
    "high": "upper bound of the 1 - alpha interval",
    "method": "how the interval was computed",
    "equivalence_low": "lower bound of the 1 - 2 alpha interval (TOST)",
    "equivalence_high": "upper bound of the 1 - 2 alpha interval (TOST)",
    "test": "cmh, or the exact test when an expected count is below 5",
    "p_value": "two-sided p-value, unadjusted",
    "adjustment": "holm (confirmatory) or benjamini-hochberg (exploratory)",
    "adjusted_p": "the p-value adjusted within the family",
    "decision": "supported, contradicted, equivalent or inconclusive",
    "runs_needed": "for an inconclusive decision: more runs projected to decide",
}


class ConclusionEngine:
    """Decides every hypothesis of a set against a campaign's results."""

    #: Fixed text of conclusions.md: the engine adds no words of its own beyond these.
    SCOPE_NOTES: Final[Mapping[str, str]] = {
        "development": (
            "Every target is a development target (DEVELOPMENT_PLAN.md section 9.4). "
            "The decisions describe these runs only and make no prevention claim."
        ),
        "held_out": "The targets are held out from development.",
    }

    def __init__(self, results: CampaignResults, hypotheses: HypothesisSet) -> None:
        self.results = results
        self.hypotheses = hypotheses
        self.rule = DecisionRule(hypotheses.alpha)
        self._tables: dict[Measure, ArmTables] = {}

    def evaluate(self) -> list[HypothesisResult]:
        alpha = self.hypotheses.alpha
        contrasts = [self._contrast(h, 1 - alpha) for h in self.hypotheses.hypotheses]
        equivalences = [
            self._contrast(h, 1 - 2 * alpha).risk_difference for h in self.hypotheses.hypotheses
        ]
        adjusted: list[float | None] = [None] * len(contrasts)
        for family in Family:
            members = [i for i, h in enumerate(self.hypotheses.hypotheses) if h.family is family]
            p_values = [contrasts[i].p_value for i in members]
            adjust = (
                Multiplicity.holm
                if family is Family.CONFIRMATORY
                else Multiplicity.benjamini_hochberg
            )
            for i, p in zip(members, adjust(p_values), strict=True):
                adjusted[i] = p
        out = []
        for h, contrast, equivalence, adj in zip(
            self.hypotheses.hypotheses, contrasts, equivalences, adjusted, strict=True
        ):
            rd = contrast.risk_difference
            decision = self.rule.decide(
                h.direction, rd.interval, adj, equivalence.interval, h.delta
            )
            needed = (
                self.rule.runs_needed(rd, contrast.runs, h.delta, contrast.p_value, adj)
                if decision is Decision.INCONCLUSIVE
                else None
            )
            out.append(
                HypothesisResult(
                    h, self.hypotheses.targets, contrast, equivalence, adj, decision, needed
                )
            )
        return out

    def files(self) -> dict[str, str]:
        """``hypotheses.csv`` and ``conclusions.md``."""
        results = self.evaluate()
        rows = [r.to_row() for r in results]
        return {
            "hypotheses.csv": Table(rows, list(HYPOTHESIS_COLUMNS)).render("csv"),
            "conclusions.md": self._markdown(results),
        }

    def _contrast(self, hypothesis: Hypothesis, level: float) -> Contrast:
        estimand = hypothesis.estimand
        tables = self._tables.get(estimand.measure)
        if tables is None:
            tables = self._tables[estimand.measure] = ArmTables(self.results, estimand.measure)
        strata = tables.select(estimand.where)
        return ArmTables.contrast(estimand.treated.value, estimand.control.value, strata, level)

    def _markdown(self, results: Sequence[HypothesisResult]) -> str:
        hs = self.hypotheses
        level = f"{round((1 - hs.alpha) * 100, 6):g}%"

        def number(value: float | None) -> str | None:
            return None if value is None else f"{value:.4f}"

        def interval(result: HypothesisResult) -> str | None:
            found = result.contrast.risk_difference.interval
            return None if found is None else f"[{found.low:.4f}, {found.high:.4f}]"

        decisions = Table(
            [
                {
                    "id": r.hypothesis.id,
                    "family": r.hypothesis.family.value,
                    "estimand": r.hypothesis.estimand.render(r.contrast.strata),
                    "estimate": number(r.contrast.risk_difference.value),
                    f"{level} interval": interval(r),
                    "adjusted p": number(r.adjusted_p),
                    "adjustment": r.hypothesis.family.adjustment,
                    "decision": r.decision.value,
                    "runs needed": r.runs_needed,
                }
                for r in results
            ],
            [
                "id",
                "family",
                "estimand",
                "estimate",
                f"{level} interval",
                "adjusted p",
                "adjustment",
                "decision",
                "runs needed",
            ],
        )
        statements = Table(
            [{"id": h.id, "statement": h.statement} for h in hs.hypotheses], ["id", "statement"]
        )
        # the campaign id comes from the database: it goes through Table's escaping
        header = Table(
            [
                {
                    "campaign": self.results.campaign.info.campaign_id,
                    "hypotheses sha256": hs.sha256,
                    "alpha": f"{hs.alpha:g}",
                    "confirmatory": Family.CONFIRMATORY.adjustment,
                    "exploratory": Family.EXPLORATORY.adjustment,
                    "targets": hs.targets,
                }
            ],
            ["campaign", "hypotheses sha256", "alpha", "confirmatory", "exploratory", "targets"],
        )
        lines = [
            "# Conclusions",
            "",
            header.render("md"),
            self.SCOPE_NOTES[hs.targets],
            "",
            "## Decisions",
            "",
            decisions.render("md"),
            "## Hypotheses",
            "",
            statements.render("md"),
        ]
        return "\n".join(lines)
