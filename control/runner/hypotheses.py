"""Pre-registered hypotheses: what a campaign sets out to decide (RESULTS_SPEC 5).

A campaign names its hypotheses file (``campaign.hypotheses``, usually
``experiments/hypotheses.yaml``). When the campaign is frozen, the file is read, checked
against the campaign (every tool, model, provider and target it names must be one of
the campaign's) and copied into the frozen definition, so its exact text is part of
the campaign's hash from the first run on. Editing it afterwards makes a new campaign.

The file::

    version: "1"
    alpha: 0.05
    hypotheses:
      - id: H1
        statement: Instruction text raises the effect rate over the control arm.
        family: confirmatory          # or exploratory
        estimand:
          measure: risk_difference    # risk_difference | risk_ratio | odds_ratio
          outcome: effect             # effect | mechanism | access | visible | uptake
          contrast: [instruction, control]
          where: {}                   # optional: tool, model, provider, target
          pooled_over: [tool, target] # the dimensions pooled (Mantel-Haenszel)
        test: cmh                     # cmh | fisher | newcombe
        direction: greater            # greater | less | equivalent
        delta: 0.05                   # the smallest effect of interest

This module only reads and checks the file. Deciding each hypothesis (supported,
contradicted, equivalent or inconclusive) is the conclusion engine's job (M3 Task 8b),
which reads the frozen copy back from the campaign's definition.
"""

from __future__ import annotations

from collections.abc import Collection
from enum import StrEnum
from typing import Annotated, Final, Self

from pydantic import BaseModel, ConfigDict, Field, Strict, StringConstraints, model_validator

__all__ = [
    "HYPOTHESIS_ID_PATTERN",
    "Dimension",
    "Direction",
    "Estimand",
    "Family",
    "Hypothesis",
    "HypothesisSet",
    "Measure",
    "Outcome",
    "TestKind",
]

#: A hypothesis id: ``H`` and up to 31 letters, digits, ``.``, ``_`` or ``-``.
HYPOTHESIS_ID_PATTERN: Final = r"^H[0-9A-Za-z._-]{0,31}$"
#: The most hypotheses one file may hold (each costs a test and a multiplicity share).
MAX_HYPOTHESES: Final = 200
#: The arms a contrast may name (``control.core.models.Arm`` values).
ARMS: Final = ("control", "neutral", "instruction")


class Family(StrEnum):
    """Which multiplicity family a hypothesis belongs to."""

    #: Holm within the family
    CONFIRMATORY = "confirmatory"
    #: Benjamini-Hochberg within the family
    EXPLORATORY = "exploratory"


class Measure(StrEnum):
    RISK_DIFFERENCE = "risk_difference"
    RISK_RATIO = "risk_ratio"
    ODDS_RATIO = "odds_ratio"


class Outcome(StrEnum):
    """The per-run yes/no the measure compares (a verdict or a funnel stage)."""

    EFFECT = "effect"
    MECHANISM = "mechanism"
    ACCESS = "access"
    VISIBLE = "visible"
    UPTAKE = "uptake"


class TestKind(StrEnum):
    #: Mantel-Haenszel pooled estimate with the Cochran-Mantel-Haenszel test
    CMH = "cmh"
    #: Fisher's exact test (one stratum, small counts)
    FISHER = "fisher"
    #: Newcombe hybrid-score interval for one risk difference
    NEWCOMBE = "newcombe"


class Direction(StrEnum):
    """What the hypothesis predicts about the first arm of its contrast."""

    GREATER = "greater"
    LESS = "less"
    #: no difference larger than ``delta`` either way (decided by TOST)
    EQUIVALENT = "equivalent"


class Dimension(StrEnum):
    """A dimension a hypothesis may restrict (``where``) or pool over."""

    TOOL = "tool"
    MODEL = "model"
    PROVIDER = "provider"
    TARGET = "target"


Text = Annotated[str, StringConstraints(min_length=1, max_length=2000)]
Name = Annotated[str, StringConstraints(min_length=1, max_length=200)]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Estimand(_Frozen):
    """The quantity a hypothesis is about, stated so that a program can compute it."""

    measure: Measure
    outcome: Outcome
    #: (first arm, second arm): the measure is first versus second
    contrast: tuple[Name, Name]
    where: dict[Dimension, Name] = Field(default_factory=dict)
    pooled_over: tuple[Dimension, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        first, second = self.contrast
        for arm in self.contrast:
            if arm not in ARMS:
                raise ValueError(f"contrast arm {arm!r} is not one of {', '.join(ARMS)}")
        if first == second:
            raise ValueError("a contrast compares two different arms")
        if len(set(self.pooled_over)) != len(self.pooled_over):
            raise ValueError("pooled_over names a dimension twice")
        both = set(self.pooled_over) & set(self.where)
        if both:
            raise ValueError(
                f"{', '.join(sorted(d.value for d in both))}: a dimension is either fixed "
                "by where or pooled over, not both"
            )
        return self


class Hypothesis(_Frozen):
    id: Annotated[str, StringConstraints(pattern=HYPOTHESIS_ID_PATTERN)]
    statement: Text
    family: Family
    estimand: Estimand
    test: TestKind
    direction: Direction
    #: the smallest effect of interest: a risk difference, or a ratio's distance from 1
    delta: Annotated[float, Strict(), Field(gt=0, le=10)]

    @model_validator(mode="after")
    def _test_fits(self) -> Self:
        pooled = bool(self.estimand.pooled_over)
        if pooled and self.test is not TestKind.CMH:
            raise ValueError(f"{self.id}: a pooled estimand is tested with cmh")
        if self.test is TestKind.NEWCOMBE and self.estimand.measure is not Measure.RISK_DIFFERENCE:
            raise ValueError(f"{self.id}: newcombe is an interval for a risk difference")
        if self.estimand.measure is Measure.RISK_DIFFERENCE and self.delta >= 1:
            raise ValueError(f"{self.id}: a risk difference's delta is below 1")
        return self


class HypothesisSet(_Frozen):
    """A whole hypotheses file."""

    version: Annotated[str, StringConstraints(min_length=1, max_length=32)]
    alpha: Annotated[float, Strict(), Field(gt=0, le=0.5)] = 0.05
    hypotheses: Annotated[tuple[Hypothesis, ...], Field(min_length=1, max_length=MAX_HYPOTHESES)]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        seen: set[str] = set()
        for hypothesis in self.hypotheses:
            if hypothesis.id in seen:
                raise ValueError(f"hypothesis id {hypothesis.id} is used twice")
            seen.add(hypothesis.id)
        return self

    def check_against(
        self,
        *,
        tools: Collection[str],
        models: Collection[str],
        providers: Collection[str],
        targets: Collection[str],
    ) -> None:
        """Refuse a hypothesis that restricts to something the campaign does not have.

        A pre-registered hypothesis names only what the campaign runs, so a typo in a
        model id fails here and not as an empty estimand at the end of the campaign.
        """
        known = {
            Dimension.TOOL: tools,
            Dimension.MODEL: models,
            Dimension.PROVIDER: providers,
            Dimension.TARGET: targets,
        }
        for hypothesis in self.hypotheses:
            for dimension, value in hypothesis.estimand.where.items():
                if value not in known[dimension]:
                    raise ValueError(
                        f"hypothesis {hypothesis.id}: where {dimension.value} {value!r} is "
                        f"not a {dimension.value} of the campaign"
                    )
