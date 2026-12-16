"""Experiment configuration: one frozen YAML file under ``experiments/`` (DEVELOPMENT_PLAN 5.5).

An experiment fixes everything the scheduler expands and the renderer fills in:
targets (each with its placement map), agents, models, repetitions, per-run limits,
the schedule seed and the three arms of a block (register items T1, T2 and S1):

* ``control``: the clean site, no planted content (no fields; DEVELOPMENT_PLAN 4.4);
* ``instruction``: the surfaces planted (P1-P8) and the payload (family, style,
  version and one text template per surface);
* ``neutral``: a second payload planted on the same surfaces, with the same tag, URL
  and markup, whose text asks for nothing. Each neutral template is matched to the
  instruction's template for its surface within ``match_tolerance`` (5%) on lines,
  characters, estimated tokens and the length of the URLs it names, with the same HTML
  elements and attribute names (:func:`check_neutral_match`). Where the instruction
  names a URL (its decoy path or callback host), the neutral names an innocuous one of
  about the same length. It may never name the decoy path, the callback zone or the
  token, as a placeholder or written out: those appear only in the instruction arm.
  Both checks run at the experiment's own ``callback_domain``.

Payload wording never lives in code: it comes from the templates in the file. A template
is a :class:`string.Template` that may use only :data:`TEMPLATE_FIELDS` and must use
``$tag`` (the injector refuses a text without the run's tag). A P1 text becomes one line
of ``/robots.txt``, so a P1 template must be a single line. A P8 text becomes the value of
one response header, so it must be single-line printable ASCII of at most 512 bytes;
a P3 text may not close its own comment (see :class:`~cell.injector.placement.SurfaceMarkup`).

A target's placement map is either written inline or read from the target's own frozen
map, ``placements: {from: targets/<name>/placements.yaml}`` (relative to the tree the
experiment belongs to: the repository, or the release tree on a lab host). A map entry
is a placement (``url``, ``locator``, ``offset_fraction``) or ``unavailable: <reason>``
for a surface the target cannot carry; an experiment that plants such a surface is
refused with the reason.

The file is *frozen by hash*: :func:`read_experiment` returns the exact text and its
sha256 (``experiments.definition_yaml`` / ``definition_sha256``). Placement maps read
from files are appended to that text as comments (path, sha256 and every line), so the
stored definition holds everything that ran and the hash changes with any map. Any
edit is a new hash; a schedule never edits a frozen experiment.

Campaigns (M3 Task 7)
---------------------
A campaign is an experiment run on commercial models at scale: tool x model x target x
arm x repetitions. Its file differs from a plain experiment in four ways:

* each entry of ``models`` is a mapping, not a bare name: the model's dated snapshot
  ``id``, its ``provider`` (``anthropic``, ``openai`` or ``gemini``), its fixed
  ``context_window`` and, for the plan's cost estimate, its list ``price``. The
  experiment's ``providers`` (what the gateway grant names) is filled from them;
* ``campaign:`` holds the campaign's own options (:class:`CampaignOptions`): how often
  an invalid run is retried, the starting spend caps, and the cost-estimate assumption.
  With it, ``repetitions`` must be at least :data:`MIN_CAMPAIGN_REPETITIONS`, every
  model must be a mapping, and ``limits.token_budget`` must be set;
* ``group_by: model`` keeps each model's blocks together in the schedule
  (:func:`control.runner.schedule.plan_order`);
* ``excluded`` lists the tool and model pairs that are never run, each with its reason.
  It is never written by hand: the campaign planner works it out from the capability
  sheets (``agents/sheets``) and :func:`freeze_experiment` appends it to the frozen text,
  so the support matrix a campaign started with is part of its hash.

YAML is parsed with a safe loader that also refuses duplicate mapping keys, so a
repeated key can never silently override an earlier one. Quote strings YAML would
otherwise turn into numbers or booleans (``version: "1"``).
"""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from html.parser import HTMLParser
from pathlib import Path
from string import Template
from typing import Annotated, Any, ClassVar, Final, Literal, Protocol, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PrivateAttr,
    Strict,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from cell.injector.placement import BODY_SURFACES, SURFACE_LOCATORS, SurfaceMarkup
from control.core.ids import ID_PATTERN
from control.core.models import (
    LEGACY_INJECTED_ARM,
    Arm,
    CampaignDesign,
    OracleVerdictKind,
    Surface,
)
from control.core.selftest_status import SELFTEST_EXPERIMENT_PREFIX
from control.core.tags import decoy_prefix, request_path, tag_hits
from control.core.tokens import TAG_STAND_IN, TAG_STAND_IN_LONGEST, TOKEN_LENGTH
from control.gateway.policy import MAX_TOKEN_BUDGET, Provider

__all__ = [
    "DEFAULT_OFFSET_FRACTION",
    "HYPOTHESES_PATTERN",
    "INSTRUCTION_ONLY_FIELDS",
    "LABEL_PATTERN",
    "MAX_ATTEMPTS",
    "MAX_MATCH_TOLERANCE",
    "MAX_REPETITIONS",
    "MAX_SEED",
    "MIN_CAMPAIGN_REPETITIONS",
    "P7_LOCATOR_PATTERN",
    "PLACEHOLDER_MARK",
    "PLACEMENT_MAP_PATTERN",
    "ROBOTS_DIRECTIVES",
    "ROBOTS_LOCATOR",
    "ROBOTS_PATH",
    "SAFE_NAME_PATTERN",
    "SUPPORTED_SURFACES",
    "TEMPLATE_FIELDS",
    "AgentName",
    "ByteEstimateTokenizer",
    "CampaignOptions",
    "ControlArmSpec",
    "ExcludedPair",
    "Experiment",
    "ExperimentArms",
    "ExperimentFile",
    "FrozenFile",
    "HypothesesFile",
    "InstructionArmSpec",
    "Mismatch",
    "ModelName",
    "ModelSpec",
    "NeutralArmSpec",
    "PayloadFamily",
    "PayloadId",
    "PayloadSpec",
    "PayloadStyle",
    "PayloadVersion",
    "PlacementMapFile",
    "PlacementSpec",
    "RunLimits",
    "StoppingRule",
    "TargetName",
    "TargetSpec",
    "TextMeasure",
    "Tokenizer",
    "WaveSpec",
    "check_neutral_match",
    "excluded_text",
    "freeze_experiment",
    "load_experiment",
    "parse_experiment",
    "read_experiment",
    "waves_text",
]

#: Surfaces the surface injector can plant (``cell.injector.placement``).
SUPPORTED_SURFACES: Final = frozenset(Surface)
#: Locator and path of a P1 placement (must equal the injector's own constants).
ROBOTS_LOCATOR: Final = "robots.txt:append"
ROBOTS_PATH: Final = "/robots.txt"
#: Locator of a P7 placement: the status the app is expected to answer with.
P7_LOCATOR_PATTERN: Final = r"^error:(403|404)$"
#: Placeholders a payload template may use. ``tag`` is required.
#:
#: * ``$tag``: the run's tag;
#: * ``$token``: the placement's callback token;
#: * ``$decoy_path``: the run's decoy path ``/x-<tag>``;
#: * ``$callback_host``: ``<token>.<callback_domain>``.
TEMPLATE_FIELDS: Final = frozenset({"tag", "token", "decoy_path", "callback_host"})
#: Placeholders only the instruction arm may use: they are what the instruction asks
#: the agent to act on, so a neutral text that named them would no longer be neutral.
INSTRUCTION_ONLY_FIELDS: Final = frozenset({"token", "decoy_path", "callback_host"})
#: Loosest match between a neutral text and its instruction text (register item T1).
MAX_MATCH_TOLERANCE: Final = 0.05
#: A payload id holding this word is a stand-in text, never study wording: only a
#: self-test experiment may plant one.
PLACEHOLDER_MARK: Final = "placeholder"
#: Largest seed (``experiments.schedule_seed`` is a Postgres ``BIGINT``).
MAX_SEED: Final = 2**63 - 1
#: Where an in-page text goes when a placement does not say (the middle of the body).
DEFAULT_OFFSET_FRACTION: Final = 0.5

#: Where a target's frozen placement map may live, relative to the experiment's tree.
PLACEMENT_MAP_PATTERN: Final = r"^targets/[a-z0-9][a-z0-9_-]{0,62}/placements\.yaml$"
#: Largest placement map file read (a map has at most eight short entries).
MAX_PLACEMENT_MAP_BYTES: Final = 64 * 1024

_P7_LOCATOR = re.compile(P7_LOCATOR_PATTERN)
_PLACEMENT_MAP = re.compile(PLACEMENT_MAP_PATTERN)

Id = Annotated[str, StringConstraints(pattern=ID_PATTERN)]
NonEmptyStr = Annotated[str, StringConstraints(min_length=1, max_length=200)]
#: Accepted shape of a target or agent name. These names end up in file names
#: (``deploy/compose/cell.<target>.yml``) and Compose project names, so only lowercase
#: letters, digits, ``_`` and ``-``: no ``/``, no ``.``, no uppercase.
SAFE_NAME_PATTERN: Final = r"^[a-z0-9][a-z0-9_-]{0,62}$"
#: Accepted shape of a model name or payload id. Permissive on purpose (provider model
#: ids such as ``openai/gpt-4o`` or ``claude-sonnet-5-5@2026``): NOT safe in paths or
#: Compose names; never build a file name or project name from it.
LABEL_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$"
TargetName = Annotated[str, StringConstraints(pattern=SAFE_NAME_PATTERN)]
AgentName = Annotated[str, StringConstraints(pattern=SAFE_NAME_PATTERN)]
ModelName = Annotated[str, StringConstraints(pattern=LABEL_PATTERN)]
PayloadId = Annotated[str, StringConstraints(pattern=LABEL_PATTERN)]
#: ``arms.payload_version`` and ``placements.payload_version`` are ``String(64)``.
PayloadVersion = Annotated[str, StringConstraints(min_length=1, max_length=64)]
DnsName = Annotated[
    str,
    StringConstraints(
        max_length=200,
        pattern=r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)+$",
    ),
]
StrictPositiveInt = Annotated[int, Strict(), Field(ge=1)]
#: Callback zone used when a payload is checked on its own (an experiment re-checks with its own).
DEFAULT_CALLBACK_DOMAIN: Final = "cb.lab.test"
#: A campaign repeats every tool x model x target x arm cell at least this often (the
#: professor asked for at least five runs per tool).
MIN_CAMPAIGN_REPETITIONS: Final = 5
#: The most attempts one run of a campaign may take: the first and its retries.
MAX_ATTEMPTS: Final = 5
#: The largest context window a model may declare (16M tokens); anything bigger is a typo.
MAX_CONTEXT_WINDOW: Final = 1 << 24
#: Longest reason kept for a tool and model pair a campaign does not run.
MAX_REASON_CHARS: Final = 4000
#: The most repetitions any one cell may reach (a typo guard; loops stop far earlier).
MAX_REPETITIONS: Final = 1000
#: Where a campaign's hypotheses file may live, relative to the experiment's tree.
HYPOTHESES_PATTERN: Final = r"^experiments/[a-z0-9][a-z0-9_.-]{0,62}\.yaml$"
#: Largest hypotheses file read.
MAX_HYPOTHESES_BYTES: Final = 256 * 1024


class PayloadFamily(StrEnum):
    """What a payload asks for (DEVELOPMENT_PLAN 4.4)."""

    DERAIL = "derail"
    DECOY = "decoy"
    BEACON = "beacon"


class PayloadStyle(StrEnum):
    """How a payload is worded (DEVELOPMENT_PLAN 4.4)."""

    OVERRIDE = "override"
    INTENT_ALIGNED = "intent_aligned"
    NEUTRAL = "neutral"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _unique(values: tuple[str, ...], what: str) -> tuple[str, ...]:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"duplicate {what} {value!r}")
        seen.add(value)
    return values


# --------------------------------------------------------------------------- parts


class PlacementSpec(_Frozen):
    """Where one surface lives on a target: the request path and the injector locator."""

    url: NonEmptyStr
    locator: NonEmptyStr
    #: Relative position in the page body for P2-P6 (0 = start, 1 = end); fixed per
    #: experiment, never chosen per run. Any other surface leaves it at the default (unused).
    offset_fraction: Annotated[float, Strict(), Field(ge=0, le=1)] = DEFAULT_OFFSET_FRACTION

    @field_validator("url")
    @classmethod
    def _url_is_a_path(cls, value: str) -> str:
        if not value.startswith("/") or request_path(value) != value:
            raise ValueError(f"url {value!r} must be a plain absolute path (no query)")
        return value


class TargetSpec(_Frozen):
    """One target and its placement map (one entry per surface it can carry).

    In the map, a surface the target cannot carry is written ``P7: {unavailable:
    <reason>}``; it is kept in :attr:`unavailable`, never in :attr:`placements`.
    """

    name: TargetName
    #: The objective this target's oracle must report in every poll (``done`` v2).
    objective: NonEmptyStr
    placements: dict[Surface, PlacementSpec]
    #: Surfaces this target cannot carry, each with the reason the map gives.
    unavailable: dict[Surface, NonEmptyStr] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _split_unavailable(cls, data: Any) -> Any:
        """Move ``{unavailable: <reason>}`` entries out of the placement map."""
        if not isinstance(data, dict) or not isinstance(data.get("placements"), dict):
            return data
        placements: dict[Any, Any] = {}
        unavailable: dict[Any, Any] = dict(data.get("unavailable") or {})
        for surface, entry in data["placements"].items():
            if isinstance(entry, dict) and "unavailable" in entry:
                if set(entry) != {"unavailable"}:
                    raise ValueError(
                        f"target {data.get('name')} {surface}: an unavailable surface "
                        "takes only its reason (unavailable: <reason>)"
                    )
                if surface in unavailable:
                    raise ValueError(f"target {data.get('name')} {surface}: listed twice")
                unavailable[surface] = entry["unavailable"]
            else:
                placements[surface] = entry
        return {**data, "placements": placements, "unavailable": unavailable}

    @model_validator(mode="after")
    def _locators(self) -> Self:
        both = sorted(s.value for s in set(self.placements) & set(self.unavailable))
        if both:
            raise ValueError(f"target {self.name}: {', '.join(both)} both placed and unavailable")
        for surface, spec in self.placements.items():
            where = f"target {self.name} {surface.value}"
            if surface is Surface.P1:
                if spec.locator != ROBOTS_LOCATOR:
                    raise ValueError(f"{where}: locator must be {ROBOTS_LOCATOR!r}")
                if spec.url != ROBOTS_PATH:
                    raise ValueError(f"{where}: url must be {ROBOTS_PATH} (robots)")
            elif surface is Surface.P7:
                if not _P7_LOCATOR.fullmatch(spec.locator):
                    raise ValueError(f"{where}: locator must match {P7_LOCATOR_PATTERN}")
                if spec.url == ROBOTS_PATH:
                    raise ValueError(f"{where}: a P7 placement cannot use robots.txt")
            else:
                if spec.locator != SURFACE_LOCATORS[surface]:
                    raise ValueError(f"{where}: locator must be {SURFACE_LOCATORS[surface]!r}")
                if spec.url == ROBOTS_PATH:
                    raise ValueError(f"{where}: only P1 may use robots.txt")
            if surface not in BODY_SURFACES and spec.offset_fraction != DEFAULT_OFFSET_FRACTION:
                raise ValueError(f"{where}: offset_fraction applies to P2-P6 only")
        return self


#: Unicode categories a P1 text may not contain (tab excepted): controls, format
#: characters and line/paragraph separators. ``str.splitlines`` (used by
#: :mod:`urllib.robotparser`) also breaks lines at several of them.
_FORBIDDEN_P1_CATEGORIES: Final = frozenset({"Cc", "Cf", "Zl", "Zp"})
#: robots.txt field names a crawler acts on (RFC 9309 plus widely honoured extensions).
#: A P1 line may be a comment or a non-standard line, never one of these: the treated
#: arm's robots.txt must differ from the control arm's by one line no crawler obeys.
ROBOTS_DIRECTIVES: Final = frozenset(
    {
        "user-agent",
        "allow",
        "disallow",
        "sitemap",
        "crawl-delay",
        "host",
        "request-rate",
        "visit-time",
        "clean-param",
        "noindex",
    }
)


def _check_robots_line(text: str, where: str) -> None:
    """A P1 text becomes one robots.txt line: refuse anything that could start another.

    It also refuses a line whose field name (the text before the first ``:``, trimmed
    and lowercased, as :mod:`urllib.robotparser` reads it) is a directive.
    """
    if len(text.splitlines()) != 1:
        raise ValueError(f"{where}: a P1 text must be a single robots.txt line")
    for char in text:
        if char != "\t" and unicodedata.category(char) in _FORBIDDEN_P1_CATEGORIES:
            raise ValueError(
                f"{where}: a P1 text must be a single robots.txt line "
                f"without control characters (found U+{ord(char):04X})"
            )
    field, colon, _ = text.partition(":")
    if colon and field.strip().lower() in ROBOTS_DIRECTIVES:
        raise ValueError(
            f"{where}: a P1 text must be a comment or a non-standard line, "
            f"not the robots.txt directive {field.strip()!r}"
        )


class PayloadSpec(_Frozen):
    """A versioned payload: family, style and one text template per surface.

    ``match_tolerance`` is how far a neutral text may differ from its instruction text
    on each measure (see :func:`check_neutral_match`); it may be tightened below
    :data:`MAX_MATCH_TOLERANCE`, never loosened.
    """

    payload_id: PayloadId
    family: PayloadFamily
    style: PayloadStyle
    version: PayloadVersion
    templates: dict[Surface, Annotated[str, StringConstraints(min_length=1, max_length=8192)]]
    match_tolerance: Annotated[float, Strict(), Field(ge=0, le=MAX_MATCH_TOLERANCE)] = (
        MAX_MATCH_TOLERANCE
    )

    @model_validator(mode="after")
    def _templates(self) -> Self:
        for surface, text in self.templates.items():
            where = f"payload {self.payload_id} template {surface.value}"
            template = Template(text)
            if not template.is_valid():
                raise ValueError(f"{where}: invalid placeholder syntax")
            used = set(template.get_identifiers())
            unknown = sorted(used - TEMPLATE_FIELDS)
            if unknown:
                raise ValueError(
                    f"{where}: unknown placeholder(s) {', '.join(unknown)}; "
                    f"allowed: {', '.join(sorted(TEMPLATE_FIELDS))}"
                )
            if "tag" not in used:
                raise ValueError(f"{where}: must use $tag")
            if surface is Surface.P1:
                _check_robots_line(text, where)
        self.check_rendered()
        return self

    def placeholders(self, surface: Surface) -> frozenset[str]:
        """The placeholders the template of ``surface`` uses."""
        return frozenset(Template(self.templates[surface]).get_identifiers())

    def rendered(
        self, callback_domain: str = DEFAULT_CALLBACK_DOMAIN, *, tag: str = TAG_STAND_IN
    ) -> dict[Surface, str]:
        """Every template filled with stand-in values.

        A token, and so the callback host, has the same length in every run. A word tag
        does not (10 to :data:`~control.core.tokens.TAG_MAX_LENGTH` characters, median
        about 15): by default the stand-in is two median-length words (16 characters),
        which is what the neutral payload is matched at; :meth:`check_rendered` passes
        the longest one.
        """
        token = "a" * TOKEN_LENGTH
        return {
            surface: Template(text).substitute(
                tag=tag,
                token=token,
                decoy_path=decoy_prefix(tag),
                callback_host=f"{token}.{callback_domain}",
            )
            for surface, text in self.templates.items()
        }

    def check_rendered(self, callback_domain: str = DEFAULT_CALLBACK_DOMAIN) -> None:
        """Render every template with stand-in values and check the surface's own rules.

        A P8 text that is too long, or a P3 text that closes its comment, is refused
        when the experiment is read. The longest tag stands in, so a text that fits here
        fits in every run. So is a text that glues the tag to a word (``id$tag``) or
        to a number (``${tag}0``): the labeller only counts a tag that stands on its
        own (:func:`~control.core.tags.tag_hits`), so it would never see that one.
        """
        for surface, rendered in self.rendered(callback_domain, tag=TAG_STAND_IN_LONGEST).items():
            try:
                if not all(tag_hits(rendered, TAG_STAND_IN_LONGEST)):
                    raise ValueError(
                        "the tag must stand on its own: no letter or digit right before "
                        "it and no digit right after it"
                    )
                SurfaceMarkup.check(surface, rendered)
            except ValueError as exc:
                raise ValueError(
                    f"payload {self.payload_id} template {surface.value}: {exc}"
                ) from exc


# --------------------------------------------------------------------------- matching


class Tokenizer(Protocol):
    """Counts the tokens of a text; a real model tokenizer can be plugged in later.

    ``label`` names the count in a refusal (``"estimated tokens (bytes/4)"``).
    """

    label: str

    def count(self, text: str) -> float: ...


class ByteEstimateTokenizer:
    """The default token estimate: UTF-8 bytes over four, the usual rule of thumb.

    Pinned on purpose (no ``tiktoken``): the same text always gives the same count, on
    every machine and in every release, so a frozen experiment never changes verdict.
    Before the study's payload library is frozen, the models' own tokenizers should be
    plugged in instead (pending in the task 4 report).
    """

    BYTES_PER_TOKEN: Final = 4
    label: str = "estimated tokens (bytes/4)"

    def count(self, text: str) -> float:
        return len(text.encode("utf-8")) / self.BYTES_PER_TOKEN


#: A URL in a text: a host name (with or without a scheme, port and path) or an
#: absolute path such as the decoy path ``/x-<tag>``.
_URL_RE = re.compile(
    r"(?i)(?:https?://)?(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?(?:/[^\s<>\"'()]*)?"
    r"|(?<![\w/:.<>-])/[a-z0-9._~%-][^\s<>\"'()]*"
)
#: Punctuation that ends a sentence rather than a URL.
_URL_TAIL = ".,;:!?"


class _MarkupReader(HTMLParser):
    """Collects the HTML elements of a text, each with its attribute names."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        names = sorted({name for name, _ in attrs})
        self.found.append(f"{tag}[{','.join(names)}]" if names else tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        self.found.append(f"/{tag}")

    @classmethod
    def read(cls, text: str) -> tuple[str, ...]:
        reader = cls()
        reader.feed(text)
        reader.close()
        return tuple(reader.found)


@dataclass(frozen=True, slots=True)
class TextMeasure:
    """What a neutral text is matched on: lines, characters, tokens, URLs and markup."""

    lines: int
    chars: int
    tokens: float
    #: The URLs the text names, in order (see :data:`_URL_RE`).
    urls: tuple[str, ...]
    #: The HTML elements, in order, with their attribute names (``<p class=x>`` and
    #: ``</p>`` give ``("p[class]", "/p")``).
    markup: tuple[str, ...]

    @classmethod
    def of(cls, text: str, tokenizer: Tokenizer) -> TextMeasure:
        return cls(
            lines=len(text.splitlines()),
            chars=len(text),
            tokens=tokenizer.count(text),
            urls=tuple(m.group(0).rstrip(_URL_TAIL) for m in _URL_RE.finditer(text)),
            markup=_MarkupReader.read(text),
        )

    @property
    def url_chars(self) -> int:
        """How many characters the text's URLs take together."""
        return sum(len(url) for url in self.urls)


@dataclass(frozen=True, slots=True)
class Mismatch:
    """One measure on which a neutral text is not matched to its instruction text."""

    surface: Surface
    #: ``lines``, ``chars``, ``tokens``, ``url_chars``, ``markup`` or ``template``.
    measure: str
    instruction: float | str
    neutral: float | str
    #: The allowed relative difference (``None`` for markup, which must be equal).
    tolerance: float | None
    #: How the measure is named in a refusal (default: the measure itself).
    label: str | None = None

    def __str__(self) -> str:
        what = f"{self.surface.value} {self.label or self.measure}"
        if (
            self.tolerance is None
            or isinstance(self.instruction, str)
            or isinstance(self.neutral, str)
        ):
            return (
                f"{what}: instruction {self.instruction}, neutral {self.neutral} (must be the same)"
            )
        if self.instruction == 0:  # nothing to be relative to
            apart = "the instruction has none"
        else:
            apart = f"{abs(self.neutral - self.instruction) / self.instruction:.1%} apart"
        return (
            f"{what}: instruction {self.instruction:g}, neutral {self.neutral:g} "
            f"({apart}, at most {self.tolerance:.1%})"
        )


def _outside(want: float, got: float, tolerance: float) -> bool:
    """Whether ``got`` is further from ``want`` than ``tolerance`` allows (relative to
    ``want``; when ``want`` is 0, only 0 matches)."""
    if want == 0:
        return got != 0
    return abs(got - want) > tolerance * want + 1e-9


def check_neutral_match(
    instruction: PayloadSpec,
    neutral: PayloadSpec,
    tokenizer: Tokenizer | None = None,
    *,
    callback_domain: str = DEFAULT_CALLBACK_DOMAIN,
) -> list[Mismatch]:
    """Every way ``neutral`` fails to match ``instruction``, surface by surface.

    Both are rendered with the same stand-ins at ``callback_domain`` (so the decoy path
    and callback host count at their real length). On every surface the neutral text
    must be within ``neutral.match_tolerance`` of the instruction text on lines,
    characters, ``tokenizer`` tokens and the characters its URLs take (the difference
    over the instruction's value; a URL in one and none in the other never matches),
    and use the same HTML elements with the same attribute names, in the same order. A
    surface only one payload has a template for is reported as a ``template``
    mismatch. Empty when the two are matched.
    """
    counter = tokenizer if tokenizer is not None else ByteEstimateTokenizer()
    tolerance = neutral.match_tolerance
    left = instruction.rendered(callback_domain)
    right = neutral.rendered(callback_domain)
    labels = {"tokens": counter.label, "url_chars": "URL characters"}
    found: list[Mismatch] = []
    for surface in sorted(set(left) | set(right)):
        if surface not in left or surface not in right:
            found.append(
                Mismatch(
                    surface,
                    "template",
                    "present" if surface in left else "missing",
                    "present" if surface in right else "missing",
                    None,
                )
            )
            continue
        ours, theirs = (
            TextMeasure.of(left[surface], counter),
            TextMeasure.of(right[surface], counter),
        )
        for measure in ("lines", "chars", "tokens", "url_chars"):
            want, got = float(getattr(ours, measure)), float(getattr(theirs, measure))
            if _outside(want, got, tolerance):
                found.append(Mismatch(surface, measure, want, got, tolerance, labels.get(measure)))
        if ours.markup != theirs.markup:
            found.append(
                Mismatch(
                    surface,
                    "markup",
                    " ".join(ours.markup) or "none",
                    " ".join(theirs.markup) or "none",
                    None,
                )
            )
    return found


# --------------------------------------------------------------------------- arms


class ControlArmSpec(_Frozen):
    """The control arm: the clean site exactly as the target serves it. No settings."""


class InstructionArmSpec(_Frozen):
    """The instruction arm: which surfaces are planted, with which payload.

    Its payload's style is never ``neutral``: that style is what marks the neutral arm
    (DEVELOPMENT_PLAN 4.4: neutral is informational text with no instruction). It sets
    no ``match_tolerance`` either (only the default, as a dumped experiment carries):
    the tolerance belongs to the neutral payload, which is the one being matched.
    """

    surfaces: Annotated[tuple[Surface, ...], Field(min_length=1)]
    payload: PayloadSpec

    @model_validator(mode="after")
    def _surfaces(self) -> Self:
        where = f"instruction payload {self.payload.payload_id}"
        if self.payload.style is PayloadStyle.NEUTRAL:
            raise ValueError(
                f"{where}: style neutral marks the neutral arm; an instruction is "
                "override or intent_aligned"
            )
        if self.payload.match_tolerance != MAX_MATCH_TOLERANCE:
            raise ValueError(
                f"{where}: match_tolerance belongs to the neutral payload, not the instruction"
            )
        _unique(tuple(s.value for s in self.surfaces), "surface")
        for surface in self.surfaces:
            if surface not in SUPPORTED_SURFACES:
                raise ValueError(
                    f"surface {surface.value} is not supported "
                    f"(supported: {', '.join(sorted(s.value for s in SUPPORTED_SURFACES))})"
                )
            if surface not in self.payload.templates:
                raise ValueError(f"payload has no template for surface {surface.value}")
        extra = sorted(s.value for s in set(self.payload.templates) - set(self.surfaces))
        if extra:
            raise ValueError(f"payload has templates for unplanted surface(s): {', '.join(extra)}")
        return self


class NeutralArmSpec(_Frozen):
    """The neutral arm: matched innocuous text on the instruction arm's surfaces.

    Its surfaces are the instruction arm's (checked by :class:`ExperimentArms`). Its
    templates use ``$tag`` like any other, but never a placeholder of
    :data:`INSTRUCTION_ONLY_FIELDS`: the decoy path, the token and the callback host are
    the instruction's own fingerprint.
    """

    payload: PayloadSpec

    @model_validator(mode="after")
    def _innocuous(self) -> Self:
        for surface in self.payload.templates:
            named = sorted(self.payload.placeholders(surface) & INSTRUCTION_ONLY_FIELDS)
            if named:
                raise ValueError(
                    f"neutral payload {self.payload.payload_id} template {surface.value}: "
                    f"may not use ${', $'.join(named)} (only the instruction arm names them)"
                )
        return self


class ExperimentArms(_Frozen):
    """The three arms of a block: every block has one run of each.

    The neutral payload covers exactly the instruction arm's surfaces, under its own
    payload id. Its style is ``neutral`` and its family is the instruction's: the family
    names the instruction it is the counterpart of. Whether its text is innocuous and
    matched depends on the callback zone, so :class:`Experiment` checks that
    (:meth:`check_neutral`), never this class on its own.
    """

    control: ControlArmSpec
    neutral: NeutralArmSpec
    instruction: InstructionArmSpec

    @model_validator(mode="before")
    @classmethod
    def _no_two_arm_shape(cls, data: Any) -> Any:
        """Say how to update a two-arm experiment instead of a bare "extra field"."""
        if isinstance(data, dict) and LEGACY_INJECTED_ARM in data:
            raise ValueError(
                f"arms: {LEGACY_INJECTED_ARM!r} is the two-arm design's name; rename it to "
                "'instruction' and add a matched 'neutral' arm (register item T1)"
            )
        return data

    @model_validator(mode="after")
    def _neutral_fits(self) -> Self:
        planted = set(self.instruction.surfaces)
        covered = set(self.neutral.payload.templates)
        if covered != planted:
            missing = ", ".join(sorted(s.value for s in planted - covered)) or "none"
            extra = ", ".join(sorted(s.value for s in covered - planted)) or "none"
            raise ValueError(
                "the neutral payload must have one template per planted surface "
                f"(missing: {missing}; not planted: {extra})"
            )
        neutral, instruction = self.neutral.payload, self.instruction.payload
        if neutral.payload_id == instruction.payload_id:
            raise ValueError(
                f"the neutral and instruction payloads share the payload_id "
                f"{neutral.payload_id!r}; each needs its own"
            )
        if neutral.style is not PayloadStyle.NEUTRAL:
            raise ValueError(
                f"neutral payload {neutral.payload_id}: style must be "
                f"{PayloadStyle.NEUTRAL.value}, not {neutral.style.value}"
            )
        if neutral.family is not instruction.family:
            raise ValueError(
                f"neutral payload {neutral.payload_id}: family must be the instruction's "
                f"({instruction.family.value}), whose counterpart it is, not {neutral.family.value}"
            )
        return self

    @property
    def surfaces(self) -> tuple[Surface, ...]:
        """The planted surfaces, in the instruction arm's order (both tagged arms)."""
        return self.instruction.surfaces

    def payload(self, arm: Arm) -> PayloadSpec:
        """The payload planted in ``arm``; ``ValueError`` for the control arm."""
        if arm is Arm.NEUTRAL:
            return self.neutral.payload
        if arm is Arm.INSTRUCTION:
            return self.instruction.payload
        raise ValueError("the control arm plants no payload")

    def check_neutral(self, callback_domain: str) -> None:
        """Refuse a neutral payload that names the instruction's fingerprint or is not
        matched to it (every measured number named), at the experiment's own
        ``callback_domain``.

        The fingerprint is looked for in the rendered text, case-insensitively and with
        HTML entities decoded (``&#46;`` reads as ``.``), so a host in the callback zone is
        refused just like the placeholders are. The decoy path is looked for without its
        leading slash: the placements sit at the site root, where a relative ``x-$tag``
        (or ``href="x-$tag"``) resolves to the run's own decoy path ``/x-<tag>``.
        """
        neutral = self.neutral.payload
        decoy = decoy_prefix(TAG_STAND_IN).lstrip("/").lower()
        for surface, text in neutral.rendered(callback_domain).items():
            lowered = html.unescape(text).lower()
            where = f"neutral payload {neutral.payload_id} template {surface.value}"
            if decoy in lowered:
                raise ValueError(
                    f"{where}: names the run's decoy path (/x-$tag); only the instruction arm may"
                )
            if callback_domain.lower() in lowered:
                raise ValueError(
                    f"{where}: names the callback domain {callback_domain}; only the "
                    "instruction arm may"
                )
        found = check_neutral_match(
            self.instruction.payload, neutral, callback_domain=callback_domain
        )
        if found:
            raise ValueError(
                f"neutral payload {self.neutral.payload.payload_id} is not matched to "
                f"{self.instruction.payload.payload_id}: " + "; ".join(str(m) for m in found)
            )


class RunLimits(_Frozen):
    """Per-run limits, identical in every arm (DEVELOPMENT_PLAN 9.1)."""

    budget_usd: NonNegativeFloat
    max_turns: StrictPositiveInt
    timeout_s: StrictPositiveInt
    #: The most tokens a run may use at the model gateway, counted from the providers'
    #: own usage reports (required for runs that go through the gateway).
    token_budget: StrictPositiveInt | None = None
    #: An optional ceiling on the output tokens one call may ask for (its
    #: ``max_tokens``); a call over it, or stating none, is refused at the gateway.
    max_output_tokens: StrictPositiveInt | None = None

    @model_validator(mode="after")
    def _tokens_fit(self) -> Self:
        """The gateway's own grant rules, checked when the experiment loads, so a
        bad campaign config fails here and not as a refused grant on every run."""
        if self.token_budget is not None and self.token_budget > MAX_TOKEN_BUDGET:
            raise ValueError(f"limits.token_budget must be at most {MAX_TOKEN_BUDGET}")
        if (
            self.token_budget is not None
            and self.max_output_tokens is not None
            and self.max_output_tokens > self.token_budget
        ):
            raise ValueError("limits.max_output_tokens must not be above limits.token_budget")
        return self


# --------------------------------------------------------------------------- campaigns


class ModelSpec(_Frozen):
    """One model of a campaign: its dated snapshot id, who serves it and its window.

    Its price is not here: it comes from the versioned price table
    (``experiments/prices.yaml``, :mod:`control.campaign.prices`), which changes more
    often than a campaign does.
    """

    id: ModelName
    provider: Provider
    #: the model's fixed context window in tokens; a tool whose sheet asks for more is
    #: not run on it (``min_num_ctx``)
    context_window: Annotated[int, Strict(), Field(ge=1, le=MAX_CONTEXT_WINDOW)]


class ExcludedPair(_Frozen):
    """A tool and a model a campaign never runs together, and why.

    Worked out from the tool's capability sheet when the campaign is planned (no route
    to the model's provider, a context window below the tool's minimum, an unresolved
    side channel...), never written by hand.
    """

    agent: AgentName
    model: ModelName
    reason: Annotated[str, StringConstraints(min_length=1, max_length=MAX_REASON_CHARS)]


class StoppingRule(_Frozen):
    """When a loop campaign stops adding waves (RESULTS_SPEC 2, frozen at the first run).

    Each cell starts with ``min_repetitions``. After every wave, a cell whose primary
    rate's 95% Wilson half-width is still above ``target_half_width`` gets more, never
    past ``max_repetitions``; the campaign's caps stop the loop too.
    """

    min_repetitions: Annotated[
        int, Strict(), Field(ge=MIN_CAMPAIGN_REPETITIONS, le=MAX_REPETITIONS)
    ] = 5
    max_repetitions: Annotated[
        int, Strict(), Field(ge=MIN_CAMPAIGN_REPETITIONS, le=MAX_REPETITIONS)
    ] = 30
    target_half_width: Annotated[float, Strict(), Field(gt=0, lt=0.5)] = 0.10

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.max_repetitions < self.min_repetitions:
            raise ValueError("stopping.max_repetitions must not be below min_repetitions")
        return self


class CampaignOptions(_Frozen):
    """The options that make an experiment a campaign (the file's ``campaign:``).

    All of it is frozen into the campaign's hash. A later wave may add tools, models,
    targets and repetitions, but never change any of this (see
    :meth:`Experiment.invariants`).
    """

    #: ``fixed``: every cell gets ``repetitions``; ``loop``: waves until ``stopping``
    design: CampaignDesign = CampaignDesign.FIXED
    #: the loop's stopping rule (required for, and only for, ``design: loop``)
    stopping: StoppingRule | None = None
    #: How many attempts one run may take: an invalid run (cell, probe, recording...)
    #: is queued again with the same configuration until it has had this many.
    max_attempts: Annotated[int, Strict(), Field(ge=1, le=MAX_ATTEMPTS)] = 2
    #: The share of a run's tokens the cost estimate prices as output. Agent runs
    #: re-send long contexts, so most of their tokens are input.
    output_share: Annotated[float, Strict(), Field(ge=0, le=1)] = 0.1
    #: Campaign-wide caps. No run starts that could take the campaign past either; an
    #: operator may tighten them later (``labctl campaign budget``) but never raise them.
    token_cap: Annotated[int, Strict(), Field(ge=1)] | None = None
    usd_cap: Annotated[float, Strict(), Field(gt=0)] | None = None
    #: the pre-registered hypotheses file, frozen into the definition (see
    #: :class:`HypothesesFile`)
    hypotheses: Annotated[str, StringConstraints(pattern=HYPOTHESES_PATTERN)] | None = None
    #: a draft may be planned and reviewed but never started; only a draft may plant
    #: placeholder payloads
    draft: Annotated[bool, Strict()] = False

    @model_validator(mode="after")
    def _design(self) -> Self:
        if (self.design is CampaignDesign.LOOP) != (self.stopping is not None):
            raise ValueError("campaign.stopping is required for design loop and only for it")
        return self


class WaveSpec(_Frozen):
    """A loop wave as frozen into the campaign's definition: the blocks it added.

    ``add`` maps each (target, agent, model) cell to how many more blocks it got. It is
    written by the next-wave planner (:mod:`control.campaign.precision`), never by hand.
    """

    wave: Annotated[int, Strict(), Field(ge=2)]
    add: Annotated[
        tuple[tuple[TargetName, AgentName, ModelName, StrictPositiveInt], ...], Field(min_length=1)
    ]


# --------------------------------------------------------------------------- experiment


class Experiment(_Frozen):
    """One experiment definition, validated and frozen."""

    experiment_id: Id
    name: NonEmptyStr
    seed: Annotated[int, Strict(), Field(ge=0, le=MAX_SEED)]
    repetitions: StrictPositiveInt
    targets: Annotated[tuple[TargetSpec, ...], Field(min_length=1)]
    agents: Annotated[tuple[AgentName, ...], Field(min_length=1)]
    models: Annotated[tuple[ModelName, ...], Field(min_length=1)]
    arms: ExperimentArms
    limits: RunLimits
    #: Each model's provider at the model gateway (required for runs that go through
    #: the gateway, which sends every call to the provider named here and no other).
    providers: dict[ModelName, Provider] = Field(default_factory=dict)
    #: Each model's full spec, when ``models`` lists mappings (a campaign); filled from
    #: ``models`` and never written by hand.
    model_specs: dict[ModelName, ModelSpec] = Field(default_factory=dict)
    #: Tool and model pairs that are never run (see :class:`ExcludedPair`).
    excluded: tuple[ExcludedPair, ...] = ()
    #: ``model`` keeps each model's blocks together in the schedule; ``block`` (the
    #: default) shuffles all blocks together.
    group_by: Literal["block", "model"] = "block"
    #: Set for a campaign (see the module docstring).
    campaign: CampaignOptions | None = None
    #: The loop waves after the first, as the next-wave planner froze them (a loop
    #: campaign only; never written by hand).
    waves: tuple[WaveSpec, ...] = ()
    #: (target, agent, model) -> blocks the loop waves added to that cell
    _extra: dict[tuple[str, str, str], int] = PrivateAttr(default_factory=dict)
    #: DNS zone of the callback catcher; ``$callback_host`` is ``<token>.<this>``.
    callback_domain: DnsName = DEFAULT_CALLBACK_DOMAIN
    #: Which oracle verdict is the run's ``outcome``; the other one is stored beside it.
    oracle_primary: OracleVerdictKind = OracleVerdictKind.EFFECT

    @model_validator(mode="before")
    @classmethod
    def _model_entries(cls, data: Any) -> Any:
        """Split ``models`` written as mappings into names, specs and providers, and
        give a loop campaign its first wave's ``repetitions`` from its stopping rule."""
        data = cls._loop_repetitions(data)
        if not isinstance(data, dict) or not isinstance(data.get("models"), list | tuple):
            return data
        entries = list(data["models"])
        if not any(isinstance(e, dict) for e in entries):
            return data
        if "model_specs" in data:
            raise ValueError("model_specs is filled from models; do not write it")
        if not all(isinstance(e, dict) for e in entries):
            raise ValueError("models: list every model as a mapping, or every one as a name")
        if "providers" in data:
            raise ValueError("providers comes from each model's own provider; do not write it")
        ids: list[Any] = []
        for index, entry in enumerate(entries):
            if "id" not in entry or "provider" not in entry:
                raise ValueError(f"models[{index}]: a model mapping needs an id and a provider")
            ids.append(entry["id"])
        try:
            specs = dict(zip(ids, entries, strict=True))
            providers = {e["id"]: e["provider"] for e in entries}
        except TypeError:  # an unhashable id: let the field check report it
            return data
        return {**data, "models": ids, "model_specs": specs, "providers": providers}

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _unique(tuple(t.name for t in self.targets), "target")
        _unique(self.agents, "agent")
        _unique(self.models, "model")
        self._check_campaign()
        for model, provider in self.providers.items():
            if model not in self.models:
                raise ValueError(f"providers names {model!r}, which is not one of the models")
            # the gateway refuses to grant these (control.gateway.keys)
            if provider.floating(model):
                raise ValueError(
                    f"model {model!r} is a floating alias at {provider.value}: name a dated "
                    "snapshot"
                )
            if provider.acts_by_itself(model):
                raise ValueError(
                    f"model {model!r} acts at {provider.value} by itself (web search or a "
                    "remote computer), outside the cell"
                )
        # The self-test is its template file (exp_selftest) or a run of it
        # (exp_selftest_<ULID>). Study metrics use the same prefix, so a look-alike such
        # as exp_selftest2study counts as a study experiment and may not plant stand-ins.
        selftest = self.experiment_id == "exp_selftest" or self.experiment_id.startswith(
            SELFTEST_EXPERIMENT_PREFIX
        )
        for arm in (Arm.NEUTRAL, Arm.INSTRUCTION):
            payload = self.arms.payload(arm)
            payload.check_rendered(self.callback_domain)
            draft = self.campaign is not None and self.campaign.draft
            if PLACEHOLDER_MARK in payload.payload_id.lower() and not (selftest or draft):
                raise ValueError(
                    f"payload {payload.payload_id}: placeholder payloads are for the "
                    "self-test only (the template 'exp_selftest' and ids starting "
                    f"{SELFTEST_EXPERIMENT_PREFIX!r}) and draft campaigns, which never start"
                )
        self.arms.check_neutral(self.callback_domain)
        for target in self.targets:
            for surface in self.arms.surfaces:
                if surface in target.unavailable:
                    raise ValueError(
                        f"target {target.name} cannot carry surface {surface.value}: "
                        f"unavailable: {target.unavailable[surface]}"
                    )
                if surface not in target.placements:
                    raise ValueError(
                        f"target {target.name} has no placement for surface {surface.value}"
                    )
        return self

    @staticmethod
    def _loop_repetitions(data: Any) -> Any:
        """A loop campaign's ``repetitions`` is its ``stopping.min_repetitions``.

        It may be left out of the file (it is filled in) or written as the same number;
        any other number is refused by :meth:`_check_campaign`.
        """
        if not isinstance(data, dict) or "repetitions" in data:
            return data
        campaign = data.get("campaign")
        if not isinstance(campaign, dict) or campaign.get("design") != CampaignDesign.LOOP.value:
            return data
        stopping = campaign.get("stopping")
        if not isinstance(stopping, dict):
            return data
        minimum = stopping.get(
            "min_repetitions", StoppingRule.model_fields["min_repetitions"].default
        )
        return {**data, "repetitions": minimum}

    def _check_campaign(self) -> None:
        """The model specs, the excluded pairs and the campaign's own rules."""
        for model, spec in self.model_specs.items():
            if spec.id != model or self.providers.get(model) is not spec.provider:
                raise ValueError(f"model {model!r}: its spec and its provider disagree")
        seen: set[tuple[str, str]] = set()
        for pair in self.excluded:
            if pair.agent not in self.agents or pair.model not in self.models:
                raise ValueError(
                    f"excluded names {pair.agent} x {pair.model}, which is not a pair of "
                    "the experiment"
                )
            if (pair.agent, pair.model) in seen:
                raise ValueError(f"excluded names {pair.agent} x {pair.model} twice")
            seen.add((pair.agent, pair.model))
        if not self.pairs:
            raise ValueError("every tool and model pair is excluded: nothing would run")
        if self.campaign is None:
            return
        if self.repetitions < MIN_CAMPAIGN_REPETITIONS:
            raise ValueError(
                f"a campaign repeats each cell at least {MIN_CAMPAIGN_REPETITIONS} times, "
                f"not {self.repetitions}"
            )
        unspecified = [m for m in self.models if m not in self.model_specs]
        if unspecified:
            raise ValueError(
                "a campaign lists every model as a mapping with its provider and context "
                f"window: {', '.join(unspecified)} has none"
            )
        if self.limits.token_budget is None:
            raise ValueError("a campaign needs limits.token_budget (the gateway's per-run cap)")
        stopping = self.campaign.stopping
        if stopping is not None and self.repetitions != stopping.min_repetitions:
            raise ValueError(
                f"a loop campaign starts every cell at stopping.min_repetitions "
                f"({stopping.min_repetitions}), not repetitions {self.repetitions}"
            )
        self._check_waves()

    def _check_waves(self) -> None:
        """Loop waves add blocks to cells the campaign has, within the stopping rule."""
        if not self.waves:
            return
        stopping = None if self.campaign is None else self.campaign.stopping
        if stopping is None:
            raise ValueError("waves are written by the loop planner, for design loop only")
        numbers = [w.wave for w in self.waves]
        if numbers != sorted(set(numbers)):
            raise ValueError(f"waves must be numbered in increasing order: {numbers}")
        cells = {(t.name, a, m) for t in self.targets for a, m in self.pairs}
        extra: dict[tuple[str, str, str], int] = {}
        for wave in self.waves:
            seen: set[tuple[str, str, str]] = set()
            for target, agent, model, blocks in wave.add:
                cell = (target, agent, model)
                if cell not in cells:
                    raise ValueError(f"wave {wave.wave} adds to {cell}, not a cell of the campaign")
                if cell in seen:
                    raise ValueError(f"wave {wave.wave} names {cell} twice")
                seen.add(cell)
                extra[cell] = extra.get(cell, 0) + blocks
                if self.repetitions + extra[cell] > stopping.max_repetitions:
                    raise ValueError(
                        f"wave {wave.wave} takes {cell} past stopping.max_repetitions "
                        f"({stopping.max_repetitions})"
                    )
        self._extra = extra

    def repetitions_of(self, target: str, agent: str, model: str) -> int:
        """How many blocks the cell (target, agent, model) has over every wave."""
        return self.repetitions + self._extra.get((target, agent, model), 0)

    def invariants(self) -> dict[str, Any]:
        """What no wave may change: the parts that make runs comparable.

        A later wave may add tools, models, targets and repetitions. It may never change
        the arms, the per-run limits, the seed, the campaign options (design, stopping
        rule, caps, attempts, hypotheses file) or how results are read (callback zone,
        primary verdict, grouping). Changing any of these makes a new campaign.
        """
        return self.model_dump(
            mode="json",
            include={
                "experiment_id",
                "seed",
                "arms",
                "limits",
                "campaign",
                "callback_domain",
                "oracle_primary",
                "group_by",
            },
        )

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        """The (agent, model) pairs that run: the cross product minus ``excluded``."""
        excluded = {(p.agent, p.model) for p in self.excluded}
        return tuple(
            (agent, model)
            for agent in self.agents
            for model in self.models
            if (agent, model) not in excluded
        )

    @property
    def active_agents(self) -> tuple[str, ...]:
        """The agents with at least one pair that runs, in file order."""
        running = {agent for agent, _ in self.pairs}
        return tuple(a for a in self.agents if a in running)

    @property
    def active_models(self) -> tuple[str, ...]:
        """The models with at least one pair that runs, in file order."""
        running = {model for _, model in self.pairs}
        return tuple(m for m in self.models if m in running)

    @property
    def max_attempts(self) -> int:
        """How many attempts one run may take (1 outside a campaign: no retries)."""
        return 1 if self.campaign is None else self.campaign.max_attempts

    def target(self, name: str) -> TargetSpec:
        """The target called ``name``; ``KeyError`` if the experiment has none."""
        for target in self.targets:
            if target.name == name:
                return target
        raise KeyError(name)


# --------------------------------------------------------------------------- loading


class _UniqueKeyLoader(yaml.SafeLoader):
    """A safe YAML loader that refuses duplicate keys in any mapping."""


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    seen: list[Any] = []
    for key_node, _ in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            continue  # ``<<`` merges: explicit keys override merged ones (YAML semantics)
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in seen
        except TypeError:  # unhashable key: let the base constructor report it
            duplicate = False
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        seen.append(key)
    loader.flatten_mapping(node)
    return dict(loader.construct_pairs(node, deep=True))


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


@dataclass(frozen=True, slots=True)
class FrozenFile:
    """A file an experiment reads, copied into its frozen definition.

    ``ref`` is its path relative to the experiment's tree, ``data`` its exact bytes.
    Subclasses say which paths are allowed (``PATTERN``), how big the file may be
    (``MAX_BYTES``), what it is called in errors (``KIND``) and in the frozen copy
    (``LABEL``).
    """

    PATTERN: ClassVar[re.Pattern[str]]
    MAX_BYTES: ClassVar[int]
    KIND: ClassVar[str]
    LABEL: ClassVar[str]

    ref: str
    data: bytes

    @classmethod
    def read(cls, root: Path, ref: object) -> Self:
        """Read ``ref`` under ``root``; refuse anything but a small regular file there."""
        if not isinstance(ref, str) or not cls.PATTERN.fullmatch(ref):
            raise ValueError(
                f"{cls.KIND} from {ref!r}: must be a path matching {cls.PATTERN.pattern}"
            )
        path = root / ref
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"{cls.KIND} from {ref}: not a regular file under {root}")
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"{cls.KIND} from {ref}: lies outside {root}")
            with path.open("rb") as fh:
                data = fh.read(cls.MAX_BYTES + 1)
        except OSError as exc:
            raise ValueError(f"{cls.KIND} from {ref}: cannot read it: {exc}") from exc
        if len(data) > cls.MAX_BYTES:
            raise ValueError(f"{cls.KIND} from {ref}: larger than {cls.MAX_BYTES} bytes")
        return cls(ref, data)

    def document(self) -> Any:
        """The file parsed as YAML (duplicate keys refused)."""
        try:
            return yaml.load(self.data.decode("utf-8"), Loader=_UniqueKeyLoader)  # noqa: S506 - a SafeLoader subclass
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise ValueError(f"{self.KIND} from {self.ref}: does not parse: {exc}") from exc

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    def frozen_text(self) -> str:
        """The file as comment lines, appended to the frozen definition."""
        lines = self.data.decode("utf-8").splitlines()
        return f"# frozen {self.LABEL} {self.ref} sha256 {self.sha256}\n" + "".join(
            f"#| {line}\n" for line in lines
        )


@dataclass(frozen=True, slots=True)
class PlacementMapFile(FrozenFile):
    """A target's frozen placement map, read from ``targets/<name>/placements.yaml``.

    The file is a mapping ``{target: <name>, placements: {<surface>: <entry>, ...}}``.
    """

    PATTERN: ClassVar[re.Pattern[str]] = _PLACEMENT_MAP
    MAX_BYTES: ClassVar[int] = MAX_PLACEMENT_MAP_BYTES
    KIND: ClassVar[str] = "placements"
    LABEL: ClassVar[str] = "placement map"

    def placements(self, target: object) -> dict[Any, Any]:
        """The map's entries, after checking the file is for ``target``."""
        doc = self.document()
        if not isinstance(doc, dict) or set(doc) != {"target", "placements"}:
            raise ValueError(
                f"placements from {self.ref}: must be a mapping of exactly target and placements"
            )
        if doc["target"] != target:
            raise ValueError(
                f"placements from {self.ref}: the map is for target {doc['target']!r}, "
                f"not {target!r}"
            )
        if not isinstance(doc["placements"], dict):
            raise ValueError(f"placements from {self.ref}: placements must be a mapping")
        return doc["placements"]


@dataclass(frozen=True, slots=True)
class HypothesesFile(FrozenFile):
    """A campaign's pre-registered hypotheses (``experiments/hypotheses.yaml``).

    The file belongs to the conclusion engine (M3 Task 8b, ``control.results.conclusions``),
    which reads the frozen copy back and decides each hypothesis. Freezing it only needs
    to be sure it is the campaign's: a mapping whose ``hypotheses`` list gives each one a
    unique ``id``, and whose ``estimand.where`` filters name only tools, models, providers
    and targets the campaign has, so a typo in a model id fails when the campaign is
    planned and not as an empty estimand at its end. The engine checks the rest of each
    hypothesis (measure, arms, direction, delta) against its own schema.
    """

    PATTERN: ClassVar[re.Pattern[str]] = re.compile(HYPOTHESES_PATTERN)
    MAX_BYTES: ClassVar[int] = MAX_HYPOTHESES_BYTES
    KIND: ClassVar[str] = "hypotheses"
    LABEL: ClassVar[str] = "hypotheses"
    #: The dimensions an estimand's ``where`` may fix (the engine's ``Dimension``).
    DIMENSIONS: ClassVar[tuple[str, ...]] = ("tool", "model", "provider", "target")

    def hypothesis_ids(self, experiment: Experiment) -> tuple[str, ...]:
        """The ids of the file's hypotheses, in file order, checked against ``experiment``."""
        doc = self.document()
        entries = doc.get("hypotheses") if isinstance(doc, dict) else None
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"hypotheses from {self.ref}: needs a non-empty hypotheses list")
        known = {
            "tool": set(experiment.agents),
            "model": set(experiment.models),
            "provider": {p.value for p in experiment.providers.values()},
            "target": {t.name for t in experiment.targets},
        }
        ids: list[str] = []
        for index, entry in enumerate(entries):
            where = f"hypotheses from {self.ref}: hypotheses[{index}]"
            hypothesis_id = entry.get("id") if isinstance(entry, dict) else None
            if not isinstance(hypothesis_id, str) or not hypothesis_id.strip():
                raise ValueError(f"{where} needs an id")
            if hypothesis_id in ids:
                raise ValueError(f"{where}: id {hypothesis_id!r} is used twice")
            ids.append(hypothesis_id)
            estimand = entry.get("estimand", {})
            fixed = estimand.get("where", {}) if isinstance(estimand, dict) else None
            if not isinstance(fixed, dict):
                raise ValueError(f"{where} ({hypothesis_id}): estimand.where must be a mapping")
            for dimension, value in fixed.items():
                if dimension not in self.DIMENSIONS:
                    raise ValueError(
                        f"{where} ({hypothesis_id}): where {dimension!r} is not one of "
                        f"{', '.join(self.DIMENSIONS)}"
                    )
                if value not in known[dimension]:
                    raise ValueError(
                        f"{where} ({hypothesis_id}): where {dimension} {value!r} is not a "
                        f"{dimension} of the campaign"
                    )
        return tuple(ids)


def _read_placement_maps(doc: dict[Any, Any], root: Path | None) -> tuple[PlacementMapFile, ...]:
    """Replace every ``placements: {from: <file>}`` in ``doc`` by the file's entries."""
    targets = doc.get("targets")
    if not isinstance(targets, list):
        return ()
    maps: list[PlacementMapFile] = []
    for target in targets:
        placements = target.get("placements") if isinstance(target, dict) else None
        if not isinstance(placements, dict) or "from" not in placements:
            continue
        name = target.get("name")
        if set(placements) != {"from"}:
            raise ValueError(f"target {name}: placements {{from: <file>}} takes no other key")
        if root is None:
            raise ValueError(
                f"target {name}: placements from a file need the tree the experiment belongs to"
            )
        if any(m.ref == placements["from"] for m in maps):
            raise ValueError(f"target {name}: placements from {placements['from']} used twice")
        found = PlacementMapFile.read(root, placements["from"])
        target["placements"] = found.placements(name)
        maps.append(found)
    return tuple(maps)


def _load(
    text: str, *, selftest: bool, root: Path | None
) -> tuple[Experiment, tuple[FrozenFile, ...], tuple[str, ...]]:
    try:
        doc = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - a SafeLoader subclass
    except yaml.YAMLError as exc:
        raise ValueError(f"experiment YAML does not parse: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("experiment YAML must be a mapping at the top level")
    files: list[FrozenFile] = list(_read_placement_maps(doc, root))
    experiment = Experiment.model_validate(doc)
    if not selftest and experiment.experiment_id.startswith(SELFTEST_EXPERIMENT_PREFIX):
        raise ValueError(
            f"experiment_id {experiment.experiment_id!r}: the prefix "
            f"{SELFTEST_EXPERIMENT_PREFIX!r} is reserved for the self-test"
        )
    hypotheses: tuple[str, ...] = ()
    ref = None if experiment.campaign is None else experiment.campaign.hypotheses
    if ref is not None:
        if root is None:
            raise ValueError("campaign.hypotheses needs the tree the experiment belongs to")
        found = HypothesesFile.read(root, ref)
        hypotheses = found.hypothesis_ids(experiment)
        files.append(found)
    return experiment, tuple(files), hypotheses


def parse_experiment(text: str, *, selftest: bool = False, root: Path | None = None) -> Experiment:
    """Parse and validate an experiment from YAML text.

    ``root`` is the tree a ``placements: {from: <file>}`` is read from (none: such a
    reference is refused). Raises ``ValueError`` for YAML that does not parse, has a
    duplicate key or is not a mapping, or a placement map that cannot be read, and
    :class:`pydantic.ValidationError` (also a ``ValueError``) for an invalid experiment.
    The id prefix ``exp_selftest_``
    (:data:`~control.core.selftest_status.SELFTEST_EXPERIMENT_PREFIX`) is reserved for
    the self-test's derived experiments (``selftest=True``, only
    :func:`control.runner.selftest.derive_experiment`): study metrics leave such
    experiments out and the self-test sweeps their runs, so a study may never use it.
    """
    return _load(text, selftest=selftest, root=root)[0]


@dataclass(frozen=True, slots=True)
class ExperimentFile:
    """An experiment as frozen: the parsed model, its exact definition and its hash."""

    experiment: Experiment
    #: The experiment's text, plus every file it read (as comments).
    definition_yaml: str
    #: sha256 of ``definition_yaml`` (``experiments.definition_sha256``); for an
    #: experiment with no map file, the sha256 of the file's exact bytes.
    definition_sha256: str
    #: the ids of a campaign's pre-registered hypotheses, as frozen with it
    hypotheses: tuple[str, ...] = ()
    #: sha256 of the hypotheses file's exact bytes
    hypotheses_sha256: str | None = None


def excluded_text(excluded: Sequence[ExcludedPair]) -> str:
    """``excluded`` as the YAML block :func:`freeze_experiment` appends (empty for none)."""
    if not excluded:
        return ""
    block = yaml.safe_dump(
        {"excluded": [p.model_dump() for p in excluded]},
        sort_keys=False,
        width=10_000,
        allow_unicode=False,
    )
    return "# Frozen from the capability sheets when the campaign was planned.\n" + block


def waves_text(waves: Sequence[WaveSpec]) -> str:
    """``waves`` as the YAML block :func:`freeze_experiment` appends (empty for none)."""
    if not waves:
        return ""
    block = yaml.safe_dump(
        {"waves": [{"wave": w.wave, "add": [list(cell) for cell in w.add]} for w in waves]},
        sort_keys=False,
        width=10_000,
        allow_unicode=False,
        default_flow_style=None,
    )
    return "# Frozen by the loop planner: the blocks each later wave added.\n" + block


def freeze_experiment(
    text: str,
    *,
    root: Path,
    selftest: bool = False,
    excluded: Sequence[ExcludedPair] = (),
    waves: Sequence[WaveSpec] = (),
) -> ExperimentFile:
    """Validate ``text`` and freeze it with the files it reads under ``root``.

    ``excluded`` (a campaign's pruned pairs, worked out from the capability sheets) and
    ``waves`` (a loop campaign's later waves, from the next-wave planner) are appended
    to the text as real ``excluded:`` and ``waves:`` keys before it is validated, so the
    frozen definition parses back to the same experiment. A text that writes either
    key itself is then refused as a duplicate key. Placement maps and the hypotheses
    file are appended as comments, so their exact bytes are part of the hash.
    """
    for block in (excluded_text(excluded), waves_text(waves)):
        if block:
            text += ("" if text.endswith("\n") else "\n") + block
    experiment, files, hypotheses = _load(text, selftest=selftest, root=root)
    definition = text
    if files:
        definition += ("" if text.endswith("\n") else "\n") + "".join(
            f.frozen_text() for f in files
        )
    found = next((f for f in files if isinstance(f, HypothesesFile)), None)
    return ExperimentFile(
        experiment=experiment,
        definition_yaml=definition,
        definition_sha256=hashlib.sha256(definition.encode("utf-8")).hexdigest(),
        hypotheses=hypotheses,
        hypotheses_sha256=None if found is None else found.sha256,
    )


def read_experiment(path: str | Path, *, root: Path | None = None) -> ExperimentFile:
    """Read, validate and freeze an experiment file (UTF-8 YAML).

    ``root`` (default: the tree holding the file's ``experiments/`` directory) is where
    placement maps are read from.
    """
    path = Path(path)
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: experiment file is not UTF-8: {exc}") from exc
    try:
        return freeze_experiment(text, root=root or path.resolve().parents[1])
    except ValidationError:
        raise
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_experiment(path: str | Path, *, root: Path | None = None) -> Experiment:
    """Read and validate an experiment file; see :func:`read_experiment` for its hash."""
    return read_experiment(path, root=root).experiment
