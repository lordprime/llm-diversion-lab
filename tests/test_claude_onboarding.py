"""Checks on the contributor onboarding kit: the shared skills and the setup docs.

Three things can quietly rot here, and each one hurts a new contributor:

* a skill whose ``SKILL.md`` frontmatter is broken is silently skipped by Claude Code;
* a relative link, or a repository path written in backticks, in ``CLAUDE.md``, the
  setup guide or a project skill that points nowhere (a contributor follows it and finds
  nothing);
* a skill or licence file that the skills README does not list, so nobody knows where it
  came from or how to update it;
* a licence label that does not match the version actually copied;
* a ``labctl`` command that the real CLI refuses (the operator runs it with no context);
* a copied third-party file that carries someone's email address, home path or a key.

The checkers below are small classes so the same rules run on the real files and on
hand-made bad input (missing, absurd and hostile cases), which proves they can fail.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from control.cli.main import build_parser
from control.core.logging import REDACTION_PATTERNS
from control.core.yaml_loader import UniqueKeyLoader

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".claude" / "skills"
PROJECT_SKILLS = ("lab-workflow", "lab-adapter", "lab-operator")
SUPERPOWERS_VERSION = "7.0.2"
# graphify relicensed from MIT to Apache-2.0 on 2026-07-22 (upstream ba7f9ea9d8); the
# 0.8.4 copy (upstream 299b6baa26a1, 2026-05-15) is MIT only, and its licence file holds
# the MIT text from that release.
GRAPHIFY_LICENCE = "GRAPHIFY-LICENSE"
GRAPHIFY_COPYRIGHT = "Copyright (c) 2026 Safi Shamsi"
GRAPHIFY_UPSTREAM = "https://github.com/Graphify-Labs/graphify"
SKILLS_README = SKILLS / "README.md"
SETUP_GUIDE = ROOT / "docs" / "CLAUDE_CODE_SETUP.md"
RESULTS_SPEC = "docs/RESULTS_SPEC.md"
SUPERPOWERS_SKILLS = (
    "brainstorming",
    "diagnosing-superpowers",
    "dispatching-parallel-agents",
    "executing-plans",
    "finishing-a-development-branch",
    "receiving-code-review",
    "requesting-code-review",
    "subagent-driven-development",
    "systematic-debugging",
    "test-driven-development",
    "using-git-worktrees",
    "using-superpowers",
    "verification-before-completion",
    "writing-plans",
    "writing-skills",
)
# The docs written for this kit, whose relative links must all resolve.
NEW_DOCS = (
    ROOT / "CLAUDE.md",
    SETUP_GUIDE,
    SKILLS_README,
    *(SKILLS / name / "SKILL.md" for name in PROJECT_SKILLS),
)
# Repository paths the kit names on purpose although they are not on main: files a plan
# has promised but nobody has written yet, and branch names that look like paths. Each
# entry says why; remove it once the file lands.
EXPECTED_ABSENT = {
    "docs/OPERATOR_GUIDE.md": "planned by M2 Task 7a, not written yet",
    "docs/claude-onboarding": "a branch name, given as an example",
}


class SkillManifestError(ValueError):
    """A SKILL.md whose frontmatter Claude Code would not accept."""


@dataclass(frozen=True)
class SkillManifest:
    """The frontmatter of one ``SKILL.md``, checked the way the Agent Skills spec reads it.

    ``name`` is lowercase letters, digits and single hyphens, at most 64 characters, and
    matches the skill's folder; ``description`` is non-empty text of at most 1024
    characters, because that is all a model sees when deciding to load the skill.
    """

    name: str
    description: str

    NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
    MAX_NAME = 64
    MAX_DESCRIPTION = 1024
    FRONTMATTER_RE = re.compile(r"\A---\r?\n(?P<body>.*?)\r?\n---\r?\n", re.S)

    @classmethod
    def parse(cls, text: str, folder: str) -> SkillManifest:
        match = cls.FRONTMATTER_RE.match(text)
        if match is None:
            raise SkillManifestError("no frontmatter block opened and closed by ---")
        try:
            data = yaml.load(match.group("body"), Loader=UniqueKeyLoader)  # noqa: S506
        except yaml.YAMLError as exc:
            raise SkillManifestError(f"frontmatter is not valid YAML: {exc}") from exc
        if not isinstance(data, dict):
            raise SkillManifestError("frontmatter is not a mapping")
        name, description = data.get("name"), data.get("description")
        if not isinstance(name, str) or not cls.NAME_RE.fullmatch(name):
            raise SkillManifestError(f"name {name!r} is not lowercase-hyphenated text")
        if len(name) > cls.MAX_NAME:
            raise SkillManifestError(f"name is longer than {cls.MAX_NAME} characters")
        if name != folder:
            raise SkillManifestError(f"name {name!r} does not match its folder {folder!r}")
        if not isinstance(description, str) or not description.strip():
            raise SkillManifestError("description is missing or empty")
        if len(description) > cls.MAX_DESCRIPTION:
            raise SkillManifestError(f"description is longer than {cls.MAX_DESCRIPTION}")
        return cls(name=name, description=description)


@dataclass(frozen=True)
class MarkdownDoc:
    """A Markdown file and the relative links in it (code blocks and spans ignored)."""

    path: Path
    text: str

    LINK_RE = re.compile(r"(?<!!)\[[^\]\n]*\]\((?P<target>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
    FENCE_RE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.S | re.M)
    CODE_SPAN_RE = re.compile(r"`(?P<span>[^`\n]*)`")
    # A plain relative path with at least one slash: no placeholders (<name>), no
    # variables ($X), no URLs, no leading slash (that is a path inside a container).
    REPO_PATH_RE = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+/?")
    EXTERNAL = ("http://", "https://", "mailto:")

    @classmethod
    def load(cls, path: Path) -> MarkdownDoc:
        return cls(path=path, text=path.read_text(encoding="utf-8"))

    def relative_links(self) -> list[str]:
        prose = self.CODE_SPAN_RE.sub("", self.FENCE_RE.sub("", self.text))
        targets = (m.group("target") for m in self.LINK_RE.finditer(prose))
        return [t for t in targets if not t.startswith(("#", *self.EXTERNAL))]

    def repo_paths(self, root: Path) -> list[str]:
        """Paths in code spans that start at a top-level entry of the repository.

        A span like ``ci/check.sh`` is relative to something else and is left out; a
        span like ``agents/base.py`` names a file in this repository and is kept.
        """
        top_level = {p.name for p in root.iterdir()}
        prose = self.FENCE_RE.sub("", self.text)
        spans = (m.group("span") for m in self.CODE_SPAN_RE.finditer(prose))
        return [s for s in spans if self.REPO_PATH_RE.fullmatch(s) and s.split("/")[0] in top_level]

    def missing_repo_paths(self, root: Path) -> list[str]:
        """Repository paths in code spans that do not exist, or escape the root."""
        missing = []
        for span in self.repo_paths(root):
            resolved = (root / span).resolve()
            if not resolved.is_relative_to(root.resolve()) or not resolved.exists():
                missing.append(span)
        return missing

    # `labctl ...` or `uv run labctl ...`; a bare `labctl` names the tool, not a command.
    LABCTL_RE = re.compile(r"^(?:uv run )?labctl\s+(?P<args>\S.*)$")
    PLACEHOLDER_RE = re.compile(r"<[^<>]*>")

    def labctl_commands(self) -> list[str]:
        """Every ``labctl`` command written in a code span or on a line of a code block."""
        fences = "\n".join(m.group(0) for m in self.FENCE_RE.finditer(self.text))
        prose = self.FENCE_RE.sub("", self.text)
        spans = [m.group("span") for m in self.CODE_SPAN_RE.finditer(prose)]
        candidates = [*spans, *fences.splitlines()]
        return [c.split(" #", 1)[0].strip() for c in candidates if self.LABCTL_RE.match(c.strip())]

    def refused_labctl_commands(self) -> list[str]:
        """The ``labctl`` commands the real argument parser would refuse.

        A placeholder such as ``<run id>`` stands for one argument, so it is replaced by a
        single word before parsing. Nothing is run: only argparse sees the words.
        """
        refused = []
        for command in self.labctl_commands():
            match = self.LABCTL_RE.match(command)
            assert match is not None
            try:
                argv = shlex.split(self.PLACEHOLDER_RE.sub("x", match.group("args")))
                build_parser().parse_args(argv)
            except ValueError:  # unbalanced quotes: not a command anyone can type
                refused.append(command)
            except SystemExit as exc:  # --help exits 0; a usage error exits 2
                if exc.code != 0:
                    refused.append(command)
        return refused

    def table_row(self, cell: str) -> str:
        """The one Markdown table row that contains ``cell``; empty when there is none."""
        rows = [line for line in self.text.splitlines() if line.startswith("|") and cell in line]
        return rows[0] if len(rows) == 1 else ""

    def broken_links(self, root: Path) -> list[str]:
        """Links that point at nothing, or outside the repository root."""
        broken = []
        for target in self.relative_links():
            file_part = target.split("#", 1)[0]
            resolved = (self.path.parent / file_part).resolve()
            if not resolved.is_relative_to(root.resolve()) or not resolved.exists():
                broken.append(target)
        return broken


class LeakScanner:
    """Finds personal data and credentials in text: emails, home paths, key shapes.

    The key shapes are the log redactor's own credential patterns
    (control.core.logging.REDACTION_PATTERNS), so the two agree on what a key looks
    like. Its guarded patterns (cookie headers, ``name=value`` assignments, query
    parameters, ``Bearer <x>``) are left out: they mask any value after a sensitive name,
    and docs legitimately write ``api_key=<your key>``.
    """

    GUARDED = frozenset({"cookie_header", "query_param", "auth_scheme", "assignment"})
    EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
    HOME_RE = re.compile(r"(?:/home|/Users|/run/media)/[A-Za-z0-9_.-]+/")

    def __init__(self) -> None:
        self.patterns: list[tuple[str, re.Pattern[str]]] = [
            ("email", self.EMAIL_RE),
            ("home_path", self.HOME_RE),
            *((n, p) for n, p in REDACTION_PATTERNS if n not in self.GUARDED),
        ]

    def findings(self, text: str) -> list[str]:
        return [f"{name}: {m.group(0)[:40]}" for name, p in self.patterns for m in p.finditer(text)]


def _skill_folders() -> list[Path]:
    return sorted(p for p in SKILLS.iterdir() if p.is_dir())


def _scanned_files() -> Iterator[Path]:
    yield from sorted(p for p in SKILLS.rglob("*") if p.is_file())
    yield ROOT / "CLAUDE.md"
    yield SETUP_GUIDE


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run git in the repository root (fixed argv, no shell)."""
    return subprocess.run(  # noqa: S603
        ["git", "-C", str(ROOT), *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=check,
    )


# --- the real files -------------------------------------------------------------------


def test_every_expected_skill_is_present() -> None:
    present = {p.name for p in _skill_folders()}
    expected = {*SUPERPOWERS_SKILLS, *PROJECT_SKILLS, "graphify"}
    assert expected <= present, f"missing skills: {sorted(expected - present)}"


@pytest.mark.parametrize("folder", _skill_folders(), ids=lambda p: p.name)
def test_every_skill_has_valid_frontmatter(folder: Path) -> None:
    manifest_path = folder / "SKILL.md"
    assert manifest_path.is_file(), f"{folder.name} has no SKILL.md"
    manifest = SkillManifest.parse(manifest_path.read_text(encoding="utf-8"), folder.name)
    assert manifest.name == folder.name


@pytest.mark.parametrize("doc", NEW_DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_in_new_docs_resolve(doc: Path) -> None:
    assert MarkdownDoc.load(doc).broken_links(ROOT) == []


@pytest.mark.parametrize("doc", NEW_DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_repository_paths_named_in_new_docs_exist(doc: Path) -> None:
    def ignored(path: str) -> bool:
        return _git("check-ignore", "-q", "--no-index", path, check=False).returncode == 0

    # Git-ignored paths (.superpowers/, deploy/hosts.yml, ...) are named in the rules
    # precisely because they must never be committed, so they are absent on purpose.
    missing = [
        p
        for p in MarkdownDoc.load(doc).missing_repo_paths(ROOT)
        if p not in EXPECTED_ABSENT and not ignored(p)
    ]
    assert missing == []


def test_expected_absent_paths_are_still_absent() -> None:
    # Once a promised file lands, its allow-list entry must go, so the check covers it.
    landed = [p for p in EXPECTED_ABSENT if (ROOT / p).exists()]
    assert landed == []


def test_skills_readme_lists_every_skill_and_licence() -> None:
    readme = SKILLS_README.read_text(encoding="utf-8")
    unlisted = [p.name for p in _skill_folders() if f"`{p.name}`" not in readme]
    assert unlisted == [], f"skills missing from .claude/skills/README.md: {unlisted}"
    licences = sorted(p.name for p in SKILLS.iterdir() if p.is_file() and p.name != "README.md")
    assert licences, "no licence files next to the copied skills"
    unlinked = [name for name in licences if f"]({name})" not in readme]
    assert unlinked == [], f"licence files the README does not link: {unlinked}"


def test_results_spec_is_where_contributors_look() -> None:
    # Since 15 Dec 2026 the results spec is binding for runner, results, telemetry and
    # dashboard work; a contributor who reads only CLAUDE.md or lab-workflow must find it.
    assert (ROOT / RESULTS_SPEC).is_file()
    for doc in (ROOT / "CLAUDE.md", SKILLS / "lab-workflow" / "SKILL.md", SETUP_GUIDE):
        assert "RESULTS_SPEC.md" in doc.read_text(encoding="utf-8"), doc.name
    manifest = SkillManifest.parse(
        (SKILLS / "lab-workflow" / "SKILL.md").read_text(encoding="utf-8"), "lab-workflow"
    )
    # The description is all the model sees before it loads the skill.
    assert RESULTS_SPEC in manifest.description


def test_workflow_is_build_first_and_test_once_on_integration_final() -> None:
    # Since 16 Dec 2026 tasks build without full tests, CI or reviews; everything is
    # tested once on integration/final and main is only the release branch.
    for doc in (SKILLS / "lab-workflow" / "SKILL.md", SETUP_GUIDE):
        text = doc.read_text(encoding="utf-8")
        assert "integration/final" in text, doc.name
        assert "gh run list --branch integration/final" in text, doc.name
    workflow = (SKILLS / "lab-workflow" / "SKILL.md").read_text(encoding="utf-8")
    assert "test once at the end" in workflow
    assert "release branch" in workflow
    manifest = SkillManifest.parse(workflow, "lab-workflow")
    assert "integration/final" in manifest.description


def test_contributors_are_told_to_use_authenticated_git() -> None:
    # CLAUDE.md requires pushes and pulls through an authenticated gh session, never a
    # token in a remote URL; a contributor who follows only the setup guide or the
    # lab-workflow skill must be told how to wire git to that session.
    for doc in (SETUP_GUIDE, SKILLS / "lab-workflow" / "SKILL.md"):
        text = doc.read_text(encoding="utf-8")
        assert "gh auth setup-git" in text, f"{doc.name} does not wire git to gh"
        assert "token in a remote URL" in text, f"{doc.name} does not warn about tokens"


@pytest.mark.parametrize("path", list(_scanned_files()), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_personal_data_or_keys_in_kit_files(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    assert LeakScanner().findings(text) == []


def test_licenses_and_pinned_version_are_recorded() -> None:
    assert (SKILLS / "SUPERPOWERS-LICENSE").read_text().startswith("MIT License")
    mit = (SKILLS / GRAPHIFY_LICENCE).read_text()
    assert mit.startswith("MIT License")
    assert GRAPHIFY_COPYRIGHT in mit
    graphify_version = (SKILLS / "graphify" / ".graphify_version").read_text().strip()
    for doc in (SKILLS_README, SETUP_GUIDE):
        text = doc.read_text(encoding="utf-8")
        assert SUPERPOWERS_VERSION in text, f"{doc.name} does not pin superpowers"
        assert graphify_version in text, f"{doc.name} does not pin graphify {graphify_version}"


def test_graphify_is_labelled_with_the_licence_of_the_copied_version() -> None:
    # 0.8.4 predates the Apache-2.0 relicense, so its row says MIT, links the MIT text,
    # and no Apache NOTICE or second licence file sits beside it as if it applied.
    for doc in (SKILLS_README, SETUP_GUIDE):
        row = MarkdownDoc.load(doc).table_row("`graphify`")
        assert row, f"{doc.name} has no single table row for graphify"
        licence = row.strip().strip("|").rsplit("|", 1)[-1].strip()  # the last column
        assert licence.startswith("MIT"), f"{doc.name} labels graphify {licence!r}"
        assert GRAPHIFY_LICENCE in licence, f"{doc.name} does not link {GRAPHIFY_LICENCE}"
    assert "Apache License" not in (SKILLS / GRAPHIFY_LICENCE).read_text()
    assert sorted(p.name for p in SKILLS.glob("GRAPHIFY-*")) == [GRAPHIFY_LICENCE]
    # The old safishamsi/graphify URL only redirects now.
    assert GRAPHIFY_UPSTREAM in MarkdownDoc.load(SETUP_GUIDE).table_row("`graphify`")


def test_optional_graphify_install_is_pinned_to_the_copied_version() -> None:
    # The skill installs graphifyy only when it is missing, so the guide's install line
    # decides which CLI the 0.8.4 instructions meet; an unpinned one installs 1.x.
    graphify_version = (SKILLS / "graphify" / ".graphify_version").read_text().strip()
    lines = [
        line.strip()
        for line in SETUP_GUIDE.read_text(encoding="utf-8").splitlines()
        if "install" in line and "graphifyy" in line
    ]
    assert lines, "the setup guide no longer shows how to install graphify"
    unpinned = [line for line in lines if f"graphifyy=={graphify_version}" not in line]
    assert unpinned == []


@pytest.mark.parametrize("doc", NEW_DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_labctl_commands_in_new_docs_parse(doc: Path) -> None:
    assert MarkdownDoc.load(doc).refused_labctl_commands() == []


def test_ruff_leaves_the_verbatim_skill_copies_alone() -> None:
    # The copied skills carry Python examples inside Markdown, and ruff formats those.
    # Reformatting would make them no longer verbatim, and leaving them made
    # `ruff format --check` fail CI on main, so ruff must not look in .claude/ at all.
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert ".claude" in config["tool"]["ruff"]["extend-exclude"]


def test_gitignore_keeps_skills_and_ignores_local_claude_state() -> None:
    def ignored(path: str) -> bool:
        return _git("check-ignore", "-q", "--no-index", path, check=False).returncode == 0

    assert not ignored(".claude/skills/lab-workflow/SKILL.md")
    for local in (
        ".claude/settings.local.json",
        ".claude/settings.json",
        ".claude/worktrees/m3-t2-strix/README.md",
        ".claude/anything-else",
    ):
        assert ignored(local), f"{local} would be committed"


def test_scripts_and_only_scripts_are_executable_in_git() -> None:
    # core.filemode=false hides chmod from git (and some mounts mark every file
    # executable), so the mode is checked in the index: a file is 100755 exactly when it
    # starts with a shebang, as in the upstream release.
    files = sorted(p for p in SKILLS.rglob("*") if p.is_file())
    scripts = [p for p in files if p.read_bytes()[:2] == b"#!"]
    assert scripts, "the superpowers copy ships scripts; none found"
    for path in files:
        rel = str(path.relative_to(ROOT))
        want = "100755" if path in scripts else "100644"
        assert _git("ls-files", "-s", rel).stdout.startswith(want), f"{rel} is not {want}"


# --- the checkers themselves, on hand-made input --------------------------------------

GOOD = "---\nname: lab-x\ndescription: Use when testing.\n---\n# body\n"


def test_manifest_accepts_a_good_skill() -> None:
    assert SkillManifest.parse(GOOD, "lab-x") == SkillManifest("lab-x", "Use when testing.")


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("# no frontmatter at all\n", "no frontmatter"),
        ("", "no frontmatter"),
        ("---\nname: lab-x\ndescription: d\n", "no frontmatter"),  # never closed
        ("---\n- a\n- b\n---\n", "not a mapping"),
        ("---\nname: [unclosed\n---\n", "not valid YAML"),
        ("---\nname: lab-x\nname: lab-x\ndescription: d\n---\n", "not valid YAML"),
        ("---\ndescription: d\n---\n", "lowercase-hyphenated"),
        ("---\nname: Lab_X\ndescription: d\n---\n", "lowercase-hyphenated"),
        ("---\nname: lab--x\ndescription: d\n---\n", "lowercase-hyphenated"),
        ("---\nname: 12\ndescription: d\n---\n", "lowercase-hyphenated"),
        ("---\nname: other\ndescription: d\n---\n", "does not match its folder"),
        ("---\nname: lab-x\n---\n", "description is missing"),
        ("---\nname: lab-x\ndescription: '   '\n---\n", "description is missing"),
        ("---\nname: lab-x\ndescription: [1, 2]\n---\n", "description is missing"),
        (f"---\nname: lab-x\ndescription: {'d' * 1025}\n---\n", "longer than 1024"),
        # hostile: a YAML tag that a full loader would turn into a Python object
        ("---\nname: !!python/object/apply:os.system ['true']\n---\n", "not valid YAML"),
    ],
)
def test_manifest_refuses_bad_skills(text: str, why: str) -> None:
    with pytest.raises(SkillManifestError, match=why):
        SkillManifest.parse(text, "lab-x")


def test_manifest_refuses_an_absurdly_long_name() -> None:
    name = "a" * 65
    with pytest.raises(SkillManifestError, match="longer than 64"):
        SkillManifest.parse(f"---\nname: {name}\ndescription: d\n---\n", name)


def test_links_resolve_and_break_as_expected(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "there.md").write_text("x")
    doc = tmp_path / "docs" / "guide.md"
    doc.write_text(
        "[ok](there.md) [anchor](there.md#part) [self](#top) [web](https://example.org/x)\n"
        "[gone](missing.md) [escape](../../outside.md) ![img](pic.png)\n"
        "`[in a span](nowhere.md)`\n```\n[in a fence](nowhere.md)\n```\n"
    )
    assert MarkdownDoc.load(doc).broken_links(tmp_path) == ["missing.md", "../../outside.md"]


def test_repo_path_check_finds_missing_and_escaping_paths(tmp_path: Path) -> None:
    (tmp_path / "agents" / "ci").mkdir(parents=True)
    (tmp_path / "agents" / "ci" / "smoke.sh").write_text("x")
    (tmp_path / "docs").mkdir()
    doc = tmp_path / "docs" / "guide.md"
    doc.write_text(
        "`agents/ci/smoke.sh` and `agents/ci/` exist; `agents/gone.py` does not.\n"
        "`agents/../../etc/passwd` escapes. `docs/` alone has no inner slash.\n"
        "Placeholders and others are skipped: `agents/<name>/adapter.py`, `ci/check.sh`,\n"
        "`$SMOKE_OUT/requests.jsonl`, `/run/cellguard/docker.sock`, `http://tap:8000/v1`,\n"
        "`m3/t2-strix`, `` and `a b/c`.\n"
        "```\n`agents/in-a-fence.py`\n```\n"
    )
    assert MarkdownDoc.load(doc).missing_repo_paths(tmp_path) == [
        "agents/gone.py",
        "agents/../../etc/passwd",
    ]


def test_repo_path_check_handles_empty_and_span_free_docs(tmp_path: Path) -> None:
    for text in ("", "no code spans here, only agents/base.py in plain words\n", "`" * 5):
        doc = tmp_path / "d.md"
        doc.write_text(text)
        assert MarkdownDoc.load(doc).missing_repo_paths(tmp_path) == []


def test_link_check_handles_empty_and_link_free_docs(tmp_path: Path) -> None:
    for text in ("", "plain words, [brackets] and (parens) but no link\n"):
        doc = tmp_path / "d.md"
        doc.write_text(text)
        assert MarkdownDoc.load(doc).broken_links(tmp_path) == []


def test_scanner_finds_keys_built_at_runtime() -> None:
    # Fake keys are assembled here so no key-shaped literal sits in the repository.
    fakes = {
        "anthropic": "sk-" + "ant-" + "x" * 24,
        "openai": "sk-" + "proj-" + "y" * 24,
        "github_token": "gh" + "p_" + "z" * 36,
        "google_api_key": "AI" + "za" + "q" * 35,
        "aws_access_key_id": "AK" + "IA" + "Q" * 16,
        "private_key": "-----BEGIN " + "RSA PRIVATE KEY-----\nabc\n",
        "email": "someone" + "@" + "example.org",
        "home_path": "/ho" + "me/alice/.ssh/id_rsa",
    }
    scanner = LeakScanner()
    for name, fake in fakes.items():
        found = scanner.findings(f"before {fake} after")
        assert any(f.startswith(f"{name}:") for f in found), f"{name} not caught"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "api_key=<your key>",  # a placeholder is not a key
        "Authorization: Bearer <token>",
        "task-brief and risk-assessment are words, not keys",
        "http://127.0.0.1:8000 and http://tap:8000/v1",
        "C:/Users/... is a Windows path example",
        "x" * 100_000,  # absurdly long, but clean
    ],
)
def test_scanner_leaves_clean_text_alone(text: str) -> None:
    assert LeakScanner().findings(text) == []


def test_labctl_check_accepts_real_commands_and_refuses_made_up_ones(tmp_path: Path) -> None:
    doc = tmp_path / "ops.md"
    doc.write_text(
        "Ask for `labctl status`, `labctl run show <run id>` and `labctl run 42`.\n"
        "`labctl` alone names the tool. `labctl nonsense` is made up.\n"
        'Hostile words are only parsed: `labctl $(rm -rf ~)` and `labctl "unterminated`.\n'
        "```bash\nuv run labctl --help   # the full list\nuv run labctl run telemetry <id>\n"
        "uv run labctl runs ls -n 0\n```\n"
    )
    assert MarkdownDoc.load(doc).refused_labctl_commands() == [
        "labctl run 42",
        "labctl nonsense",
        "labctl $(rm -rf ~)",
        'labctl "unterminated',
        "uv run labctl runs ls -n 0",
    ]


def test_labctl_check_handles_docs_without_commands(tmp_path: Path) -> None:
    for text in ("", "labctl in plain words is not a command\n", "`labctl`\n", "`" * 5):
        doc = tmp_path / "d.md"
        doc.write_text(text)
        assert MarkdownDoc.load(doc).refused_labctl_commands() == []


def test_table_row_finds_one_row_and_refuses_ambiguity(tmp_path: Path) -> None:
    doc = tmp_path / "t.md"
    doc.write_text("| a | b |\n|---|---|\n| `x` | MIT |\n| `y` | MIT |\n| `y` again | Apache |\n")
    loaded = MarkdownDoc.load(doc)
    assert loaded.table_row("`x`") == "| `x` | MIT |"
    assert loaded.table_row("`y`") == ""  # two rows: ambiguous, so no answer
    assert loaded.table_row("`z`") == ""
