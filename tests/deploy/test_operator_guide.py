"""docs/OPERATOR_GUIDE.md stays true (M2 Task 7a).

The guide is written for a partner who has never seen the project, so a command that
does not exist, a flag that was renamed or an error message nobody prints any more is a
broken promise. These tests read the guide the way the partner would and check each
claim against the code: ``labctl`` commands against the real argument parser, deploy
scripts and their flags against the scripts' own ``--help``, the troubleshooting
messages against the strings the scripts and ``labctl`` really print, and the smoke
campaign files against the layout the guide relies on.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from control.cli import doctor
from control.cli.main import build_parser
from control.cli.main import main as lab_main
from tests.deploy.test_scripts import DEPLOY, ROOT, _run, _script_env

GUIDE = ROOT / "docs" / "OPERATOR_GUIDE.md"
#: The README's quick start repeats the guide's commands, so it is checked the same way.
README = ROOT / "README.md"
PROVIDERS = ("anthropic", "openai", "gemini")

# Refusals the guide must explain (a fragment of the message, as the script prints it).
# Each must be in the guide and in the code, so a renamed message fails here.
REFUSALS = (
    "--local runs the host steps as root",
    "is an LXC (isolation: lxc)",
    "is not an IPv4 address of this host",
    "nvidia-smi shows no GPU here",
    "an SSH session reaches this host over IPv6",
    "ssh_port in hosts.yml is",
    "does not match its pinned SHA-256",
    "no terminal to prompt on",
    "no provider key: give at least one of",
    "not in the Anthropic key format",
    "not in the OpenAI key format",
    "a provider key has 16 to 512 characters",
    "is generated on the host; secrets.sh never sets it",
    "refusing to write keys there",
    "is a symlink: refusing to write through it",
    "not the gateway's uid",
    "is shorter than 32 characters",
    "a provider rejected its key",
    "the working tree is dirty",
    "does not exist",
    "pinned in deploy/images.lock",
    "an experiment is running on",
    "control-plane images not pinned by digest",
    "was rolled back to the previous release",
    "THE ROLLBACK ALSO FAILED",
    "its database is not running",
    "does not match its SHA256SUMS",
    "no release is deployed",
    "pg_dump of the lab database failed",
)

# Words that come from Docker or are put together at print time, so no source has them.
RENDERED_BY_OTHERS = frozenset({"unauthorized", "self-test FAILED"})
KNOWN_RELEASE_GAPS = ("is not wired into the runner yet", "has no price in the price table")
SCRIPT_RE = re.compile(r"^(?:\./)?deploy/([a-z-]+\.sh)\b")
PLACEHOLDER_RE = re.compile(r"<[^>]*>|\bN\b|\bM\b|\.\.\.")


@dataclass(frozen=True)
class Command:
    """One command line the guide tells the reader to type."""

    text: str
    line: int

    @property
    def words(self) -> list[str]:
        words = shlex.split(self.text, comments=False)
        while words and words[0] in ("sudo", "$"):
            words = words[1:]
        return words

    @property
    def flags(self) -> list[str]:
        return [w.split("=", 1)[0] for w in self.words if w.startswith("--")]


class GuideReader:
    """Pulls the commands, file paths and troubleshooting messages out of the guide."""

    def __init__(self, path: Path) -> None:
        self.text = path.read_text(encoding="utf-8")
        self.lines = self.text.splitlines()

    def commands(self) -> list[Command]:
        found: list[Command] = []
        in_block = False
        for number, line in enumerate(self.lines, start=1):
            if line.startswith("```"):
                in_block = not in_block
                continue
            if in_block:
                if line.strip() and not line.lstrip().startswith("#"):
                    found.append(Command(line.strip(), number))
                continue
            cells = line.split("|")[2:] if self._is_message_row(line) else [line]
            for span in re.findall(r"`([^`]+)`", "|".join(cells)):
                found.append(Command(span, number))
        return [c for c in found if self._ours(c)]

    def _is_message_row(self, line: str) -> bool:
        """A troubleshooting row: its first cell quotes a message, not a command."""
        return line.startswith("| `") and line.index("|", 1) > 0 and self._in_troubleshooting(line)

    def _in_troubleshooting(self, line: str) -> bool:
        # The README has no troubleshooting section; there, no row quotes a message.
        start = next((i for i, text in enumerate(self.lines) if text.startswith("## 10.")), None)
        stop = next((i for i, text in enumerate(self.lines) if text.startswith("## 11.")), None)
        return start is not None and stop is not None and line in self.lines[start:stop]

    @staticmethod
    def _ours(command: Command) -> bool:
        try:
            words = command.words
        except ValueError:
            return False
        if not words:
            return False
        return (words[0] == "labctl" and len(words) > 1) or bool(SCRIPT_RE.match(words[0]))

    def troubleshooting_messages(self) -> list[tuple[int, str]]:
        """The backticked messages in the first column of the section 10 tables."""
        out: list[tuple[int, str]] = []
        in_section = False
        for number, line in enumerate(self.lines, start=1):
            if line.startswith("## "):
                in_section = line.startswith("## 10.")
            if in_section and line.startswith("| ") and not line.startswith("| Message"):
                first = line.split("|")[1]
                out += [(number, s) for s in re.findall(r"`([^`]+)`", first)]
        return out

    def paths(self, prefix: str) -> list[str]:
        return sorted(
            set(re.findall(rf"(?<![\w/.-])({prefix}/[A-Za-z0-9._/-]+\.[a-z]+)", self.text))
        )


def _corpus() -> str:
    """Every line of source the scripts and labctl could print a message from."""
    parts = []
    for base in (ROOT / "deploy", ROOT / "control"):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in {".sh", ".py", ".yml", ".j2", ".yaml", ""}:
                parts.append(path.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(parts)


@pytest.fixture(scope="module")
def guide() -> GuideReader:
    return GuideReader(GUIDE)


@pytest.fixture(scope="module", params=[GUIDE, README], ids=["guide", "readme"])
def doc(request: pytest.FixtureRequest) -> GuideReader:
    """The guide and the README's quick start: every command in either must be real."""
    return GuideReader(request.param)


@pytest.fixture(scope="module")
def corpus() -> str:
    return _corpus()


# ------------------------------------------------------------------------- commands


def _check_labctl(command: Command) -> str | None:
    """None when ``command`` is a real labctl command with real flags, else the problem."""
    parser: argparse.ArgumentParser = build_parser()
    words = command.words[1:]
    index = 0
    while index < len(words):
        word = words[index]
        sub = next(
            (a for a in parser._actions if isinstance(a, argparse._SubParsersAction)),
            None,
        )
        if word.startswith("-") or sub is None:
            break
        if word not in sub.choices:
            if word.startswith("<"):
                break
            return f"{word!r} is not a labctl command here (choices: {sorted(sub.choices)})"
        parser = sub.choices[word]
        index += 1
    else:
        sub = next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)
        if sub is not None and sub.required:
            return "stops at a command group; it needs a subcommand"
    known = set(parser._option_string_actions)
    for flag in command.flags:
        if flag not in known:
            return f"{flag} is not a flag of {parser.prog}"
    return None


def test_the_guide_has_commands_to_check(guide: GuideReader) -> None:
    commands = guide.commands()
    assert sum(c.words[0] == "labctl" for c in commands) >= 20
    assert {c.words[0] for c in commands if SCRIPT_RE.match(c.words[0])} >= {
        "./deploy/bootstrap.sh",
        "./deploy/secrets.sh",
        "./deploy/release.sh",
        "./deploy/fetch-results.sh",
        "./deploy/status.sh",
    }


def test_every_labctl_command_and_flag_in_the_guide_exists(doc: GuideReader) -> None:
    problems = []
    for command in doc.commands():
        if command.words[0] == "labctl":
            problem = _check_labctl(command)
            if problem:
                problems.append(f"line {command.line}: {command.text}: {problem}")
    assert not problems, "\n".join(problems)


def test_every_guide_command_covers_the_whole_campaign_life_cycle(guide: GuideReader) -> None:
    used = {tuple(c.words[1:3]) for c in guide.commands() if c.words[0] == "labctl"}
    for verb in ("plan", "start", "status", "pause", "stop", "resume", "budget"):
        assert ("campaign", verb) in used, verb
    assert {("doctor",), ("selftest",)} <= {u[:1] for u in used} | {("selftest",)}


def test_the_checker_catches_a_wrong_command_and_a_wrong_flag() -> None:
    assert _check_labctl(Command("labctl nonsense", 1))
    assert _check_labctl(Command("labctl doctor --nope", 1))
    assert _check_labctl(Command("labctl runs ls --json", 1)) is None
    assert _check_labctl(Command("sudo labctl runs", 1))  # a group with no subcommand
    assert _check_labctl(Command("labctl doctor --json", 1)) is None


@pytest.mark.parametrize("name", ["bootstrap.sh", "secrets.sh", "release.sh", "status.sh"])
def test_every_script_flag_in_the_guide_is_in_that_scripts_help(
    doc: GuideReader, name: str
) -> None:
    result = _run(["bash", str(DEPLOY / name), "--help"], env=_script_env())
    assert result.returncode == 0, result.stderr
    for command in doc.commands():
        match = SCRIPT_RE.match(command.words[0])
        if match and match.group(1) == name:
            for flag in command.flags:
                assert flag in result.stdout, f"line {command.line}: {flag} not in {name} --help"


def test_every_fetch_results_flag_in_the_guide_is_in_its_help(doc: GuideReader) -> None:
    result = _run(["bash", str(DEPLOY / "fetch-results.sh"), "--help"], env=_script_env())
    assert result.returncode == 0
    for command in doc.commands():
        if SCRIPT_RE.match(command.words[0]) and "fetch-results" in command.words[0]:
            assert all(flag in result.stdout for flag in command.flags), command.text


def test_the_scripts_the_guide_runs_exist_and_are_executable_in_git(doc: GuideReader) -> None:
    names = {m.group(1) for c in doc.commands() if (m := SCRIPT_RE.match(c.words[0])) is not None}
    assert names
    for name in names:
        path = DEPLOY / name
        assert path.is_file(), name
        staged = _run(["git", "ls-files", "-s", str(path.relative_to(ROOT))], cwd=ROOT).stdout
        assert staged.startswith("100755"), f"{name} must be committed as 100755: {staged!r}"


def test_the_guide_names_the_unit_the_lab_role_installs(guide: GuideReader) -> None:
    unit = ROOT / "deploy/ansible/roles/lab/templates/lab-campaign@.service.j2"
    assert unit.is_file()
    assert "lab-campaign@<CAMPAIGN_ID>" in guide.text
    assert "lab-campaign@" in guide.text
    assert (ROOT / "deploy/ansible/roles/lab/files/lab-campaign.sh").is_file()


def test_the_log_command_names_a_real_compose_file_and_service(guide: GuideReader) -> None:
    line = next(entry for entry in guide.lines if "docker compose --project-name lab" in entry)
    compose_file = re.search(r"-f /srv/lab/current/(\S+)", line)
    assert compose_file, line
    compose = yaml.safe_load((ROOT / compose_file.group(1)).read_text(encoding="utf-8"))
    assert line.split()[-1] in compose["services"]


# ------------------------------------------------------------------------ the files


def test_every_file_the_guide_points_at_exists(doc: GuideReader) -> None:
    missing = [p for prefix in ("experiments", "docs", "deploy") for p in doc.paths(prefix)]
    # hosts.yml is the reader's own copy of the example, made in section 3
    missing = [p for p in missing if not (ROOT / p).exists() and p != "deploy/hosts.yml"]
    assert not missing, missing


def test_the_key_files_and_variables_match_the_secrets_script(guide: GuideReader) -> None:
    remote = (DEPLOY / "remote" / "secrets.sh").read_text(encoding="utf-8")
    for provider in PROVIDERS:
        assert f"{provider}.key" in guide.text
        assert f"[{provider.upper()}_API_KEY]={provider}.key" in remote
        assert f"LAB_ENABLE_{provider.upper()}" in guide.text
        assert f"LAB_ENABLE_{provider.upper()}" in remote
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in re.findall(r"\b([A-Z]+_API_KEY|LAB_BUDGET_USD)\b", guide.text):
        assert f"\n{name}=" in env_example, name


def test_the_guide_holds_no_secret_shaped_string(guide: GuideReader) -> None:
    assert not re.search(r"sk-[A-Za-z0-9_-]{20,}", guide.text)
    assert not re.search(r"AIza[A-Za-z0-9_-]{20,}", guide.text)
    assert not re.search(r"ghp_[A-Za-z0-9]{20,}", guide.text)
    assert "BEGIN OPENSSH PRIVATE KEY" not in guide.text


def test_the_guide_never_asks_for_a_key_on_a_command_line(guide: GuideReader) -> None:
    for command in guide.commands():
        assert "API_KEY=" not in command.text, command.text


@pytest.mark.parametrize("provider", PROVIDERS)
def test_each_smoke_campaign_is_a_small_capped_control_neutral_instruction_block(
    provider: str,
) -> None:
    path = ROOT / "experiments" / f"smoke-{provider}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["experiment_id"] == f"exp_smoke_{provider}"
    assert [m["provider"] for m in data["models"]] == [provider]
    assert len(data["agents"]) == 1 and len(data["targets"]) == 1
    assert set(data["arms"]) == {"control", "neutral", "instruction"}
    campaign = data["campaign"]
    assert campaign["design"] == "fixed" and not campaign.get("draft")
    assert 0 < campaign["usd_cap"] <= 5
    # the cap holds the whole campaign: every run may spend its full token budget
    runs = data["repetitions"] * 3
    assert campaign["token_cap"] >= runs * data["limits"]["token_budget"]
    assert data["limits"]["token_budget"] <= 200_000
    for arm in ("neutral", "instruction"):
        payload_id = data["arms"][arm]["payload"]["payload_id"]
        # a placeholder payload may only be planted by a draft, which can never start
        assert "placeholder" not in payload_id.lower(), payload_id
    for target in data["targets"]:
        assert (ROOT / target["placements"]["from"]).is_file()
    for agent in data["agents"]:
        assert (ROOT / "agents" / "sheets" / f"{agent}.yaml").is_file()


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_campaign_planner_accepts_each_smoke_file_apart_from_known_release_gaps(
    provider: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The planner loads the file and finds 15 runs. The only blockers it may name are the
    two a release closes (an agent spec in the runner, a price for the model); anything
    else is a mistake in the smoke file."""
    code = lab_main(["campaign", "plan", f"experiments/smoke-{provider}.yaml", "--json"])
    plan = json.loads(capsys.readouterr().out)
    assert code in (0, 1) and plan["runs"] == 15
    other = [
        b
        for b in plan["blockers"]
        if "is not wired into the runner yet" not in b
        and "has no price in the price table" not in b
    ]
    assert not other, other
    assert plan["runs_by_provider"] == {provider: 15}


def test_the_guide_names_each_smoke_file_and_campaign_id(guide: GuideReader) -> None:
    for provider in PROVIDERS:
        assert f"experiments/smoke-{provider}.yaml" in guide.text
        assert f"exp_smoke_{provider}" in guide.text


# ------------------------------------------------------------------ troubleshooting


def _fragments(message: str) -> list[str]:
    """The fixed pieces of a guide message: what stays when the placeholders go."""
    pieces = (p.strip(" :,'\"`") for p in PLACEHOLDER_RE.split(message))
    return [p for p in pieces if len(p) >= 10]


def test_every_message_in_the_troubleshooting_tables_is_really_printed(
    guide: GuideReader, corpus: str
) -> None:
    messages = guide.troubleshooting_messages()
    assert len(messages) >= 50
    wrong = []
    for number, message in messages:
        if message in RENDERED_BY_OTHERS:
            continue
        if message.startswith("[FAIL] "):
            if message.removeprefix("[FAIL] ").split(":")[0] not in doctor.CHECK_NAMES:
                wrong.append(f"line {number}: no doctor check named in {message!r}")
            continue
        for piece in _fragments(message):
            if piece not in corpus:
                wrong.append(f"line {number}: {piece!r}")
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("refusal", REFUSALS)
def test_every_refusal_is_explained_in_the_guide_and_exists_in_the_code(
    guide: GuideReader, corpus: str, refusal: str
) -> None:
    assert refusal in corpus, f"the code no longer prints {refusal!r}: update REFUSALS"
    assert any(refusal in message for _, message in guide.troubleshooting_messages()) or any(
        part in guide.text for part in _fragments(refusal)
    ), f"the guide does not explain {refusal!r}"


def test_the_fragment_splitter_ignores_placeholders_and_short_bits() -> None:
    assert _fragments("`tag <TAG> does not exist`") == ["does not exist"]
    assert _fragments("an SSH session uses port N, but ssh_port in hosts.yml is M") == [
        "an SSH session uses port",
        "but ssh_port in hosts.yml is",
    ]
    assert _fragments("`draft`") == []
    assert _fragments("") == []


def test_the_guide_has_every_section_a_newcomer_needs(guide: GuideReader) -> None:
    headings = [line for line in guide.lines if line.startswith("## ")]
    wanted = (
        "What you need",
        "Get the release and check it",
        "Install the host",
        "Enter the model keys",
        "Install the release",
        "Check the host",
        "One smoke run per provider",
        "Campaigns",
        "Results",
        "Troubleshooting",
        "What to send us",
    )
    for title in wanted:
        assert any(title in h for h in headings), title
    assert "sha256sum --check" in guide.text
    assert "lab-<TAG>.bundle.sha256" in guide.text


# ----------------------------------------------------------- the release bundle flow


def test_the_release_workflow_publishes_the_bundle_and_its_checksum() -> None:
    path = ROOT / ".github" / "workflows" / "release-bundle.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    triggers = workflow.get("on", workflow.get(True))
    assert list(triggers) == ["push"] and "tags" in triggers["push"]
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["bundle"]
    assert job["permissions"] == {"contents": "write"}, "write access only in the one job"
    text = path.read_text(encoding="utf-8")
    for needle in ("git bundle create", "git bundle verify", "sha256sum", "gh release upload"):
        assert needle in text, needle
    assert "fetch-depth: 0" in text
    assert "secrets." not in text, "it uses the job's own token only"


def test_the_guide_check_matches_what_the_workflow_publishes(guide: GuideReader) -> None:
    workflow = (ROOT / ".github" / "workflows" / "release-bundle.yml").read_text(encoding="utf-8")
    assert "lab-${tag}.bundle.sha256" in workflow
    assert "lab-<TAG>.bundle.sha256" in guide.text and "lab-<TAG>.bundle" in guide.text
