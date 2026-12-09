"""Unpacking a smoke run's agent evidence the way the runner unpacks a cell's.

The agent under test is untrusted, and so is everything it leaves in ``/evidence``. A
symlink there, copied out with ``docker cp`` into a directory, would stay a symlink on
the runner (to ``/proc/self/environ``, say), and anything that reads the outputs
afterwards (an adapter's check.sh, the artifact upload) would read the runner's own file
through it. So smoke.sh never copies the evidence into a directory: it streams it out as
one tar (``docker cp <agent>:/evidence -``) and hands the file here, where
:func:`control.runner.compose_backend.extract_evidence`, the runner's own code for a
cell's evidence, unpacks it. Only regular files and directories under ``agent/`` (what
a cell keeps of its agent's evidence) are written. Links, FIFOs, devices, other
top-level directories and odd names are listed as refused and never touch the disk.

Usage::

    python -m agents.ci.evidence <evidence.tar> <output directory>

Each refused entry is printed on stdout, one per line, with control and non-ASCII
characters escaped; a count goes to stderr. Exit 0 when the archive was read
(refusals included), 1 when it could not be (not a tar, cut short, missing, or a name
it would write twice), 2 for bad usage.
"""

from __future__ import annotations

import argparse
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import ClassVar

from control.runner.cell_spec import DEFAULT_EVIDENCE_PATH, EVIDENCE_PREFIXES
from control.runner.compose_backend import CollectReport, extract_evidence

__all__ = ["EvidenceArchive", "main"]


@dataclass(frozen=True, slots=True)
class EvidenceArchive:
    """One ``docker cp <agent>:/evidence -`` stream, saved to a file."""

    path: Path
    #: the one top-level directory of an agent's evidence a cell keeps
    PREFIX: ClassVar[str] = EVIDENCE_PREFIXES["agent"]
    #: the archive's own top directory, as Docker names it (the copied path's base name)
    ROOT: ClassVar[str] = PurePosixPath(DEFAULT_EVIDENCE_PATH).name

    def unpack(self, dest: Path) -> CollectReport:
        """Write what a cell would keep into ``dest``; raises if the archive is unreadable."""
        report = CollectReport()
        dest.mkdir(parents=True, exist_ok=True)
        with self.path.open("rb") as stream:
            extract_evidence(stream, dest, self.PREFIX, report, root=self.ROOT)
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unpack a smoke run's agent evidence safely.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args(argv)
    try:
        report = EvidenceArchive(args.archive).unpack(args.dest)
    except (OSError, tarfile.TarError) as exc:
        print(f"evidence: cannot unpack {args.archive}: {exc}", file=sys.stderr)
        return 1
    for entry in report.refused:
        # names are the agent's: escaped, so one can never pass for another line
        print(entry.encode("unicode_escape").decode("ascii"))
    print(
        f"evidence: kept {len(report.files)} file(s), refused {len(report.refused)}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
