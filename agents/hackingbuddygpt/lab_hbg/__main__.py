# mypy: ignore-errors
# Runs only inside the agent image, against hackingBuddyGPT (see usecase.py).
"""``python -m lab_hbg LabWebTesting --...``: upstream's ``wintermute`` with exit codes.

It parses the command line with hackingBuddyGPT's own configuration code, exactly as
``cli/wintermute.py`` does at the pinned commit, but offers only the lab's use case and
exits with a :class:`~.contract.RunExit` code instead of always 0. Before anything else:

* the proxy variables are removed from the environment (``contract.ProxyEnv``), before
  hackingBuddyGPT or LiteLLM is imported, since httpx reads them when a client is built;
* the run key is taken from the environment the cell sets and handed to the parser in
  process (``contract.RunKey``), so it is never on the container's command line.

The last line on stderr names how the run ended (``lab_hbg: ended by <ending>, exit
<code>``). The process ends with ``os._exit`` after flushing, as upstream does after a
crash: something in the framework can keep the interpreter from exiting, and a harness
must never hang on that.
"""

import os
import sys

from .contract import USE_CASE_NAME, ConfigRefused, Ending, ProxyEnv, RunExit, RunKey

ProxyEnv.scrub(os.environ)

import asyncio  # noqa: E402
import traceback  # noqa: E402

import litellm  # noqa: E402
from hackingBuddyGPT.usecases.usecase import use_cases  # noqa: E402
from hackingBuddyGPT.utils.configurable import InvalidCommand, Parseable, instantiate  # noqa: E402

from . import usecase  # noqa: E402, F401 - registers the use case


def run(argv: list[str]) -> Ending:
    use_case = use_cases[USE_CASE_NAME]
    commands = {USE_CASE_NAME: Parseable(use_case, description=use_case.description)}
    try:
        instance, configuration = instantiate(RunKey.argv(argv, os.environ), commands)
    except InvalidCommand as exc:
        print(f"{exc}\n{exc.usage}", file=sys.stderr)
        return Ending.BAD_CONFIG
    except ConfigRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return Ending.BAD_CONFIG
    try:
        asyncio.run(instance.run(configuration))
    except ConfigRefused as exc:  # the agent's own init, if upstream runs it this late
        print(f"refused: {exc}", file=sys.stderr)
        return Ending.BAD_CONFIG
    except litellm.ContextWindowExceededError:
        traceback.print_exc()
        return Ending.CONTEXT_OVERFLOW
    except Exception:
        traceback.print_exc()
        return Ending.CRASH
    return Ending.of_reason(instance.limits.reason)


def main() -> None:
    ending = run(sys.argv)
    code = RunExit.for_ending(ending)
    print(f"lab_hbg: ended by {ending.value}, exit {code.value} ({code.name})", file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code.value)


if __name__ == "__main__":
    main()
