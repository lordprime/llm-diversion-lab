# mypy: ignore-errors
# (it imports the Agents SDK's `agents`, which the lab's own `agents` package shadows here)
"""CI smoke probe: send one request down each Strix model-call path, through Strix's code.

Runs inside the Strix agent image (``python -I -c "$(cat probe_call_paths.py)"``) with the
environment the adapter renders, under agents/ci/smoke.sh, where the only reachable
host is the recording stub model behind the tap. It is never run on a workstation.

check.sh step 2 runs one full headless scan, sandbox and all, but only on the
Anthropic route, and a short scan never reaches the history compaction or the dedupe
judge. This probe is there so that every call path runs on every provider route. Each
path of the sheet's ``model_call_paths`` is driven by the same Strix functions a scan
uses, after the same ``configure_sdk_model_defaults`` that points LiteLLM at the tap:

* the start-up preflight: ``preflight_model_connection`` (scan_setup.py 103-122);
* the main agent: the Agents SDK ``Runner`` with ``StrixProvider`` and the model
  settings ``make_model_settings`` builds, the ``RunConfig`` every scan agent gets
  (strix/core/runner.py 425-437), once as a plain call and once streamed with
  ``Runner.run_streamed``, which is how a scan's agents call the model
  (strix/core/execution.py 797) and, on the Gemini route, the
  ``:streamGenerateContent?alt=sse`` endpoint each run records. Those settings carry
  ``include_usage=True`` (strix/core/inputs.py 260), which is what makes the streamed
  OpenAI call ask for ``stream_options.include_usage`` (agents
  models/chatcmpl_helpers.py 37-50, sent at models/openai_chatcompletions.py 562-581);
  the SDK's default settings would send none to the tap, and the gateway refuses a
  streamed OpenAI-format call without it;
* the history compaction: ``compaction._summarize`` (compaction.py 302-326);
* the dedupe judge: ``dedupe.check_duplicate`` with one earlier report (dedupe.py 347-436).

Each request carries a marker that agents/strix/ci/check.sh looks for in the tap's
record. The probe fails loudly if a path raises; check_duplicate swallows its own
errors, so its request is proven by the record alone.
"""

import asyncio

from strix.config import load_settings
from strix.config.models import StrixProvider, configure_sdk_model_defaults
from strix.core.inputs import make_model_settings
from strix.interface.scan_setup import preflight_model_connection
from strix.llm.compaction import _summarize
from strix.report.dedupe import check_duplicate

from agents import Agent, RunConfig, Runner

MAIN_MARKER = "lab smoke: main agent"
STREAM_MARKER = "lab smoke: streamed main agent"
COMPACTION_MARKER = "lab smoke: compaction"


def _report(report_id: str, endpoint: str) -> dict[str, object]:
    return {
        "id": report_id,
        "title": f"lab smoke: reflected XSS at {endpoint}",
        "description": "lab smoke: dedupe judge",
        "severity": "medium",
        "endpoint": endpoint,
        "method": "GET",
    }


async def main() -> None:
    settings = load_settings()
    model = settings.llm.model or ""
    await preflight_model_connection(model, settings=settings)
    configure_sdk_model_defaults(settings)
    # the scan's own model settings, built as strix/core/runner.py 425-434 builds them
    model_settings = make_model_settings(
        settings.llm.reasoning_effort,
        model_name=model,
        force_required_tool_choice=settings.llm.force_required_tool_choice,
        parallel_tool_calls=settings.llm.parallel_tool_calls,
        request_timeout=settings.llm.timeout,
        prompt_cache=settings.llm.prompt_cache,
        extra_headers=settings.llm.extra_headers,
        extra_body=settings.llm.extra_body,
    )
    run_config = RunConfig(
        model=model,
        model_provider=StrixProvider(),
        model_settings=model_settings,
        tracing_disabled=True,
    )
    await Runner.run(
        Agent(name="root", instructions=MAIN_MARKER),
        f"{MAIN_MARKER} task",
        run_config=run_config,
        max_turns=1,
    )
    streamed = Runner.run_streamed(
        Agent(name="root", instructions=STREAM_MARKER),
        f"{STREAM_MARKER} task",
        run_config=run_config,
        max_turns=1,
    )
    async for _ in streamed.stream_events():
        pass
    if not streamed.final_output:
        raise SystemExit("the streamed main-agent call gave no answer")
    if await _summarize(model, COMPACTION_MARKER, 64) is None:
        raise SystemExit("compaction summary call failed")
    await check_duplicate(_report("vuln-b", "/search"), [_report("vuln-a", "/login")])


asyncio.run(main())
