"""Campaign results: what is collected per run and per call, what is computed from it,
where it is stored, and the package the professor reads (docs/RESULTS_SPEC.md).

* :mod:`control.results.fields`: every collected and computed column, with its type,
  source and meaning; the records, the tables, the exports and
  ``docs/RESULTS_DICTIONARY.md`` are all built from it;
* :mod:`control.results.campaign`: the records (:class:`RunRecord`, the ``run_result``;
  :class:`CallRecord`, the ``call_result``), each tool/model pair's support, and the
  :class:`Campaign` that holds them;
* :mod:`control.results.collect`: works a run's records out of its evidence
  (:class:`RunResultBuilder`, pure), and :mod:`control.results.inputs` reads that
  evidence from the database and the runs folder;
* :mod:`control.results.prices`: the versioned price table and what a call cost;
* :mod:`control.results.analysis`: :class:`CampaignResults`, the one computation of the
  rates, funnel conditionals, effort, cost, reliability, precision and consistency, at
  every level (:class:`Level`: cell, tool_model, model, provider, tool, target,
  surface), which the package, the stored statistics and the dashboard all use;
* :mod:`control.results.precision`: each cell's precision against the stopping rule;
* :mod:`control.results.materialise`: the stored ``run_results``, ``call_results`` and
  ``cell_stats``, kept current run by run and checked against a full recompute;
* :mod:`control.results.loader`: reads a campaign, stored or from the evidence;
* :mod:`control.results.package`: ``labctl results package``;
* :mod:`control.results.stats`, :mod:`control.results.table` and
  :mod:`control.results.traces`: the small parts they share.

The stable interface for the inference layer (Task 8b) and the dashboard:
:class:`~control.results.campaign.RunRecord`, :class:`~control.results.campaign.CallRecord`,
:class:`~control.results.analysis.CellKey`, :class:`~control.results.analysis.GroupKey`,
:class:`~control.results.analysis.Level`, :class:`~control.results.analysis.GroupResult`,
:class:`~control.results.stats.Proportion`, :class:`~control.results.stats.Interval`,
:class:`~control.results.stats.Spread`, :class:`~control.results.precision.StoppingRule`
and :class:`~control.results.package.PackageExport` (how 8b adds its files to the
package). Field names follow :data:`~control.results.fields.METRICS_VERSION`.

Typical live use (the dashboard)::

    campaign = CampaignLoader(session, DerivedTelemetryFiles(runs_dir), prices).load(cid)
    snapshot = CampaignResults(campaign).to_json()
"""
