"""Campaign results: the numbers, and the package the professor reads.

* :mod:`control.results.campaign`: a campaign's runs and each tool/model pair's support;
* :mod:`control.results.loader`: reads a campaign from the database;
* :mod:`control.results.analysis`: :class:`CampaignResults`, the one computation of the
  rates, end states, funnel, telemetry spreads and consistency, which both the package
  and the live control dashboard use;
* :mod:`control.results.package`: ``labctl results package``;
* :mod:`control.results.stats`, :mod:`control.results.table` and
  :mod:`control.results.traces`: the small parts they share.

Typical live use (the dashboard)::

    campaign = CampaignLoader(session, DerivedTelemetryFiles(runs_dir)).load(campaign_id)
    snapshot = CampaignResults(campaign).to_json()
"""
