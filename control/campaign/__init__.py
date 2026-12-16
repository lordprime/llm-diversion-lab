"""Campaigns: one experiment run on commercial models at scale (M3 Task 7).

* :mod:`control.campaign.plan` reads a campaign file, works out from the capability
  sheets which tool runs on which model, and prices the campaign;
* :mod:`control.campaign.service` is the one place campaigns are planned, started,
  paused, resumed, stopped, budgeted and watched. ``labctl campaign`` and the control
  dashboard both call it, so there is a single implementation of each operation;
* :mod:`control.campaign.lab` wires the service to this host (the runner, the Collector,
  the model gateway and the systemd unit that keeps a campaign running).
"""
