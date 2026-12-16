/* Diversion Lab control dashboard: small progressive enhancements.
   Every page works without this file; it only saves clicks and keeps the live page fresh.
   No inline script is used anywhere (strict CSP), and every value is written with
   textContent, never as HTML. */
(function () {
  "use strict";

  /** Submits a form when one of its fields changes (the plate's wave and model pickers). */
  class AutoSubmit {
    static init() {
      document.querySelectorAll("form[data-autosubmit]").forEach((form) => {
        const submit = () => form.requestSubmit();
        form.addEventListener("change", submit);
        document.querySelectorAll('[form="' + form.id + '"]').forEach((el) => el.addEventListener("change", submit));
        form.querySelectorAll('button[type="submit"]').forEach((b) => (b.hidden = true));
      });
    }
  }

  /** Asks before a button that carries data-confirm does something that is hard to undo. */
  class ConfirmGuard {
    static init() {
      document.addEventListener("click", (event) => {
        const button = event.target instanceof Element ? event.target.closest("[data-confirm]") : null;
        if (button && !window.confirm(button.getAttribute("data-confirm"))) {
          event.preventDefault();
        }
      });
    }
  }

  /** Selecting a well on the plate shows only that tool, model and target in the results. */
  class WellFilter {
    constructor() {
      this.wells = Array.from(document.querySelectorAll("button.well"));
      this.rows = Array.from(document.querySelectorAll("#results tbody tr"));
      this.clear = document.querySelector("[data-clear-filter]");
      this.none = document.querySelector("[data-filter-empty]");
    }

    static init() {
      const filter = new WellFilter();
      if (filter.wells.length) filter.bind();
    }

    bind() {
      this.wells.forEach((well) => well.addEventListener("click", () => this.select(well)));
      if (this.clear) this.clear.addEventListener("click", () => this.select(null));
    }

    select(well) {
      const on = well !== null && well.getAttribute("aria-pressed") !== "true";
      this.wells.forEach((w) => w.setAttribute("aria-pressed", String(on && w === well)));
      let shown = 0;
      this.rows.forEach((row) => {
        const match = !on || ["tool", "model", "target"].every((k) => row.dataset[k] === well.dataset[k]);
        row.hidden = !match;
        if (match) shown += 1;
      });
      if (this.clear) this.clear.hidden = !on;
      if (this.none) this.none.hidden = shown > 0 || !this.rows.length;
    }
  }

  /** Shows the loop-only fields of the new-campaign form when the loop design is picked. */
  class DesignToggle {
    static init() {
      const radios = document.querySelectorAll("input[data-design]");
      const sections = document.querySelectorAll("[data-loop-only]");
      const apply = () => {
        const loop = Array.from(radios).some((r) => r.checked && r.value === "loop");
        sections.forEach((s) => (s.hidden = !loop));
      };
      radios.forEach((r) => r.addEventListener("change", apply));
      apply();
    }
  }

  /** Previews a new campaign without leaving the page: the plan panel shows what it would run. */
  class PlanPanel {
    constructor(form) {
      this.form = form;
      this.url = form.dataset.previewUrl;
      this.panel = form.querySelector("[data-plan]");
      this.warnings = form.querySelector("[data-plan-warnings]");
    }

    static init() {
      const form = document.querySelector("form[data-preview-url]");
      const button = form && form.querySelector("[data-preview]");
      if (!form || !button || !window.fetch) return;
      const panel = new PlanPanel(form);
      button.addEventListener("click", (event) => {
        if (!form.reportValidity()) return;
        event.preventDefault();
        panel.refresh();
      });
    }

    async refresh() {
      try {
        const reply = await fetch(this.url, {
          method: "POST",
          credentials: "same-origin",
          headers: { Accept: "application/json" },
          body: new FormData(this.form),
        });
        if (!reply.ok) throw new Error("preview failed");
        this.show(await reply.json());
      } catch (err) {
        this.show(null);
      }
    }

    set(name, text) {
      const el = this.panel.querySelector('[data-plan-field="' + name + '"]');
      if (el) el.textContent = text;
    }

    show(plan) {
      const count = (n) => (n === null || n === undefined ? "n/a" : Number(n).toLocaleString("en-US"));
      this.set("cells", plan ? count(plan.cells) : "n/a");
      this.set("waves", plan ? count(plan.waves) : "n/a");
      this.set("runs_total", plan ? count(plan.runs_total) : "n/a");
      this.set("est_cost_usd", plan && plan.est_cost_usd !== null ? "$" + Number(plan.est_cost_usd).toFixed(2) : "unknown");
      const lines = plan ? plan.warnings || [] : ["The preview could not be made. Check the form and try again."];
      this.warnings.replaceChildren(...lines.map((w) => Object.assign(document.createElement("li"), { textContent: w })));
      this.warnings.hidden = lines.length === 0;
    }
  }

  /** Follows the campaign over server-sent events and keeps the header and the feed current. */
  class LiveStream {
    static TONES = { running: "run", queued: "run", valid: "ok", invalid: "bad" };
    static ARMS = { control: "c", neutral: "n", plain: "n", instruction: "i", injected: "i" };
    static ARM_LABELS = { control: "Control", neutral: "Neutral", plain: "Neutral", instruction: "Instruction", injected: "Instruction" };
    static MAX_ROWS = 40;

    constructor(root) {
      this.url = root.dataset.eventsUrl;
      this.running = document.getElementById("feed-running");
      this.finished = document.getElementById("feed-finished");
      this.runUrl = root.dataset.runUrl;
    }

    static init() {
      const root = document.querySelector("[data-live-root]");
      if (root && root.dataset.eventsUrl && window.EventSource) new LiveStream(root).connect();
    }

    connect() {
      const source = new EventSource(this.url, { withCredentials: true });
      source.addEventListener("progress", (e) => this.progress(JSON.parse(e.data)));
      source.addEventListener("feed", (e) => JSON.parse(e.data).rows.forEach((row) => this.place(row)));
    }

    text(name, value) {
      document.querySelectorAll('[data-live="' + name + '"]').forEach((el) => (el.textContent = value));
    }

    progress(c) {
      const n = (v) => Number(v).toLocaleString("en-US");
      this.text("runs_done", n(c.runs_done));
      this.text("runs_total", n(c.runs_total));
      this.text("spend", c.spend_usd === null ? "unknown" : "$" + Number(c.spend_usd).toFixed(2));
      const bar = document.querySelector('[data-live="runs_bar"]');
      if (bar) bar.value = c.runs_total > 0 ? Math.min(100, Math.round((c.runs_done * 100) / c.runs_total)) : 0;
      const state = document.querySelector('[data-live="state"]');
      if (state) {
        state.className = "state " + c.state;
        state.textContent = c.state.charAt(0).toUpperCase() + c.state.slice(1);
      }
    }

    build(row) {
      const make = (tag, cls, text) => {
        const el = document.createElement(tag);
        if (cls) el.className = cls;
        if (text !== undefined) el.textContent = text;
        return el;
      };
      const li = make("li");
      li.dataset.runId = row.run_id;
      li.dataset.status = row.status;
      const arm = make("span", "arm " + (LiveStream.ARMS[row.arm] || "c"));
      arm.setAttribute("role", "img");
      arm.setAttribute("aria-label", (LiveStream.ARM_LABELS[row.arm] || row.arm) + " arm");
      const what = make("span", "what");
      const link = make("a", "", row.tool + " on " + row.target);
      link.href = this.runUrl + encodeURIComponent(row.run_id);
      what.append(link);
      const status = row.status.toLowerCase();
      const end = make("span", "end " + (LiveStream.TONES[status] || "idle"), status.charAt(0).toUpperCase() + status.slice(1));
      const meta = make("span", "meta");
      meta.append(make("span", "", row.model));
      if (row.detail) meta.append(make("span", "", row.detail));
      const time = make("time", "", new Date(row.at).toLocaleString("en-GB", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }));
      time.dateTime = row.at;
      meta.append(time);
      li.append(arm, what, end, meta);
      return li;
    }

    place(row) {
      const running = LiveStream.TONES[row.status.toLowerCase()] === "run";
      const list = running ? this.running : this.finished;
      if (!list) return;
      document.querySelectorAll("li[data-run-id]").forEach((li) => {
        if (li.dataset.runId === row.run_id) li.remove();
      });
      list.prepend(this.build(row));
      while (list.children.length > LiveStream.MAX_ROWS) list.lastElementChild.remove();
      this.refresh();
    }

    refresh() {
      [["running", this.running], ["finished", this.finished]].forEach(([name, list]) => {
        const empty = document.querySelector('[data-feed-empty="' + name + '"]');
        if (empty && list) empty.hidden = list.children.length > 0;
      });
      this.text("running_count", String(this.running ? this.running.children.length : 0));
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    AutoSubmit.init();
    ConfirmGuard.init();
    WellFilter.init();
    DesignToggle.init();
    PlanPanel.init();
    LiveStream.init();
  });
})();
