(async () => {
  try {
    const o = await LS.loadOverview();
    const y = o.metrics?.yamnet;
    const p = o.metrics?.physics;
    const yPct = y ? (y.accuracy * 100).toFixed(0) : "—";
    const pPct = p ? (p.accuracy * 100).toFixed(0) : "—";
    document.getElementById("home-meta").textContent =
      `Priority: IMS maintenance RL (75% catch, matches threshold) · supporting CWRU fault lab: YAMNet ${yPct}% · Physics ${pPct}% · ${o.n_recordings} recordings`;
    const yEl = document.getElementById("score-yamnet");
    const pEl = document.getElementById("score-physics");
    if (yEl) yEl.textContent = y ? `${yPct}%` : "—";
    if (pEl) pEl.textContent = p ? `${pPct}%` : "—";
  } catch (err) {
    LS.fail(err);
  }
})();
