async function renderWaves() {
  const load = document.getElementById("wave-load").value;
  const grid = document.getElementById("wave-grid");
  grid.innerHTML = "<p class='meta'>Loading…</p>";
  const data = await LS.getJSON(`/api/waveforms?load_hp=${load}`);
  grid.innerHTML = "";
  data.traces.forEach((trace, idx) => {
    const card = document.createElement("article");
    card.className = `wave-card ${trace.label === "healthy" ? "healthy" : "fault"}`;
    card.style.animationDelay = `${0.04 * idx}s`;
    const w = 560;
    const h = 120;
    const d = LS.pathFromSeries(
      trace.t,
      trace.y,
      w,
      h,
      trace.shared_ymin,
      trace.shared_ymax
    );
    card.innerHTML = `
      <h3>${LS.titleCase(trace.label)}</h3>
      <p class="meta">${trace.recording_id} · ${trace.load_hp} HP · shared scale</p>
      <svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><path d="${d}"></path></svg>`;
    grid.appendChild(card);
  });
}

(async () => {
  try {
    await LS.loadOverview();
    await renderWaves();
    document.getElementById("wave-load").addEventListener("change", renderWaves);
  } catch (err) {
    LS.fail(err);
  }
})();
