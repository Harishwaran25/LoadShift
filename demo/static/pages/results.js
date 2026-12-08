function metricHTML(key, m, leading) {
  if (!m) return "";
  const ci = m.bootstrap_ci || {};
  const loads = Object.entries(m.by_load || {})
    .sort((a, b) => Number(a[0]) - Number(b[0]))
    .map(
      ([load, stats]) =>
        `<div><span>${load} HP</span><strong>${stats.correct}/${stats.total}</strong></div>`
    )
    .join("");
  const ciText =
    ci.ci_low != null
      ? `CI ${(ci.ci_low * 100).toFixed(0)}–${(ci.ci_high * 100).toFixed(0)}%`
      : "";
  return `<article class="metric${leading ? " leading" : ""}">
    <h3>${LS.MODEL_TITLES[key]}</h3>
    <p class="big">${(m.accuracy * 100).toFixed(0)}<span style="font-size:1rem">%</span></p>
    <p class="sub">${m.correct}/${m.total} correct · F1 ${(m.macro_f1 * 100).toFixed(0)}% · ${ciText}</p>
    <div class="load-mini">${loads}</div>
  </article>`;
}

(async () => {
  try {
    const o = await LS.loadOverview();
    const cmp = o.comparison || {};
    document.getElementById("score-sub").textContent =
      cmp.winner === "yamnet"
        ? `YAMNet leads physics by ${cmp.yamnet_minus_physics_correct} held-out file(s) — gap not significant.`
        : cmp.winner === "physics"
          ? `Physics leads YAMNet by ${-cmp.yamnet_minus_physics_correct} held-out file(s).`
          : "Primary leave-one-load comparison on drive-end.";

    const models = o.metrics || {};
    LS.renderHBars(
      document.getElementById("acc-chart"),
      LS.MODEL_KEYS.filter((k) => models[k]).map((k) => ({
        label: LS.MODEL_TITLES[k],
        value: models[k].accuracy,
        color: LS.MODEL_COLORS[k],
      }))
    );

    document.getElementById("score-grid").innerHTML = LS.MODEL_KEYS.map((k) =>
      metricHTML(k, models[k], cmp.winner === k)
    ).join("");

    const sev = o.protocols?.leave_one_severity_DE?.models || {};
    const fe = o.protocols?.leave_one_load_FE?.models || {};
    const protoItems = [];
    LS.MODEL_KEYS.forEach((k) => {
      if (sev[k]) {
        protoItems.push({
          label: `${LS.MODEL_TITLES[k]} · severity`,
          value: sev[k].accuracy,
          color: LS.MODEL_COLORS[k],
        });
      }
    });
    LS.MODEL_KEYS.forEach((k) => {
      if (fe[k]) {
        protoItems.push({
          label: `${LS.MODEL_TITLES[k]} · FE`,
          value: fe[k].accuracy,
          color: LS.MODEL_COLORS[k],
        });
      }
    });
    LS.renderHBars(document.getElementById("protocol-chart"), protoItems);

    document.getElementById("protocol-grid").innerHTML = `
      <article class="metric">
        <h3>Leave-one-severity</h3>
        <p class="sub">${LS.MODEL_KEYS.map((k) =>
          sev[k] ? `${LS.MODEL_TITLES[k]} ${sev[k].correct}/${sev[k].total}` : ""
        )
          .filter(Boolean)
          .join(" · ")}</p>
      </article>
      <article class="metric">
        <h3>Leave-one-load FE</h3>
        <p class="sub">${LS.MODEL_KEYS.map((k) =>
          fe[k] ? `${LS.MODEL_TITLES[k]} ${fe[k].correct}/${fe[k].total}` : ""
        )
          .filter(Boolean)
          .join(" · ")}</p>
      </article>
      <article class="metric">
        <h3>Takeaway</h3>
        <p class="sub">Severity transfer is hard for all models. Physics leads there after geometry fix.</p>
      </article>
    `;

    const mc = o.mcnemar || {};
    document.getElementById("mcnemar-box").textContent =
      Object.entries(mc)
        .map(
          ([k, v]) =>
            `${k}: discordant=${v.discordant}  a_only=${v.a_only_correct}  b_only=${v.b_only_correct}  p=${Number(v.p_value).toFixed(4)}  sig@0.05=${v.significant_0_05}`
        )
        .join("\n") || "McNemar unavailable.";
  } catch (err) {
    LS.fail(err);
  }
})();
