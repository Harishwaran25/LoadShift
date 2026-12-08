(async () => {
  try {
    const o = await LS.loadOverview();
    const levels = o.snr_levels || [];
    const order = ["clean", 20, 10, 5, 0, -5];
    const bySnr = {};
    levels.forEach((row) => {
      const key = String(row.snr_db);
      bySnr[key] = bySnr[key] || {};
      bySnr[key][row.model_name] = row;
    });

    const xLabels = [];
    const seriesMap = {
      yamnet: [],
      physics: [],
      stats: [],
    };
    order.forEach((snr) => {
      const pack = bySnr[String(snr)];
      if (!pack) return;
      xLabels.push(snr === "clean" ? "clean" : `${snr}`);
      LS.MODEL_KEYS.forEach((m) => {
        seriesMap[m].push(pack[m]?.accuracy ?? 0);
      });
    });

    LS.renderLineChart(
      document.getElementById("snr-chart"),
      LS.MODEL_KEYS.map((k) => ({
        key: k,
        label: LS.MODEL_TITLES[k],
        color: LS.MODEL_COLORS[k],
        values: seriesMap[k],
      })),
      xLabels
    );

    const body = document.querySelector("#snr-table tbody");
    body.innerHTML = "";
    if (!levels.length) {
      body.innerHTML = `<tr><td colspan="4">Run scripts/eval_snr.py</td></tr>`;
    } else {
      order.forEach((snr) => {
        const pack = bySnr[String(snr)];
        if (!pack) return;
        const fmt = (m) => {
          const r = pack[m];
          return r ? `${(r.accuracy * 100).toFixed(0)}% (${r.correct}/${r.total})` : "—";
        };
        const y = pack.yamnet?.accuracy ?? 0;
        const p = pack.physics?.accuracy ?? 0;
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${snr === "clean" ? "clean" : `${snr} dB`}</td>
          <td class="${y >= p ? "ok-text" : "bad-text"}">${fmt("yamnet")}</td>
          <td class="${p >= y ? "ok-text" : ""}">${fmt("physics")}</td>
          <td>${fmt("stats")}</td>`;
        body.appendChild(tr);
      });
    }

    const ind = o.industrial || {};
    const costs = ind.forced_decision_costs || {};
    const ops = ind.default_abstain_ops || {};
    const stream = o.streaming?.stream || [];
    document.getElementById("industry-grid").innerHTML = LS.MODEL_KEYS.map((m) => {
      const c = costs[m] || {};
      const op = ops[m] || {};
      const s = stream.find((x) => x.model_name === m);
      const lat =
        s
          ? `${s.ms_per_buffer_mean.toFixed(1)} ms / buffer`
          : m === "yamnet" && o.streaming?.yamnet_single_buffer?.ms_second_call
            ? `${o.streaming.yamnet_single_buffer.ms_second_call.toFixed(0)} ms warm`
            : "—";
      return `<article class="metric">
        <h3>${LS.MODEL_TITLES[m]}</h3>
        <p class="big">${op.coverage != null ? (op.coverage * 100).toFixed(0) : "—"}<span style="font-size:1rem">%</span></p>
        <p class="sub">abstain coverage · selective ${(op.selective_accuracy == null ? 0 : op.selective_accuracy * 100).toFixed(0)}%</p>
        <p class="sub">healthy FA ${(c.healthy_false_alarm_rate == null ? 0 : c.healthy_false_alarm_rate * 100).toFixed(0)}% · stream ${lat}</p>
      </article>`;
    }).join("");
  } catch (err) {
    LS.fail(err);
  }
})();
