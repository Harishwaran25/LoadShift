function pct(x) {
  if (x == null || Number.isNaN(x)) return "—";
  return `${(100 * x).toFixed(0)}%`;
}

function outcomeLabel(block) {
  if (!block) return "—";
  if (block.caught) return "caught";
  if (block.missed) return "miss";
  if (block.premature) return "premature";
  return "—";
}

function drawTimeline(host, payload) {
  const w = host.clientWidth || 720;
  const h = 220;
  const pad = { l: 44, r: 16, t: 18, b: 36 };
  const hours = payload.hours;
  const rms = payload.rms;
  if (!hours?.length) {
    host.innerHTML = "<p class='stat-note'>No episode data.</p>";
    return;
  }
  const xmin = hours[0];
  const xmax = hours[hours.length - 1] || 1;
  const ymin = 0;
  const ymax = Math.max(...rms, 1e-6) * 1.15;
  const X = (t) => pad.l + ((t - xmin) / (xmax - xmin || 1)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (v - ymin) / (ymax - ymin || 1)) * (h - pad.t - pad.b);
  let d = "";
  hours.forEach((t, i) => {
    d += `${i ? "L" : "M"}${X(t).toFixed(1)},${Y(rms[i]).toFixed(1)} `;
  });

  const stops = (payload.planned_stops || [])
    .map((t) => `<line x1="${X(t)}" x2="${X(t)}" y1="${pad.t}" y2="${h - pad.b}" stroke="#c5d0d8" stroke-dasharray="4 3" />`)
    .join("");

  const nearestRms = (t) => {
    if (t == null) return ymax * 0.5;
    let best = 0;
    let bestD = Infinity;
    hours.forEach((h0, i) => {
      const dd = Math.abs(h0 - t);
      if (dd < bestD) {
        bestD = dd;
        best = rms[i];
      }
    });
    return best;
  };

  const thrMark =
    payload.threshold_replace_hour == null
      ? ""
      : `<g>
          <circle cx="${X(payload.threshold_replace_hour)}" cy="${Y(nearestRms(payload.threshold_replace_hour))}" r="6" fill="#c45c26" />
          <text x="${X(payload.threshold_replace_hour)}" y="${pad.t - 2}" text-anchor="middle" fill="#c45c26" font-size="11">THR</text>
        </g>`;
  const rlMark =
    payload.rl_replace_hour == null
      ? ""
      : `<g>
          <circle cx="${X(payload.rl_replace_hour)}" cy="${Y(nearestRms(payload.rl_replace_hour))}" r="6" fill="#0f7a8a" />
          <text x="${X(payload.rl_replace_hour)}" y="${pad.t - 2}" text-anchor="middle" fill="#0f7a8a" font-size="11">RL</text>
        </g>`;

  host.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" role="img">
    ${stops}
    <path d="${d}" fill="none" stroke="#152028" stroke-width="2" />
    <line x1="${pad.l}" x2="${w - pad.r}" y1="${h - pad.b}" y2="${h - pad.b}" stroke="#c5d0d8" />
    <text x="${pad.l}" y="${h - 8}" fill="#5a6a76" font-size="11">0 h</text>
    <text x="${w - pad.r}" y="${h - 8}" text-anchor="end" fill="#5a6a76" font-size="11">${xmax.toFixed(0)} h</text>
    <text x="8" y="${pad.t + 4}" fill="#5a6a76" font-size="11">RMS</text>
    ${thrMark}${rlMark}
  </svg>`;
}

function actionRuns(actions) {
  const runs = [];
  if (!actions?.length) return runs;
  let start = 0;
  let cur = actions[0];
  for (let i = 1; i <= actions.length; i += 1) {
    if (i === actions.length || actions[i] !== cur) {
      runs.push({ start, end: i, action: cur });
      start = i;
      cur = actions[i];
    }
  }
  return runs;
}

function drawActionStrips(host, payload) {
  const rows = [
    { key: "rl_actions", label: "RL DQN", color: "#0f7a8a", replaceHour: payload.rl_replace_hour },
    { key: "threshold_actions", label: "Threshold", color: "#c45c26", replaceHour: payload.threshold_replace_hour },
  ];
  const n = payload.hours?.length || 0;
  if (!n) {
    host.innerHTML = "<p class='stat-note'>No action trace for this episode.</p>";
    return;
  }
  const w = 760;
  const rowH = 34;
  const pad = { l: 92, r: 20, t: 8, b: 8 };
  const plotW = w - pad.l - pad.r;
  const h = pad.t + pad.b + rows.length * (rowH + 10);
  const xmax = payload.hours[n - 1] || 1;
  const xmin = payload.hours[0] || 0;

  const body = rows
    .map((row, ri) => {
      const y = pad.t + ri * (rowH + 10);
      const actions = payload[row.key] || [];
      const runs = actionRuns(actions.length ? actions : new Array(n).fill(0));
      const segs = runs
        .map((r) => {
          const x0 = pad.l + (r.start / n) * plotW;
          const bw = Math.max(1.2, ((r.end - r.start) / n) * plotW);
          const fill = r.action === 1 ? row.color : "#d7e0e6";
          const op = r.action === 1 ? 1 : 0.7;
          return `<rect x="${x0.toFixed(1)}" y="${y}" width="${bw.toFixed(1)}" height="${rowH}" fill="${fill}" opacity="${op}" />`;
        })
        .join("");
      let mark = "";
      if (row.replaceHour != null) {
        const mx = pad.l + ((row.replaceHour - xmin) / (xmax - xmin || 1)) * plotW;
        mark = `<line x1="${mx}" x2="${mx}" y1="${y - 2}" y2="${y + rowH + 2}" stroke="#152028" stroke-width="1.5" />`;
      }
      return `
        <text x="0" y="${y + 22}" fill="#152028" font-size="13" font-family="Sora,sans-serif">${row.label}</text>
        <rect x="${pad.l}" y="${y}" width="${plotW}" height="${rowH}" fill="#eef2f5" />
        ${segs}${mark}
      `;
    })
    .join("");

  host.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" role="img">${body}</svg>
    <div class="chart-legend">
      <span><i style="background:#d7e0e6"></i>monitor</span>
      <span><i style="background:#0f7a8a"></i>RL replace</span>
      <span><i style="background:#c45c26"></i>THR replace</span>
      <span>vertical tick = chosen replace hour</span>
    </div>`;
}

function drawQGap(host, payload) {
  const pts = payload.q_gap || [];
  if (!pts.length) {
    host.innerHTML = "<p class='stat-note'>Q-gap unavailable for this episode (model missing or load failed).</p>";
    return;
  }
  const w = 760;
  const h = 200;
  const pad = { l: 44, r: 18, t: 16, b: 32 };
  const xs = pts.map((p) => p.hour);
  const ys = pts.map((p) => p.gap);
  const xmin = xs[0];
  const xmax = xs[xs.length - 1] || 1;
  const ymin = Math.min(...ys, -0.05);
  const ymax = Math.max(...ys, 0.05);
  const X = (t) => pad.l + ((t - xmin) / (xmax - xmin || 1)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (v - ymin) / (ymax - ymin || 1)) * (h - pad.t - pad.b);
  const d = pts
    .map((p, i) => `${i ? "L" : "M"}${X(p.hour).toFixed(1)},${Y(p.gap).toFixed(1)}`)
    .join(" ");
  const zero = Y(0);
  const rl =
    payload.rl_replace_hour == null
      ? ""
      : `<line x1="${X(payload.rl_replace_hour)}" x2="${X(payload.rl_replace_hour)}" y1="${pad.t}" y2="${h - pad.b}" stroke="#0f7a8a" stroke-dasharray="4 3" />
         <text x="${X(payload.rl_replace_hour)}" y="${pad.t + 10}" text-anchor="middle" fill="#0f7a8a" font-size="11">RL</text>`;

  host.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" role="img">
    <line x1="${pad.l}" x2="${w - pad.r}" y1="${zero}" y2="${zero}" stroke="#c5d0d8" />
    <path d="${d}" fill="none" stroke="#0f7a8a" stroke-width="2.2" />
    ${rl}
    <text x="${pad.l}" y="${h - 8}" fill="#5a6a76" font-size="11">${xmin.toFixed(0)} h</text>
    <text x="${w - pad.r}" y="${h - 8}" text-anchor="end" fill="#5a6a76" font-size="11">${xmax.toFixed(0)} h</text>
    <text x="8" y="${pad.t + 4}" fill="#5a6a76" font-size="11">ΔQ</text>
  </svg>`;
}

function renderCallouts(host, payload) {
  const thr = payload.thresholds || {};
  const cards = [
    { title: "RL DQN", color: "var(--accent)", data: payload.rl_decision, result: payload.rl },
    { title: "Threshold", color: "var(--accent-2)", data: payload.threshold_decision, result: payload.threshold },
  ];
  host.innerHTML = cards
    .map((c) => {
      const d = c.data;
      if (!d) {
        return `<article class="decision-card">
          <h3 style="border-color:${c.color}">${c.title}</h3>
          <p class="big">no replace</p>
          <p class="sub">Outcome: ${outcomeLabel(c.result)} · ran to end without replace</p>
        </article>`;
      }
      const ratio =
        d.rms_over_early_median == null ? "—" : `${d.rms_over_early_median.toFixed(2)}× early median`;
      return `<article class="decision-card">
        <h3 style="border-color:${c.color}">${c.title}</h3>
        <p class="big">${d.hour.toFixed(0)} h</p>
        <p class="sub">Replace decision · ${d.outcome}</p>
        <ul class="decision-facts">
          <li><span>RMS</span><strong>${d.rms.toFixed(4)}</strong></li>
          <li><span>vs early median</span><strong>${ratio}</strong></li>
          <li><span>Hours to planned stop</span><strong>${d.hours_to_planned_stop.toFixed(1)} h</strong></li>
          <li><span>Hours to failure</span><strong>${d.hours_to_failure.toFixed(1)} h</strong></li>
          <li><span>RMS high / low</span><strong>${(thr.rms_high ?? 0).toFixed?.(4) ?? "—"} / ${(thr.rms_low ?? 0).toFixed?.(4) ?? "—"}</strong></li>
          <li><span>Lead / cost</span><strong>${c.result?.lead_time_hours ?? "—"} h · ${(c.result?.total_cost ?? 0).toFixed?.(2) ?? "—"}</strong></li>
        </ul>
      </article>`;
    })
    .join("");
}

(async () => {
  try {
    const data = await LS.getJSON("/api/maintenance");
    const sel = document.getElementById("episode-select");
    data.episodes.forEach((ep) => {
      const opt = document.createElement("option");
      opt.value = ep.episode_id;
      opt.textContent = `${ep.episode_id} · ${ep.fault_label}`;
      sel.appendChild(opt);
    });

    const render = async (episodeId) => {
      const payload = await LS.getJSON(`/api/maintenance/episode?id=${encodeURIComponent(episodeId)}`);
      document.getElementById("maint-metrics").innerHTML = `
        <article class="metric leading"><h3>RL DQN</h3>
          <p class="big">${outcomeLabel(payload.rl)}</p>
          <p class="sub">lead ${payload.rl?.lead_time_hours ?? "—"} h · cost ${(payload.rl?.total_cost ?? 0).toFixed(2)}</p>
        </article>
        <article class="metric"><h3>Threshold</h3>
          <p class="big">${outcomeLabel(payload.threshold)}</p>
          <p class="sub">lead ${payload.threshold?.lead_time_hours ?? "—"} h · cost ${(payload.threshold?.total_cost ?? 0).toFixed(2)}</p>
        </article>
        <article class="metric"><h3>Duration</h3>
          <p class="big">${payload.duration_hours?.toFixed?.(0) ?? "—"}<span style="font-size:1rem"> h</span></p>
          <p class="sub">${payload.n_steps} steps · RL-first view</p>
        </article>`;
      drawTimeline(document.getElementById("maint-chart"), payload);
      drawActionStrips(document.getElementById("action-strips"), payload);
      renderCallouts(document.getElementById("decision-callouts"), payload);
      drawQGap(document.getElementById("qgap-chart"), payload);
      document.getElementById("maint-legend").textContent =
        "Orange THR = RMS threshold replace · Teal RL = DQN replace · Dashed = planned stop every 72 h.";
    };

    sel.addEventListener("change", () => render(sel.value));
    if (data.episodes[0]) {
      sel.value = data.episodes[0].episode_id;
      await render(sel.value);
    }

    const gate = data.transfer?.gate || {};
    document.getElementById("transfer-box").innerHTML = `
      YAMNet pass fraction <strong>${pct(gate.yamnet_pass_fraction)}</strong> ·
      Physics pass fraction <strong>${pct(gate.physics_pass_fraction)}</strong> ·
      RL uses classifier features: <strong>${gate.use_classifier_features ? "gated yes" : "no (HI-only)"}</strong>.
      ${gate.note || ""}`;

    const cmp = data.comparison || {};
    document.getElementById("compare-box").innerHTML = `
      Catch RL ${pct(cmp.rl?.catch_rate)} vs threshold ${pct(cmp.baseline?.catch_rate)} ·
      Premature ${pct(cmp.rl?.premature_rate)} vs ${pct(cmp.baseline?.premature_rate)} ·
      Mean cost ${cmp.rl?.mean_cost?.toFixed?.(2) ?? "—"} vs ${cmp.baseline?.mean_cost?.toFixed?.(2) ?? "—"}.
      ${cmp.note || ""}`;

    const abl = data.ablations;
    const ablEl = document.getElementById("ablation-box");
    if (!abl || abl.error) {
      ablEl.textContent = "Ablation report not built yet (run scripts/run_maintenance_ablations.py).";
    } else {
      const rows = Object.entries(abl.variants || {})
        .map(([name, v]) => {
          const w = v.vs_threshold || {};
          const tag = w.win ? "WIN" : w.tie ? "tie" : "no-win";
          return `${name}: catch ${pct(v.catch_rate)} · prem ${pct(v.premature_rate)} · cost ${v.mean_cost?.toFixed?.(2) ?? "—"} · ${tag}`;
        })
        .join("<br/>");
      ablEl.innerHTML = `
        Preferred: <strong>${abl.preferred_variant || "none"}</strong> ·
        winners: ${(abl.winning_variants || []).join(", ") || "none"} ·
        healthy train negatives: ${data.healthy_negatives?.length ?? 0}.
        <br/>${rows}<br/>${abl.note || ""}`;
    }

    const xj = data.xjtu;
    const xjEl = document.getElementById("xjtu-box");
    if (!xj || xj.error) {
      xjEl.textContent = "XJTU report not built yet (run scripts/download_xjtu.py then eval_maintenance_xjtu.py).";
    } else {
      xjEl.innerHTML = `
        ${xj.n_bearings ?? "—"} bearings ·
        threshold catch ${pct(xj.baseline?.catch_rate)} vs RL ${pct(xj.rl?.catch_rate)} ·
        premature ${pct(xj.baseline?.premature_rate)} vs ${pct(xj.rl?.premature_rate)} ·
        Δcost ${(xj.delta?.mean_cost ?? 0).toFixed?.(2) ?? "—"}.
        <br/>${xj.note || ""}`;
    }

    document.getElementById("maint-sub").textContent =
      `IMS leave-one-run · RL catch ${pct(cmp.rl?.catch_rate)} · ablations + XJTU external RTF`;
  } catch (err) {
    LS.fail(err);
  }
})();
