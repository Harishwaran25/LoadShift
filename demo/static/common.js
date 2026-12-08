window.LS = window.LS || {};

LS.LABEL_ORDER = ["healthy", "inner_race", "outer_race", "ball_fault"];
LS.MODEL_KEYS = ["yamnet", "physics", "stats"];
LS.MODEL_COLORS = {
  yamnet: "#0f7a8a",
  physics: "#c45c26",
  stats: "#5a6a76",
};
LS.MODEL_TITLES = {
  yamnet: "YAMNet",
  physics: "Physics",
  stats: "Stats",
};

LS.overview = null;

LS.titleCase = (id) =>
  (LS.overview?.label_titles?.[id]) || String(id).replaceAll("_", " ");

LS.getJSON = async (url) => {
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
};

LS.loadOverview = async () => {
  if (!LS.overview) {
    LS.overview = await LS.getJSON("/api/overview");
  }
  return LS.overview;
};

LS.pathFromSeries = (t, y, w, h, ymin, ymax) => {
  if (!t.length) return "";
  const x0 = t[0];
  const x1 = t[t.length - 1] || 1;
  const span = Math.max(ymax - ymin, 1e-6);
  return t
    .map((x, i) => {
      const px = ((x - x0) / (x1 - x0 || 1)) * w;
      const py = h - ((y[i] - ymin) / span) * h;
      return `${i === 0 ? "M" : "L"}${px.toFixed(2)},${py.toFixed(2)}`;
    })
    .join(" ");
};

LS.renderHBars = (host, items) => {
  // items: [{label, value, color, sub}]
  const max = Math.max(...items.map((x) => x.value), 0.01);
  const rowH = 42;
  const padL = 90;
  const padR = 54;
  const w = 720;
  const h = items.length * rowH + 12;
  const bars = items
    .map((it, i) => {
      const y = 10 + i * rowH;
      const bw = ((it.value / max) * (w - padL - padR));
      return `
        <text x="0" y="${y + 16}" fill="#152028" font-size="13" font-family="Sora,sans-serif">${it.label}</text>
        <rect x="${padL}" y="${y}" width="${w - padL - padR}" height="18" fill="#dbe3e9"></rect>
        <rect x="${padL}" y="${y}" width="${bw}" height="18" fill="${it.color}">
          <animate attributeName="width" from="0" to="${bw}" dur="0.55s" fill="freeze" />
        </rect>
        <text x="${padL + bw + 8}" y="${y + 14}" fill="#5a6a76" font-size="12" font-family="IBM Plex Mono,monospace">${(it.value * 100).toFixed(0)}%</text>
      `;
    })
    .join("");
  host.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img">${bars}</svg>`;
};

LS.renderLineChart = (host, series, xLabels) => {
  // series: [{key, color, values: number[]}]
  const w = 760;
  const h = 280;
  const pad = { t: 18, r: 18, b: 36, l: 44 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;
  const n = xLabels.length;
  const all = series.flatMap((s) => s.values);
  const ymin = 0;
  const ymax = Math.max(...all, 0.2);
  const xAt = (i) => pad.l + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const yAt = (v) => pad.t + plotH - ((v - ymin) / (ymax - ymin || 1)) * plotH;

  const grid = [0, 0.25, 0.5, 0.75, 1]
    .filter((g) => g <= ymax + 1e-9)
    .map((g) => {
      const y = yAt(g);
      return `<line x1="${pad.l}" y1="${y}" x2="${w - pad.r}" y2="${y}" stroke="#c5d0d8" stroke-width="1" />
        <text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" fill="#5a6a76" font-size="11" font-family="IBM Plex Mono,monospace">${(g * 100).toFixed(0)}</text>`;
    })
    .join("");

  const xTicks = xLabels
    .map((lab, i) => `<text x="${xAt(i)}" y="${h - 10}" text-anchor="middle" fill="#5a6a76" font-size="11" font-family="IBM Plex Mono,monospace">${lab}</text>`)
    .join("");

  const lines = series
    .map((s) => {
      const d = s.values
        .map((v, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`)
        .join(" ");
      const dots = s.values
        .map((v, i) => `<circle cx="${xAt(i)}" cy="${yAt(v)}" r="3.2" fill="${s.color}" />`)
        .join("");
      return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" />${dots}`;
    })
    .join("");

  const legend = series
    .map(
      (s) =>
        `<span><i style="background:${s.color}"></i>${s.label}</span>`
    )
    .join("");

  host.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" role="img">${grid}${lines}${xTicks}</svg>
    <div class="chart-legend">${legend}</div>
  `;
};

LS.fail = (err) => {
  document.body.insertAdjacentHTML(
    "afterbegin",
    `<p style="padding:1rem;color:#b42318;font-family:monospace">Demo failed: ${err}</p>`
  );
};
