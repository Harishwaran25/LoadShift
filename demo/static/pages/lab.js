function fillRecordingSelect(preferred) {
  const sel = document.getElementById("rec-select");
  sel.innerHTML = "";
  LS.overview.recordings
    .slice()
    .sort((a, b) => a.load_hp - b.load_hp || a.fault_size_in - b.fault_size_in)
    .forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.recording_id;
      const size = r.fault_size_in > 0 ? `${r.fault_size_in.toFixed(3)}″` : "normal";
      opt.textContent = `${r.recording_id} · ${LS.titleCase(r.class_label)} · ${size} · ${r.load_hp} HP`;
      sel.appendChild(opt);
    });
  const fromQuery = new URLSearchParams(location.search).get("rec");
  sel.value =
    preferred ||
    fromQuery ||
    LS.overview.disagreements?.[0]?.recording_id ||
    "OR014_6_1";
  updateSplitHint();
}

function updateSplitHint() {
  const id = document.getElementById("rec-select").value;
  const rec = LS.overview.recordings.find((r) => r.recording_id === id);
  if (!rec) return;
  const train = [0, 1, 2, 3].filter((x) => x !== rec.load_hp).join(", ");
  document.getElementById("split-hint").textContent =
    `Held-out load ${rec.load_hp} HP · trained on ${train} HP`;
}

function renderBars(hostId, scores, predicted) {
  const host = document.getElementById(hostId);
  host.innerHTML = "";
  LS.LABEL_ORDER.forEach((label) => {
    const value = scores[label] ?? 0;
    const row = document.createElement("div");
    row.className = `bar-row${label === predicted ? " winner" : ""}`;
    row.innerHTML = `
      <span>${LS.titleCase(label)}</span>
      <div class="bar-track"><div class="bar-fill" data-w="${(value * 100).toFixed(1)}"></div></div>
      <span>${(value * 100).toFixed(1)}%</span>`;
    host.appendChild(row);
  });
  requestAnimationFrame(() => {
    host.querySelectorAll(".bar-fill").forEach((el) => {
      el.style.width = `${el.dataset.w}%`;
    });
  });
}

function paintPane(prefix, result, trueLabel) {
  const pred = result.predicted_label;
  document.getElementById(`pred-${prefix}`).textContent = LS.titleCase(pred);
  const badge = document.getElementById(`badge-${prefix}`);
  if (result.abstained) {
    badge.textContent = `abstain · ${(result.confidence * 100).toFixed(0)}%`;
    badge.className = "badge";
  } else if (result.correct) {
    badge.textContent = `correct · ${(result.confidence * 100).toFixed(0)}%`;
    badge.className = "badge ok";
  } else {
    badge.textContent = `miss · ${LS.titleCase(trueLabel)}`;
    badge.className = "badge bad";
  }
  const pane = document.getElementById(`pane-${prefix}`);
  pane.classList.toggle("is-winner", !!result.correct && !result.abstained);
  pane.classList.toggle("is-miss", !result.correct && !result.abstained);
  renderBars(`bars-${prefix}`, result.scores, pred === "abstain" ? null : pred);
}

async function runCompare() {
  const recording_id = document.getElementById("rec-select").value;
  const threshold = document.getElementById("abstain-threshold").value;
  const min_margin = document.getElementById("min-margin").value;
  const btn = document.getElementById("run-btn");
  btn.disabled = true;
  btn.textContent = "Running…";
  try {
    const result = await LS.getJSON(
      `/api/compare?recording_id=${encodeURIComponent(recording_id)}&abstain_threshold=${threshold}&min_margin=${min_margin}`
    );
    paintPane("yamnet", result.yamnet, result.true_label);
    paintPane("physics", result.physics, result.true_label);
    paintPane("stats", result.stats, result.true_label);
    const correct = LS.MODEL_KEYS.filter((k) => result[k].correct);
    document.getElementById("agree-line").textContent =
      `True label: ${LS.titleCase(result.true_label)}. Correct: ${correct.join(", ") || "none"}.`;
    document.getElementById("agree-line").className =
      correct.length === LS.MODEL_KEYS.length ? "agree-line" : "agree-line disagree";
  } catch (err) {
    document.getElementById("agree-line").textContent = String(err.message || err);
    document.getElementById("agree-line").className = "agree-line disagree";
  } finally {
    btn.disabled = false;
    btn.textContent = "Run";
  }
}

(async () => {
  try {
    await LS.loadOverview();
    if (LS.overview.abstain_threshold_default != null) {
      document.getElementById("abstain-threshold").value =
        LS.overview.abstain_threshold_default;
    }
    if (LS.overview.min_margin_default != null) {
      document.getElementById("min-margin").value = LS.overview.min_margin_default;
    }
    fillRecordingSelect();
    document.getElementById("rec-select").addEventListener("change", updateSplitHint);
    document.getElementById("run-btn").addEventListener("click", runCompare);
    await runCompare();
  } catch (err) {
    LS.fail(err);
  }
})();
