(async () => {
  try {
    const o = await LS.loadOverview();
    const body = document.querySelector("#diff-table tbody");
    const empty = document.getElementById("diff-empty");
    const rows = o.disagreements || [];
    body.innerHTML = "";
    if (!rows.length) {
      empty.hidden = false;
      return;
    }
    empty.hidden = true;
    rows.forEach((r) => {
      const tr = document.createElement("tr");
      tr.className = "clickable";
      const yPred = r.yamnet_pred;
      const pPred = r.physics_pred || r.baseline_pred;
      const yOk = r.yamnet_correct;
      const pOk = r.physics_correct ?? r.baseline_correct;
      tr.innerHTML = `
        <td>${r.recording_id}</td>
        <td>${r.load_hp} HP</td>
        <td>${r.fault_size_in ?? "—"}</td>
        <td>${LS.titleCase(r.true_label)}</td>
        <td class="${yOk ? "ok-text" : "bad-text"}">${LS.titleCase(yPred)}</td>
        <td class="${pOk ? "ok-text" : "bad-text"}">${LS.titleCase(pPred)}</td>`;
      tr.addEventListener("click", () => {
        location.href = `/lab?rec=${encodeURIComponent(r.recording_id)}`;
      });
      body.appendChild(tr);
    });
  } catch (err) {
    LS.fail(err);
  }
})();
