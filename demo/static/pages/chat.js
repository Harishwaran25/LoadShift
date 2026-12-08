(async () => {
  const log = document.getElementById("chat-log");
  const chips = document.getElementById("chat-chips");
  const form = document.getElementById("chat-form");
  const input = document.getElementById("chat-input");
  const turnEl = document.getElementById("guide-turn");
  let turn = 0;

  const setTurn = () => {
    if (turnEl) turnEl.textContent = String(turn).padStart(2, "0");
  };

  const addEntry = (role, text, { typing = false } = {}) => {
    turn += 1;
    setTurn();
    const row = document.createElement("article");
    row.className = `chat-msg ${role}${typing ? " is-typing" : ""}`;

    const av = document.createElement("div");
    av.className = "chat-av";
    av.textContent = role === "user" ? "You" : "N";

    const col = document.createElement("div");
    col.className = "chat-msg-col";

    const label = document.createElement("div");
    label.className = "chat-msg-label";
    label.textContent = role === "user" ? "You" : "Nila";

    const body = document.createElement("div");
    body.className = "chat-msg-body";
    body.style.whiteSpace = "pre-wrap";
    body.textContent = text;

    col.append(label, body);
    row.append(av, col);
    log.appendChild(row);
    log.scrollTop = log.scrollHeight;
    return { row, body };
  };

  const renderChips = (suggestions) => {
    chips.innerHTML = "";
    (suggestions || []).forEach((s) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chat-suggest-btn";
      b.textContent = s;
      b.addEventListener("click", () => {
        input.value = s;
        input.focus();
        form.requestSubmit();
      });
      chips.appendChild(b);
    });
  };

  const ask = async (message) => {
    addEntry("user", message);
    const pending = addEntry("bot", "…", { typing: true });
    const btn = form.querySelector("button[type=submit]");
    btn.disabled = true;
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      pending.row.classList.remove("is-typing");
      pending.body.textContent = data.reply;
      renderChips(data.suggestions);
    } catch (err) {
      pending.row.classList.remove("is-typing");
      pending.body.textContent = "Chat is unavailable right now. Is the demo server running?";
      LS.fail(err);
    } finally {
      btn.disabled = false;
      input.focus();
      log.scrollTop = log.scrollHeight;
    }
  };

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const msg = input.value.trim();
    if (!msg) return;
    input.value = "";
    ask(msg);
  });

  try {
    const boot = await LS.getJSON("/api/chat");
    addEntry("bot", boot.reply || boot.welcome);
    renderChips(boot.suggestions);
    input.focus();
  } catch (err) {
    addEntry("bot", "Could not load chat. Start the demo with: python demo/app.py");
    LS.fail(err);
  }
})();
