(() => {
  const boot = async () => {
    const root = document.getElementById("chat-dock");
    if (!root) return;

    const panel = root.querySelector(".dock-panel");
    const toggle = root.querySelector(".dock-toggle");
    const closeBtn = root.querySelector(".dock-close");
    const log = root.querySelector(".dock-log");
    const form = root.querySelector(".dock-form");
    const input = root.querySelector(".dock-input");
    const chips = root.querySelector(".dock-chips");
    const page = document.body.dataset.page;

    // Full chat page already has the conversation UI.
    if (page === "chat") {
      root.classList.add("is-page-hidden");
      return;
    }

    let open = false;
    let booted = false;

    const setOpen = (next) => {
      open = next;
      root.classList.toggle("is-open", open);
      root.classList.toggle("is-minimized", !open);
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
      toggle.title = open ? "Minimize Nila" : "Open Nila";
      panel.hidden = !open;
      if (open) {
        input.focus();
        if (!booted) {
          booted = true;
          startChat();
        }
      }
    };

    const addEntry = (role, text, { typing = false } = {}) => {
      const row = document.createElement("article");
      row.className = `dock-msg ${role}${typing ? " is-typing" : ""}`;
      const body = document.createElement("div");
      body.className = "dock-msg-body";
      body.textContent = text;
      row.appendChild(body);
      log.appendChild(row);
      log.scrollTop = log.scrollHeight;
      return { row, body };
    };

    const renderChips = (suggestions) => {
      chips.innerHTML = "";
      (suggestions || []).slice(0, 5).forEach((s) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "dock-chip";
        b.textContent = s;
        b.addEventListener("click", () => {
          input.value = s;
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
        pending.body.textContent = "Chat unavailable. Is the demo running?";
      } finally {
        btn.disabled = false;
        input.focus();
        log.scrollTop = log.scrollHeight;
      }
    };

    const startChat = async () => {
      try {
        const data = await LS.getJSON("/api/chat");
        addEntry("bot", data.reply || data.welcome);
        renderChips(data.suggestions);
      } catch (_) {
        addEntry("bot", "Could not load chat.");
      }
    };

    const toggleOpen = () => setOpen(!open);
    toggle.addEventListener("click", toggleOpen);
    closeBtn.addEventListener("click", () => setOpen(false));
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const msg = input.value.trim();
      if (!msg) return;
      input.value = "";
      ask(msg);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && open) setOpen(false);
    });
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
