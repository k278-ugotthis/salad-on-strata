(() => {
  "use strict";

  const state = {
    authenticated: false,
    authRequired: true,
    system: null,
    status: null,
    catalog: null,
    hwPresets: null,
    selectedPresetId: null,
    autoPopulatedOnce: false,
    presetFilter: { compat: "usable", family: "", colabOnly: false, bestPerFamily: true, search: "" },
    apiKey: { mode: "key", enabled: true, api_key: "" },
    filter: "all",
    search: "",
    selectedModelKey: null,
    eventsEs: null,
    chatHistory: [],
    chatAbort: null,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function parseSimProfile() {
    const raw = ($("#sim-profile")?.value || "24,64,250,sm_89,salad").split(",");
    return {
      vram: raw[0] ?? "24",
      ram: raw[1] ?? "64",
      disk: raw[2] ?? "",
      arch: raw[3] ?? "",
      platform: raw[4] ?? "",
    };
  }

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function toast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind === "ok" ? "ok" : kind === "err" ? "err" : ""}`;
    el.textContent = msg;
    $("#toast-stack").appendChild(el);
    setTimeout(() => el.remove(), 5200);
  }

  async function apiFetch(url, opts = {}) {
    const res = await fetch(url, {
      credentials: "same-origin",
      headers: {
        ...(opts.body ? { "Content-Type": "application/json" } : {}),
        ...(opts.headers || {}),
      },
      ...opts,
    });
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { ok: false, error: text };
    }
    if (res.status === 401 && url.startsWith("/setup-api/") && !url.includes("/auth/")) {
      showAuthModal();
      throw new Error("Authentication required");
    }
    if (!res.ok) {
      throw new Error(data?.error || `HTTP ${res.status}`);
    }
    return data;
  }

  // ------------------------------------------------------------------ Tabs

  $$(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      $$(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
      if (target === "storage") {
        refreshJobs();
        refreshInstalled();
      } else if (target === "api") {
        refreshApiKey();
      } else if (target === "monitor") {
        refreshMetrics();
      }
    });
  });

  // ------------------------------------------------------------------ Auth

  function showAuthModal() {
    $("#auth-modal").hidden = false;
    $("#auth-password-input").focus();
  }

  function hideAuthModal() {
    $("#auth-modal").hidden = true;
    $("#auth-error").style.display = "none";
  }

  $("#auth-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const pw = $("#auth-password-input").value;
    try {
      await apiFetch("/setup-api/auth/login", {
        method: "POST",
        body: JSON.stringify({ password: pw }),
      });
      $("#auth-password-input").value = "";
      hideAuthModal();
      state.authenticated = true;
      await initAfterAuth();
    } catch (err) {
      const errBox = $("#auth-error");
      errBox.textContent = err.message || "Invalid password";
      errBox.style.display = "block";
    }
  });

  $("#btn-logout").addEventListener("click", async () => {
    await fetch("/setup-api/auth/logout", { method: "POST", credentials: "same-origin" });
    state.authenticated = false;
    if (state.eventsEs) {
      state.eventsEs.close();
      state.eventsEs = null;
    }
    showAuthModal();
  });

  // ------------------------------------------------------------------ Hardware & System Rendering

  function renderTopPills(sys, st) {
    const status = st?.status || "stopped";
    const pill = $("#top-status-pill");
    pill.dataset.state = status;
    const modelLabel = st?.active_params?.model || st?.active_params?.custom_label || "";
    $("#top-status-text").textContent =
      status === "running" && modelLabel
        ? `Running: ${modelLabel}`
        : status.charAt(0).toUpperCase() + status.slice(1);

    if (!sys) return;
    const gpu = sys.gpu || {};
    const mem = sys.memory || {};
    const disk = sys.storage || {};
    const gpuText = gpu.available
      ? `GPU: ${gpu.count}x ${gpu.gpus?.[0]?.name || "NVIDIA"} (${gpu.used_vram_gb}/${gpu.total_vram_gb} GB VRAM)`
      : "GPU: None detected";
    const ramText = `RAM: ${mem.used_gb}/${mem.total_gb} GB (${mem.limit_source})`;
    const diskText = `Disk Free: ${disk.free_gb} / ${disk.total_gb} GB`;

    $("#top-hw-pills").innerHTML = [
      `<span class="pill">${esc(gpuText)}</span>`,
      `<span class="pill">${esc(ramText)}</span>`,
      `<span class="pill">${esc(diskText)}</span>`,
    ].join("");
  }

  function renderHardwareCards(sys) {
    if (!sys) return;
    const gpu = sys.gpu || {};
    const mem = sys.memory || {};
    const cpu = sys.cpu || {};
    const disk = sys.storage || {};
    const bd = disk.breakdown || {};
    const eng = sys.engine || {};
    const salad = sys.salad || {};

    const gpuDetails = gpu.available
      ? (gpu.gpus || [])
          .map(
            (g) =>
              `<div class="small"><b>#${esc(g.index)} ${esc(g.name)}</b> (${esc(g.sm_arch || g.compute_cap || "?")}) — ${esc(g.vram_used_gb)}/${esc(g.vram_total_gb)} GB VRAM${g.temp_c != null ? `, ${g.temp_c}°C` : ""}${g.util_gpu_pct != null ? `, ${g.util_gpu_pct}% util` : ""}</div>`
          )
          .join("") +
        `<div class="small muted">Driver: ${esc(gpu.driver_version || "?")} &bull; Active compute PIDs: ${(gpu.compute_processes || []).length}</div>`
      : `<div class="small muted">${esc(gpu.note || "No NVIDIA GPU detected on this container")}</div>`;

    const installedFlavors = (eng.installed || []).map((e) => `${e.variant || e.backend} (${e.version})`).join(", ");
    const usableShapes = (eng.shapes || []).filter((s) => s.usable).map((s) => s.shape).join(", ");

    const saladBody = salad.on_salad
      ? `<div class="small"><span class="badge fits">SaladCloud Node</span> ${salad.imds_reachable ? '<span class="badge info">IMDS Reachable</span>' : '<span class="badge tight">Env Only</span>'}</div>
         <div class="small muted">${esc(JSON.stringify(salad.status || salad.env || {}))}</div>
         <div style="margin-top:4px;"><button class="btn btn-warn btn-sm" id="btn-salad-reallocate">Reallocate Node</button></div>`
      : `<div class="small muted">Standard Docker / Local host (Salad IMDS 169.254.169.254 not present)</div>`;

    $("#hw-cards").innerHTML = `
      <div class="card">
        <div class="card-header"><span class="card-title">GPU / CUDA</span><span class="badge ${gpu.available ? "fits" : "tight"}">${gpu.available ? `${gpu.count} GPU` : "CPU"}</span></div>
        <div class="kpi">${gpu.available ? `${gpu.free_vram_gb} GB free` : "0 GB VRAM"}</div>
        <div class="progress"><div class="progress-fill green" style="width:${gpu.total_vram_gb ? Math.min(100, (gpu.used_vram_gb / gpu.total_vram_gb) * 100) : 0}%"></div></div>
        ${gpuDetails}
      </div>

      <div class="card">
        <div class="card-header"><span class="card-title">Memory &amp; CPU</span><span class="badge info">${esc(mem.limit_source)}</span></div>
        <div class="kpi">${esc(mem.available_gb)} GB free / ${esc(mem.total_gb)} GB</div>
        <div class="progress"><div class="progress-fill" style="width:${esc(mem.percent)}%"></div></div>
        <div class="small">${esc(cpu.name)}</div>
        <div class="small muted">${cpu.physical_cores} cores / ${cpu.logical_threads} threads &bull; AVX2: ${cpu.avx2 ? "Yes" : "No"} &bull; AVX512: ${cpu.avx512 ? "Yes" : "No"}</div>
      </div>

      <div class="card">
        <div class="card-header"><span class="card-title">Storage (/data)</span><span class="badge ${disk.free_gb < 20 ? "disk" : "fits"}">${esc(disk.used_percent)}% used</span></div>
        <div class="kpi">${esc(disk.free_gb)} GB free / ${esc(disk.total_gb)} GB</div>
        <div class="progress"><div class="progress-fill ${disk.used_percent > 85 ? "warn" : ""}" style="width:${esc(disk.used_percent)}%"></div></div>
        <div class="small muted">Models/Data: ${bd.strata_data_gb || 0} GB &bull; HF Cache: ${bd.hf_cache_gb || 0} GB &bull; Partials: ${bd.partials_gb || 0} GB (${bd.partials_count || 0})</div>
      </div>

      <div class="card">
        <div class="card-header"><span class="card-title">Strata Engine &amp; Salad</span><span class="badge ${eng.usable ? "fits" : "tight"}">${eng.usable ? "Ready" : "Check"}</span></div>
        <div class="small"><b>Flavors:</b> ${esc(installedFlavors || "None")}</div>
        <div class="small muted">${usableShapes ? `Usable shapes: ${esc(usableShapes)}` : esc(eng.notice || "Checking engine compatibility...")}</div>
        ${saladBody}
      </div>
    `;

    const colabBanner = $("#colab-banner");
    const colab = sys?.colab || sys?.runtime?.colab;
    if (colabBanner) {
      if (colab && colab.on_colab) {
        colabBanner.hidden = false;
        const g0 = (sys?.gpu?.gpus || [])[0];
        const gpuLabel = colab.gpu_hint || (g0 ? g0.name : "GPU/CPU");
        $("#colab-banner-detail").textContent =
          `GPU: ${gpuLabel} • Storage: ${esc(sys?.storage?.strata_data_dir || "/content/strata-data")} • ` +
          `Google Drive: ${colab.drive_mounted ? "Mounted (/content/drive/MyDrive)" : "Local /content SSD"}` +
          (colab.tunnel_url ? ` • Tunnel: ${colab.tunnel_url}` : "");
        const actionsEl = $("#colab-banner-actions");
        if (actionsEl) {
          actionsEl.innerHTML =
            (colab.tunnel_url
              ? `<button class="btn btn-sm" id="btn-copy-colab-tunnel">Copy Tunnel URL</button>`
              : "") +
            `<button class="btn btn-primary btn-sm" id="btn-filter-colab-presets">Colab Presets</button>`;
          $("#btn-copy-colab-tunnel")?.addEventListener("click", async () => {
            await navigator.clipboard.writeText(colab.tunnel_url);
            toast("Copied Colab public tunnel URL", "ok");
          });
          $("#btn-filter-colab-presets")?.addEventListener("click", () => {
            const cb = $("#hw-preset-colab-only");
            if (cb) {
              cb.checked = true;
              state.presetFilter.colabOnly = true;
              refreshHardwarePresets();
              $("#hw-preset-panel")?.scrollIntoView({ behavior: "smooth" });
            }
          });
        }
      } else {
        colabBanner.hidden = true;
      }
    }

    const reBtn = $("#btn-salad-reallocate");
    if (reBtn) {
      reBtn.addEventListener("click", async () => {
        if (!confirm("Request SaladCloud to terminate this container and move to another GPU node? All in-memory state will stop.")) return;
        try {
          const res = await apiFetch("/setup-api/salad/reallocate", {
            method: "POST",
            body: JSON.stringify({ reason: "User requested node reallocation via Web Setup" }),
          });
          toast(res.ok ? "Reallocation requested on SaladCloud." : "Reallocation failed.", res.ok ? "ok" : "err");
        } catch (err) {
          toast(`Reallocation error: ${err.message}`, "err");
        }
      });
    }
  }

  // ------------------------------------------------------------------ Catalog Rendering

  async function refreshCatalog(force = false) {
    const simOn = $("#sim-toggle").checked;
    let url = `/setup-api/catalog?refresh=${force ? 1 : 0}`;
    if (simOn) {
      const sim = parseSimProfile();
      url += `&simulate_vram_gb=${encodeURIComponent(sim.vram)}&simulate_ram_gb=${encodeURIComponent(sim.ram)}`;
      if (sim.disk) url += `&simulate_disk_gb=${encodeURIComponent(sim.disk)}`;
      if (sim.arch) url += `&simulate_arch=${encodeURIComponent(sim.arch)}`;
    }
    try {
      const data = await apiFetch(url);
      state.catalog = data;
      renderCatalog();
    } catch (err) {
      toast(`Catalog error: ${err.message}`, "err");
    }
  }

  function renderCatalog() {
    const models = state.catalog?.models || [];
    const q = state.search.trim().toLowerCase();
    const f = state.filter;

    const filtered = models.filter((m) => {
      if (f === "fits" && m.verdict !== "fits") return false;
      if (f === "tight" && m.verdict !== "tight") return false;
      if (f === "slower" && m.verdict !== "slower") return false;
      if (f === "installed" && !m.installed) return false;
      if (f === "images" && !m.images) return false;
      if (q) {
        const hay = `${m.family} ${m.family_title} ${m.model} ${m.about}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    $("#catalog-count").textContent = `${filtered.length}/${models.length}`;
    const tbody = $("#catalog-tbody");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted">No models match current filter.</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((m) => {
        const key = `${m.family}::${m.model}`;
        const vBadge = `<span class="badge ${esc(m.verdict || "info")}" title="${esc(m.words || "")}">${esc(m.verdict || "?")}</span>`;
        const feat = [
          m.images ? '<span class="badge info">Vision</span>' : "",
          m.installed ? '<span class="badge fits">Installed</span>' : "",
          m.recommended ? '<span class="badge fits">Rec</span>' : "",
          m.experimental ? '<span class="badge tight">Exp</span>' : "",
        ]
          .filter(Boolean)
          .join(" ");
        return `
          <tr data-key="${esc(key)}" class="${state.selectedModelKey === key ? "selected" : ""}">
            <td>
              <div><b>${esc(m.model)}</b> <span class="muted small">(${esc(m.family_title)})</span></div>
              <div class="muted small">${esc(m.about || "")}</div>
            </td>
            <td>${vBadge}<div class="muted small">${esc(m.words || "")}</div></td>
            <td>
              <div>${esc(m.memory_gb ?? "?")} GB total</div>
              <div class="muted small">VRAM ${esc(m.need_vram_gb ?? "?")} / RAM ${esc(m.need_ram_gb ?? "?")} / Spill ${esc(m.spill_gb ?? 0)}</div>
            </td>
            <td>${esc(m.download_gb ?? "?")} GB</td>
            <td>${feat || '<span class="muted small">Text</span>'}</td>
            <td><button class="btn btn-sm btn-primary btn-select-model" data-family="${esc(m.family)}" data-model="${esc(m.model)}">Select</button></td>
          </tr>
        `;
      })
      .join("");

    $$(".btn-select-model").forEach((btn) => {
      btn.addEventListener("click", () => {
        const fam = btn.dataset.family;
        const mod = btn.dataset.model;
        const row = (state.catalog?.models || []).find((x) => x.family === fam && x.model === mod);
        selectCatalogModel(row);
      });
    });
  }

  function selectCatalogModel(row) {
    if (!row) return;
    state.selectedModelKey = `${row.family}::${row.model}`;
    $("#cfg-family").value = row.family;
    $("#cfg-model").value = row.model;
    $("#cfg-model-path").value = "";
    $("#cfg-custom-label").value = "";

    const dl = $("#context-options");
    if (Array.isArray(row.contexts) && row.contexts.length) {
      dl.innerHTML = row.contexts.map((c) => `<option value="${esc(c)}">`).join("");
      if (!$("#cfg-context").value) {
        $("#cfg-context").value = String(row.contexts[0]);
      }
    }
    renderCatalog();
    toast(`Selected ${row.family_title} / ${row.model}`, "info");
  }

  $("#catalog-search").addEventListener("input", (e) => {
    state.search = e.target.value;
    renderCatalog();
  });

  $$("#catalog-filters .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.filter = chip.dataset.filter;
      $$("#catalog-filters .chip").forEach((c) => c.classList.toggle("active", c === chip));
      renderCatalog();
    });
  });

  $("#sim-toggle").addEventListener("change", (e) => {
    $("#sim-profile").disabled = !e.target.checked;
    refreshCatalog(true);
    refreshHardwarePresets();
  });
  $("#sim-profile").addEventListener("change", () => {
    if ($("#sim-toggle").checked) {
      refreshCatalog(true);
      refreshHardwarePresets();
    }
  });
  $("#btn-refresh-catalog").addEventListener("click", () => {
    refreshCatalog(true);
    refreshHardwarePresets();
  });

  // ------------------------------------------------------------------ Launch Params & Lifecycle

  function gatherLaunchParams() {
    const p = {
      family: $("#cfg-family").value.trim(),
      model: $("#cfg-model").value.trim(),
      model_path: $("#cfg-model-path").value.trim(),
      custom_label: $("#cfg-custom-label").value.trim(),
      context: $("#cfg-context").value.trim(),
      kv: $("#cfg-kv").value.trim(),
      parallel: $("#cfg-parallel").value.trim(),
      vision: $("#cfg-vision").value.trim(),
      tune: $("#cfg-tune").value.trim(),
      gpu: $("#cfg-gpu").value.trim(),
      drafting: $("#cfg-drafting").value.trim(),
      draft_vocab: $("#cfg-draft-vocab").value.trim(),
      effort: $("#cfg-effort").value.trim(),
      loop: $("#cfg-loop").value.trim(),
      ple: $("#cfg-ple").value.trim(),
      thinking: $("#cfg-thinking").value.trim(),
      tier: $("#cfg-tier").value.trim(),
      vram_budget_gib: $("#cfg-vram-budget").value.trim(),
      ram_budget_gib: $("#cfg-ram-budget").value.trim(),
      mtp: $("#cfg-mtp").value,
      split_engine: $("#cfg-split-engine").value,
      expert_skip: $("#cfg-expert-skip").value.trim(),
      turbo: $("#cfg-turbo").checked,
      turbo_ssd: $("#cfg-turbo-ssd").checked,
      turbo_max: $("#cfg-turbo-max").checked,
      fast_kernels: $("#cfg-fast-kernels").checked,
      deterministic: $("#cfg-deterministic").checked,
      retune: $("#cfg-retune").checked,
      mock: $("#cfg-mock").checked,
    };
    const rawSets = $("#cfg-extra-sets").value.trim();
    if (rawSets) {
      p.extra_sets = rawSets.split(/\n+/).map((s) => s.trim()).filter((s) => s.includes("="));
    }
    const clean = {};
    for (const [k, v] of Object.entries(p)) {
      if (v !== "" && v !== false && v !== null && v !== undefined) {
        clean[k] = v;
      } else if (k === "tune") {
        clean[k] = v;
      }
    }
    return clean;
  }

  function applyLaunchParams(p) {
    if (!p) return;
    $("#cfg-family").value = p.family || "";
    $("#cfg-model").value = p.model || "";
    $("#cfg-model-path").value = p.model_path || "";
    $("#cfg-custom-label").value = p.custom_label || "";
    $("#cfg-context").value = p.context || "";
    $("#cfg-kv").value = p.kv || "";
    $("#cfg-parallel").value = p.parallel || "";
    $("#cfg-vision").value = p.vision || "";
    $("#cfg-tune").value = p.tune || "skip";
    $("#cfg-gpu").value = p.gpu || "";
    $("#cfg-drafting").value = p.drafting || "";
    $("#cfg-draft-vocab").value = p.draft_vocab || "";
    $("#cfg-effort").value = p.effort || "";
    $("#cfg-loop").value = p.loop || "";
    $("#cfg-ple").value = p.ple || "";
    $("#cfg-thinking").value = p.thinking || "";
    $("#cfg-tier").value = p.tier || "";
    $("#cfg-vram-budget").value = p.vram_budget_gib || "";
    $("#cfg-ram-budget").value = p.ram_budget_gib || "";
    $("#cfg-mtp").value = p.mtp || "";
    $("#cfg-split-engine").value = p.split_engine || "";
    $("#cfg-expert-skip").value = p.expert_skip || "";
    $("#cfg-turbo").checked = Boolean(p.turbo);
    $("#cfg-turbo-ssd").checked = Boolean(p.turbo_ssd);
    $("#cfg-turbo-max").checked = Boolean(p.turbo_max);
    $("#cfg-fast-kernels").checked = Boolean(p.fast_kernels);
    $("#cfg-deterministic").checked = Boolean(p.deterministic);
    $("#cfg-retune").checked = Boolean(p.retune);
    $("#cfg-mock").checked = Boolean(p.mock);
    $("#cfg-extra-sets").value = Array.isArray(p.extra_sets) ? p.extra_sets.join("\n") : "";
  }

  $("#btn-plan").addEventListener("click", async () => {
    const box = $("#plan-output");
    box.style.display = "block";
    box.textContent = "Computing Strata launch plan...";
    try {
      const data = await apiFetch("/setup-api/plan", {
        method: "POST",
        body: JSON.stringify(gatherLaunchParams()),
      });
      box.textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      box.textContent = `Plan error: ${err.message}`;
    }
  });

  $("#btn-dl-catalog").addEventListener("click", async () => {
    try {
      const params = gatherLaunchParams();
      const res = await apiFetch("/setup-api/download/catalog", {
        method: "POST",
        body: JSON.stringify(params),
      });
      toast(`Queued catalog download: ${res.job.title}`, "ok");
      $$(".tab-btn").find((b) => b.dataset.tab === "storage")?.click();
      refreshJobs();
    } catch (err) {
      toast(`Download start error: ${err.message}`, "err");
    }
  });

  $("#btn-start-model").addEventListener("click", async () => {
    try {
      const res = await apiFetch("/setup-api/model/start", {
        method: "POST",
        body: JSON.stringify(gatherLaunchParams()),
      });
      toast(`Launching model (${res.status})... watch Live Metrics & Logs for progress.`, "ok");
      refreshStatus();
    } catch (err) {
      toast(`Start failed: ${err.message}`, "err");
    }
  });

  $("#btn-restart-model").addEventListener("click", async () => {
    try {
      await apiFetch("/setup-api/model/restart", { method: "POST" });
      toast("Restarting model...", "ok");
      refreshStatus();
    } catch (err) {
      toast(`Restart error: ${err.message}`, "err");
    }
  });

  async function doStopModel(mode = "stop", freeCaches = false) {
    try {
      const res = await apiFetch("/setup-api/model/stop", {
        method: "POST",
        body: JSON.stringify({ mode, free_caches: freeCaches }),
      });
      toast(
        `${mode === "unload" ? "Unloaded VRAM" : "Stopped model"}: freed ${res.vram_freed_gb} GB VRAM, ${res.ram_freed_gb} GB RAM (${(res.pids_terminated || []).length} PIDs stopped)`,
        "ok"
      );
      await refreshAll();
      return res;
    } catch (err) {
      toast(`Stop failed: ${err.message}`, "err");
      return null;
    }
  }

  $("#btn-stop-model").addEventListener("click", () => doStopModel("stop", false));
  $("#btn-top-stop").addEventListener("click", () => doStopModel("stop", false));
  $("#btn-top-unload").addEventListener("click", () => doStopModel("unload", false));

  // Presets
  async function refreshPresets() {
    try {
      const data = await apiFetch("/setup-api/presets");
      const picker = $("#preset-picker");
      const custom = Object.values(data.setup_presets || {});
      picker.innerHTML =
        '<option value="">-- Load Saved Preset --</option>' +
        custom.map((p) => `<option value="${esc(p.name)}">${esc(p.name)}</option>`).join("");
      picker._presets = data.setup_presets || {};
    } catch {
      // ignore
    }
  }

  $("#preset-picker").addEventListener("change", (e) => {
    const name = e.target.value;
    const p = e.target._presets?.[name];
    if (p?.params) {
      applyLaunchParams(p.params);
      toast(`Loaded preset '${name}'`, "info");
    }
  });

  $("#btn-save-preset").addEventListener("click", async () => {
    const name = $("#preset-save-name").value.trim();
    if (!name) return toast("Enter a preset name first.", "err");
    try {
      await apiFetch("/setup-api/presets", {
        method: "POST",
        body: JSON.stringify({ name, params: gatherLaunchParams() }),
      });
      toast(`Saved preset '${name}'`, "ok");
      refreshPresets();
    } catch (err) {
      toast(`Save preset error: ${err.message}`, "err");
    }
  });

  // ------------------------------------------------------------------ Auto Hardware Presets (GPU VRAM + RAM Catalog)

  function _formatCtxShort(ctx) {
    const n = Number(ctx);
    if (!Number.isFinite(n) || n <= 0) return String(ctx || "Auto");
    return n >= 1024 ? `${Math.round(n / 1024)}K` : String(n);
  }

  function _syncFamilyFilterOptions(families) {
    const sel = $("#hw-preset-family-filter");
    if (!sel || !Array.isArray(families) || !families.length) return;
    const desired = state.presetFilter.family || sel.value || "";
    const sig = families.map((f) => `${f.id}:${f.usable_count}:${f.total}`).join("|");
    if (sel.dataset.sig === sig) {
      if (sel.value !== desired) sel.value = desired;
      return;
    }
    sel.dataset.sig = sig;
    sel.innerHTML =
      '<option value="">All families</option>' +
      families
        .map((f) => {
          const title = f.title || f.id;
          const cnt = f.total ? ` (${f.usable_count || 0}/${f.total})` : "";
          return `<option value="${esc(f.id)}">${esc(title)}${esc(cnt)}</option>`;
        })
        .join("");
    if (desired && families.some((f) => f.id === desired)) {
      sel.value = desired;
    } else {
      sel.value = "";
      state.presetFilter.family = "";
    }
  }

  function renderHardwarePresets() {
    const data = state.hwPresets;
    const grid = $("#hw-preset-grid");
    const sub = $("#hw-preset-subtitle");
    if (!grid || !sub) return;
    if (!data) {
      grid.innerHTML = '<div class="muted small">Loading hardware presets...</div>';
      return;
    }

    _syncFamilyFilterOptions(data.families);

    const hw = data.hardware || {};
    const simTag = hw.simulated ? "Preview" : "Detected";
    const fams = Array.isArray(data.families) ? data.families : [];
    const runnableFams = fams.filter((f) => (f.usable_count || 0) > 0).length;
    const srcTag = data.source === "strata_catalog" ? "Live Strata Catalog" : "Builtin Fallback";
    const usableTotal = data.usable_count ?? data.filtered_count ?? 0;
    const famText = fams.length ? ` • ${runnableFams}/${fams.length} families` : "";
    sub.textContent = `${simTag}: ${hw.vram_gb || 0} GB VRAM • ${hw.ram_gb || 0} GB RAM • ${hw.disk_free_gb || 0} GB Free — ${usableTotal}/${data.total_presets || 0} runnable${famText} • Showing ${data.filtered_count || 0} (${srcTag})`;

    const presets = data.presets || [];
    if (!presets.length) {
      grid.innerHTML = '<div class="muted small">No model presets match this filter on the current hardware. Try clicking "Show All" or unchecking filters.</div>';
      return;
    }

    grid.innerHTML = presets
      .map((p) => {
        const c = p.compat || "compatible";
        const isRec = c === "recommended";
        const isSel = state.selectedPresetId === p.id;
        const badgeCls =
          isRec ? "recommended" : c === "compatible" ? "fits" : c === "tight" ? "tight" : c === "slower" ? "slower" : "disk";
        const badgeText =
          isRec ? "RECOMMENDED" : c === "compatible" ? "FITS" : c === "tight" ? "TIGHT" : c === "slower" ? "SLOWER / SPILL" : "DISK / NO FIT";
        const pr = p.params || {};
        const req = p.requirements || {};

        const pills = [
          `<span class="badge info">${esc(pr.family)} / ${esc(pr.model)}</span>`,
          `<span class="badge">Ctx ${_formatCtxShort(pr.context)}</span>`,
          pr.kv ? `<span class="badge">KV ${esc(pr.kv)}</span>` : "",
          pr.parallel ? `<span class="badge">P${esc(pr.parallel)}</span>` : "",
          pr.vision ? `<span class="badge">Vision ${esc(pr.vision)}</span>` : "",
          pr.tune ? `<span class="badge">Tune ${esc(pr.tune)}</span>` : "",
          pr.drafting && pr.drafting !== "off" ? `<span class="badge">Drafting ${esc(pr.drafting)}${pr.draft_vocab ? `:${esc(pr.draft_vocab)}` : ""}</span>` : "",
          pr.mtp && pr.mtp !== "off" ? `<span class="badge">MTP ${esc(pr.mtp)}</span>` : "",
          pr.effort ? `<span class="badge">Effort ${esc(pr.effort)}</span>` : "",
          pr.loop && pr.loop !== "off" ? `<span class="badge">Loop ${esc(pr.loop)}</span>` : "",
          pr.ple && pr.ple !== "off" ? `<span class="badge">PLE ${esc(pr.ple)}</span>` : "",
          pr.tier ? `<span class="badge">Tier ${esc(pr.tier)}</span>` : "",
          pr.thinking && pr.thinking !== "auto" ? `<span class="badge">Thinking ${esc(pr.thinking)}</span>` : "",
          pr.turbo_ssd ? `<span class="badge">Turbo-SSD</span>` : "",
          ...(Array.isArray(pr.extra_sets) ? pr.extra_sets.map((s) => `<span class="badge">${esc(s)}</span>`) : []),
        ]
          .filter(Boolean)
          .join("");

        const metaParts = [esc(p.tier_label || "")];
        if (req.min_vram_gb > 0) metaParts.push(`VRAM ~${esc(req.min_vram_gb)}G`);
        if (req.min_ram_gb > 0) metaParts.push(`RAM ~${esc(req.min_ram_gb)}G`);
        if (req.spill_gb > 0) metaParts.push(`Spill ~${esc(req.spill_gb)}G`);

        return `
          <div class="preset-card ${isRec ? "recommended" : ""} ${isSel ? "selected" : ""} ${c === "incompatible" ? "incompatible" : ""}">
            <div>
              <div class="card-header" style="margin-bottom: 4px;">
                <strong style="font-size: 13px;">${esc(p.name)}</strong>
                <div class="row-actions">
                  ${p.installed ? '<span class="badge fits">Installed</span>' : ""}
                  ${p.colab_ready ? '<span class="badge colab">Colab</span>' : ""}
                  <span class="badge ${badgeCls}">${badgeText}</span>
                </div>
              </div>
              <div class="small muted" style="margin-bottom: 6px;">${metaParts.filter(Boolean).join(" &bull; ")}</div>
              <div class="small" style="margin-bottom: 8px; color: #c9d1d9;">${esc(p.summary)}</div>
              <div class="preset-flags">${pills}</div>
              <div class="small muted" style="margin-top: 8px;">${esc(p.compat_reason || "")}</div>
            </div>
            <div class="row-actions" style="margin-top: 6px;">
              <button class="btn btn-success btn-sm btn-apply-hw-preset" data-preset-id="${esc(p.id)}">Apply Preset</button>
              <button class="btn btn-primary btn-sm btn-plan-hw-preset" data-preset-id="${esc(p.id)}">Apply &amp; Plan</button>
            </div>
          </div>
        `;
      })
      .join("");

    $$(".btn-apply-hw-preset").forEach((btn) =>
      btn.addEventListener("click", () => applyHardwarePreset(btn.dataset.presetId, false))
    );
    $$(".btn-plan-hw-preset").forEach((btn) =>
      btn.addEventListener("click", () => applyHardwarePreset(btn.dataset.presetId, true))
    );
  }

  async function applyHardwarePreset(presetId, runPlan = false, opts = {}) {
    try {
      const payload = { preset_id: presetId || "auto", run_plan: false };
      if ($("#sim-toggle")?.checked) {
        const sim = parseSimProfile();
        payload.simulate_vram_gb = sim.vram;
        payload.simulate_ram_gb = sim.ram;
        if (sim.disk) payload.simulate_disk_gb = sim.disk;
        if (sim.arch) payload.simulate_arch = sim.arch;
        if (sim.platform) payload.simulate_platform = sim.platform;
      }
      const res = await apiFetch("/setup-api/hardware-presets/apply", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (!res || !res.params) return;
      state.selectedPresetId = res.preset?.id || presetId;
      state.autoPopulatedOnce = true;
      applyLaunchParams(res.params);
      const adv = document.querySelector("#launch-panel details.adv");
      if (adv) adv.open = true;
      renderHardwarePresets();
      if (!opts.silent) {
        toast(`Applied preset: ${res.preset?.name || state.selectedPresetId}`, "ok");
      }
      if (runPlan) {
        if ($("#sim-toggle")?.checked) {
          toast("Preview simulator active: applied parameters to Launch Configurator (turn off Preview Fit to run --plan on actual GPU).", "info");
        } else {
          $("#btn-plan")?.click();
        }
      }
    } catch (err) {
      if (!opts.silent) toast(`Apply preset failed: ${err.message}`, "err");
    }
  }

  async function refreshHardwarePresets() {
    try {
      const params = new URLSearchParams();
      if ($("#sim-toggle")?.checked) {
        const sim = parseSimProfile();
        params.set("simulate_vram_gb", sim.vram);
        params.set("simulate_ram_gb", sim.ram);
        if (sim.disk) params.set("simulate_disk_gb", sim.disk);
        if (sim.arch) params.set("simulate_arch", sim.arch);
        if (sim.platform) params.set("simulate_platform", sim.platform);
      }
      const f = state.presetFilter || {};
      params.set("compat", f.compat || "usable");
      params.set("best_per_family", f.bestPerFamily === false ? "0" : "1");
      if (f.family) params.set("family", f.family);
      if (f.colabOnly) params.set("colab_only", "1");
      if (f.search) params.set("q", f.search);

      const data = await apiFetch(`/setup-api/hardware-presets?${params.toString()}`);
      state.hwPresets = data;
      renderHardwarePresets();

      const runtimeStatus = state.status?.status || "stopped";
      const hasConfigInput = Boolean($("#cfg-model")?.value?.trim() || $("#cfg-model-path")?.value?.trim());
      if (!state.autoPopulatedOnce && runtimeStatus === "stopped" && !hasConfigInput && data.auto_preset_id) {
        state.autoPopulatedOnce = true;
        await applyHardwarePreset(data.auto_preset_id, false, { silent: true });
      }
    } catch (err) {
      const grid = $("#hw-preset-grid");
      if (grid) grid.innerHTML = `<div class="muted small">Failed to load presets: ${esc(err.message)}</div>`;
    }
  }

  $$("#hw-preset-compat-chips .chip").forEach((chip) =>
    chip.addEventListener("click", () => {
      $$("#hw-preset-compat-chips .chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.presetFilter.compat = chip.dataset.pcompat || "usable";
      refreshHardwarePresets();
    })
  );
  $("#hw-preset-best-per-family")?.addEventListener("change", () => {
    state.presetFilter.bestPerFamily = Boolean($("#hw-preset-best-per-family").checked);
    refreshHardwarePresets();
  });
  $("#hw-preset-colab-only")?.addEventListener("change", () => {
    state.presetFilter.colabOnly = Boolean($("#hw-preset-colab-only").checked);
    refreshHardwarePresets();
  });
  $("#hw-preset-family-filter")?.addEventListener("change", () => {
    state.presetFilter.family = $("#hw-preset-family-filter").value;
    refreshHardwarePresets();
  });
  $("#hw-preset-search")?.addEventListener("input", () => {
    state.presetFilter.search = $("#hw-preset-search").value.trim();
    refreshHardwarePresets();
  });
  $("#btn-auto-setup-best")?.addEventListener("click", () => applyHardwarePreset("auto", false));
  $("#btn-auto-plan-best")?.addEventListener("click", () => applyHardwarePreset("auto", true));
  $("#btn-refresh-hw-presets")?.addEventListener("click", () => refreshHardwarePresets());

  // ------------------------------------------------------------------ Downloads, Installed & Storage Cleanup

  $("#btn-hf-download").addEventListener("click", async () => {
    try {
      const res = await apiFetch("/setup-api/download/hf", {
        method: "POST",
        body: JSON.stringify({
          repo_id: $("#hf-repo").value.trim(),
          filename: $("#hf-filename").value.trim(),
          allow_patterns: $("#hf-patterns").value.trim(),
          target_name: $("#hf-target").value.trim(),
          hf_token: $("#hf-token").value.trim(),
        }),
      });
      toast(`Started HF download job ${res.job.id}`, "ok");
      refreshJobs();
    } catch (err) {
      toast(`HF download error: ${err.message}`, "err");
    }
  });

  $("#btn-url-download").addEventListener("click", async () => {
    const extraEnv = {};
    for (const line of $("#url-env").value.split(/\n+/)) {
      const idx = line.indexOf("=");
      if (idx > 0) extraEnv[line.slice(0, idx).trim()] = line.slice(idx + 1).trim();
    }
    try {
      const res = await apiFetch("/setup-api/download/url", {
        method: "POST",
        body: JSON.stringify({
          source_url: $("#url-source").value.trim(),
          target_name: $("#url-target").value.trim(),
          extra_env: extraEnv,
        }),
      });
      toast(`Started URL download job ${res.job.id}`, "ok");
      refreshJobs();
    } catch (err) {
      toast(`URL download error: ${err.message}`, "err");
    }
  });

  async function refreshJobs() {
    try {
      const data = await apiFetch("/setup-api/jobs");
      const box = $("#jobs-list");
      const jobs = data.jobs || [];
      if (!jobs.length) {
        box.innerHTML = '<div class="muted small">No download jobs yet.</div>';
        return;
      }
      box.innerHTML = jobs
        .map((j) => {
          const active = ["queued", "running", "verifying"].includes(j.status);
          return `
            <div style="border:1px solid var(--border); border-radius:8px; padding:10px;">
              <div class="card-header">
                <div><b>${esc(j.title)}</b> <span class="badge ${j.status === "completed" ? "fits" : j.status === "failed" ? "disk" : "info"}">${esc(j.status)}</span></div>
                <div class="row-actions">
                  ${active ? `<button class="btn btn-danger btn-sm btn-cancel-job" data-id="${esc(j.id)}">Cancel &amp; Discard</button>` : ""}
                  ${j.status === "completed" && j.dest_dir ? `<button class="btn btn-success btn-sm btn-use-downloaded" data-path="${esc(j.dest_dir)}">Use in Launch</button>` : ""}
                </div>
              </div>
              <div class="progress" style="margin:6px 0;"><div class="progress-fill ${j.status === "completed" ? "green" : ""}" style="width:${esc(j.percent)}%"></div></div>
              <div class="small muted">${esc(j.percent)}% &bull; ${esc(j.done_human)} / ${esc(j.total_human || "?")} ${j.speed_human ? `&bull; ${esc(j.speed_human)}` : ""} ${j.phase ? `&bull; ${esc(j.phase)}` : ""}</div>
              ${j.error ? `<div class="small" style="color:var(--danger); margin-top:4px;">${esc(j.error)}</div>` : ""}
              ${(j.tail_logs || []).length ? `<details style="margin-top:6px;"><summary class="small muted" style="cursor:pointer;">Job Logs (${(j.tail_logs || []).length})</summary><pre class="console" style="max-height:150px; margin-top:4px;">${esc((j.tail_logs || []).join("\n"))}</pre></details>` : ""}
            </div>
          `;
        })
        .join("");

      $$(".btn-cancel-job").forEach((b) =>
        b.addEventListener("click", async () => {
          try {
            const res = await apiFetch(`/setup-api/jobs/${encodeURIComponent(b.dataset.id)}/cancel?discard=true`, { method: "POST" });
            toast(`Cancelled & discarded partial data`, "ok");
            refreshJobs();
            refreshInstalled();
          } catch (err) {
            toast(`Cancel failed: ${err.message}`, "err");
          }
        })
      );

      $$(".btn-use-downloaded").forEach((b) =>
        b.addEventListener("click", () => {
          $("#cfg-model-path").value = b.dataset.path;
          $("#cfg-family").value = "";
          $("#cfg-model").value = "";
          $$(".tab-btn").find((t) => t.dataset.tab === "setup")?.click();
          toast(`Selected ${b.dataset.path}`, "info");
        })
      );
    } catch {
      // ignore
    }
  }

  async function refreshInstalled() {
    try {
      const data = await apiFetch("/setup-api/models/installed");
      const items = [
        ...(data.custom_models || []).map((x) => ({ ...x, category: "Custom / HF / URL" })),
        ...(data.data_folders || []).map((x) => ({ ...x, category: "Strata Folder" })),
      ];
      const box = $("#installed-list");
      if (!items.length) {
        box.innerHTML = '<div class="muted small">No downloaded models found under `/data/Strata-data` yet.</div>';
        return;
      }
      box.innerHTML = items
        .map(
          (item) => `
          <div style="border:1px solid var(--border); border-radius:8px; padding:10px; display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <div>
              <div><b>${esc(item.name)}</b> <span class="badge info">${esc(item.size_human)}</span> ${item.is_preloaded_symlink ? '<span class="badge fits">Preloaded Image Symlink</span>' : ""}</div>
              <div class="small muted mono">${esc(item.path)}</div>
            </div>
            <div class="row-actions">
              <button class="btn btn-sm btn-primary btn-load-path" data-path="${esc(item.path)}">Use Path</button>
              <button class="btn btn-sm btn-danger btn-del-model" data-path="${esc(item.path)}" data-name="${esc(item.name)}">Delete</button>
            </div>
          </div>
        `
        )
        .join("");

      $$(".btn-load-path").forEach((b) =>
        b.addEventListener("click", () => {
          $("#cfg-model-path").value = b.dataset.path;
          $("#cfg-family").value = "";
          $("#cfg-model").value = "";
          $$(".tab-btn").find((t) => t.dataset.tab === "setup")?.click();
        })
      );

      $$(".btn-del-model").forEach((b) =>
        b.addEventListener("click", async () => {
          if (!confirm(`Delete '${b.dataset.name}' (${b.dataset.path}) to free disk space?`)) return;
          try {
            const res = await apiFetch("/setup-api/models/delete", {
              method: "POST",
              body: JSON.stringify({ path: b.dataset.path, stop_if_running: true }),
            });
            toast(`Deleted ${b.dataset.name}: freed ${res.freed_human}`, "ok");
            await refreshAll();
          } catch (err) {
            toast(`Delete error: ${err.message}`, "err");
          }
        })
      );
    } catch (err) {
      toast(`Scan installed failed: ${err.message}`, "err");
    }
  }

  async function runCleanup() {
    const scopes = $$(".cleanup-scope:checked").map((el) => el.value);
    try {
      const res = await apiFetch("/setup-api/storage/cleanup", {
        method: "POST",
        body: JSON.stringify({ scopes }),
      });
      const out = $("#cleanup-result");
      out.style.display = "block";
      out.textContent = JSON.stringify(res, null, 2);
      toast(`Storage cleanup reclaimed ${res.freed_human}`, "ok");
      refreshSystem();
      refreshInstalled();
    } catch (err) {
      toast(`Cleanup failed: ${err.message}`, "err");
    }
  }

  $("#btn-run-cleanup").addEventListener("click", runCleanup);
  $("#btn-stop-and-clean").addEventListener("click", async () => {
    await doStopModel("stop", true);
    await runCleanup();
  });
  $("#btn-refresh-jobs").addEventListener("click", refreshJobs);
  $("#btn-refresh-installed").addEventListener("click", refreshInstalled);

  // ------------------------------------------------------------------ API Key & Snippets

  async function refreshApiKey() {
    try {
      const data = await apiFetch("/setup-api/api-key?reveal=1");
      state.apiKey = data;
      $("#api-key-input").value = data.api_key || "";
      renderClientSnippets();
    } catch {
      // ignore
    }
  }

  function renderClientSnippets() {
    const origin = window.location.origin;
    const key = state.apiKey?.enabled ? state.apiKey.api_key : "no-key-required";
    const activeModel = state.status?.active_params?.model || state.status?.active_params?.custom_label || "strata-model";

    $("#endpoints-summary").textContent = [
      `Web Setup UI:      ${origin}/setup`,
      `Strata Chat UI:    ${origin}/chat`,
      `OpenAI Base URL:   ${origin}/v1`,
      `Anthropic Base:    ${origin}`,
      `Health Check:      ${origin}/health`,
      `Auth Mode:         ${state.apiKey?.enabled ? "Bearer API Key Required" : "No API Key (Open)"}`,
    ].join("\n");

    $("#snip-openai-curl").textContent = `curl -N ${origin}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${key}" \\
  -d '{
    "model": "${activeModel}",
    "stream": true,
    "messages": [{"role": "user", "content": "Hello from SaladCloud!"}]
  }'`;

    $("#snip-anthropic-curl").textContent = `# Claude Code environment:
export ANTHROPIC_BASE_URL="${origin}"
export ANTHROPIC_AUTH_TOKEN="${key}"

# Direct Anthropic /v1/messages call:
curl ${origin}/v1/messages \\
  -H "Content-Type: application/json" \\
  -H "x-api-key: ${key}" \\
  -H "anthropic-version: 2023-06-01" \\
  -d '{
    "model": "${activeModel}",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Explain KV cache quantization."}]
  }'`;

    $("#snip-python").textContent = `from openai import OpenAI

client = OpenAI(
    base_url="${origin}/v1",
    api_key="${key}",
)
resp = client.chat.completions.create(
    model="${activeModel}",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)
for chunk in resp:
    delta = chunk.choices[0].delta
    if getattr(delta, "content", None):
        print(delta.content, end="", flush=True)`;

    $("#snip-opencode").textContent = JSON.stringify(
      {
        provider: {
          "salad-strata": {
            npm: "@ai-sdk/openai-compatible",
            options: {
              baseURL: `${origin}/v1`,
              apiKey: key,
            },
            models: {
              [activeModel]: { name: activeModel },
            },
          },
        },
      },
      null,
      2
    );
  }

  $("#btn-toggle-key-vis").addEventListener("click", () => {
    const inp = $("#api-key-input");
    const show = inp.type === "password";
    inp.type = show ? "text" : "password";
    $("#btn-toggle-key-vis").textContent = show ? "Hide" : "Show";
  });

  $("#btn-copy-key").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("#api-key-input").value);
    toast("Copied API key", "ok");
  });

  async function saveApiKeyAction(action) {
    try {
      const res = await apiFetch("/setup-api/api-key", {
        method: "POST",
        body: JSON.stringify({
          action,
          api_key: $("#api-key-input").value.trim(),
          restart_if_running: $("#api-key-restart").checked,
        }),
      });
      state.apiKey = res;
      $("#api-key-input").value = res.api_key || "";
      renderClientSnippets();
      toast(
        action === "disable"
          ? "Inference API key disabled"
          : `Inference API key updated${res.restarted ? " (server restarted)" : ""}`,
        "ok"
      );
    } catch (err) {
      toast(`API key update failed: ${err.message}`, "err");
    }
  }

  $("#btn-save-api-key").addEventListener("click", () => saveApiKeyAction("set"));
  $("#btn-gen-api-key").addEventListener("click", () => saveApiKeyAction("generate"));
  $("#btn-disable-api-key").addEventListener("click", () => {
    if (confirm("Disable inference API key authentication? Anyone with your Salad URL will be able to send inference requests.")) {
      saveApiKeyAction("disable");
    }
  });

  // ------------------------------------------------------------------ Live Metrics & SSE Logs

  async function refreshMetrics() {
    try {
      const m = await apiFetch("/setup-api/metrics");
      const gpus = m.gpu?.gpus || [];
      const mem = m.memory || {};
      const disk = m.storage || {};
      const strataHealth = m.strata?.health || {};
      const strataMetrics = m.strata?.metrics || {};
      const procs = m.gpu?.compute_processes || [];

      $("#monitor-metrics-grid").innerHTML = `
        <div class="card">
          <div class="card-title">GPU Telemetry &amp; VRAM</div>
          ${
            gpus.length
              ? gpus
                  .map(
                    (g) =>
                      `<div class="small"><b>#${g.index} ${esc(g.name)}</b>: ${g.vram_used_gb}/${g.vram_total_gb} GB VRAM &bull; ${g.util_gpu_pct ?? "?"}% GPU &bull; ${g.temp_c ?? "?"}°C &bull; ${g.power_w ?? "?"}W</div>`
                  )
                  .join("")
              : '<div class="muted small">No NVIDIA GPU detected</div>'
          }
          <div class="small muted">Active GPU PIDs: ${procs.length ? procs.map((p) => `${p.pid} (${p.used_gpu_memory_mb} MiB)`).join(", ") : "None (VRAM Free)"}</div>
        </div>
        <div class="card">
          <div class="card-title">Cgroup RAM &amp; Disk</div>
          <div class="small">RAM: ${mem.used_gb} / ${mem.total_gb} GB (${mem.percent}%) [${esc(mem.limit_source)}]</div>
          <div class="small">Disk Free: ${disk.free_gb} / ${disk.total_gb} GB</div>
        </div>
        <div class="card">
          <div class="card-title">Strata Server Status</div>
          <div class="small">Runtime: <b>${esc(m.runtime_status)}</b> &bull; Loaded: ${esc(strataHealth.loaded ?? false)}</div>
          <div class="code-block" style="max-height:140px; overflow:auto;">${esc(JSON.stringify(strataMetrics || strataHealth || {}, null, 2))}</div>
        </div>
      `;
    } catch {
      // ignore
    }
  }

  function connectEventsSSE() {
    if (state.eventsEs) return;
    const logEl = $("#live-logs");
    const es = new EventSource("/setup-api/events", { withCredentials: true });
    state.eventsEs = es;

    es.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "init") {
          logEl.textContent = (msg.logs || []).join("\n") + "\n";
        } else if (msg.type === "log") {
          logEl.textContent += `[${msg.source}] ${msg.line}\n`;
          if (logEl.textContent.length > 150000) {
            logEl.textContent = logEl.textContent.slice(-100000);
          }
        } else if (msg.type === "state") {
          refreshStatus();
        }
        if ($("#logs-autoscroll").checked) {
          logEl.scrollTop = logEl.scrollHeight;
        }
      } catch {
        // ignore
      }
    };
  }

  $("#btn-clear-logs-view").addEventListener("click", () => {
    $("#live-logs").textContent = "";
  });

  // ------------------------------------------------------------------ Streaming Chat Playground

  function renderChat() {
    const box = $("#chat-box");
    box.innerHTML = state.chatHistory
      .map((m) => {
        const thinkHtml = m.thinking ? `<div class="chat-thinking">${esc(m.thinking)}</div>` : "";
        return `<div class="chat-msg ${esc(m.role)}">${thinkHtml}<div>${esc(m.content)}</div></div>`;
      })
      .join("");
    box.scrollTop = box.scrollHeight;
  }

  async function sendChatPrompt() {
    const prompt = $("#chat-input").value.trim();
    if (!prompt) return;
    $("#chat-input").value = "";
    state.chatHistory.push({ role: "user", content: prompt });
    const assistantMsg = { role: "assistant", thinking: "", content: "" };
    state.chatHistory.push(assistantMsg);
    renderChat();

    const ctrl = new AbortController();
    state.chatAbort = ctrl;
    $("#btn-chat-send").disabled = true;
    $("#btn-chat-abort").disabled = false;

    const headers = { "Content-Type": "application/json" };
    if (state.apiKey?.enabled && state.apiKey?.api_key) {
      headers["Authorization"] = `Bearer ${state.apiKey.api_key}`;
    }

    const t0 = performance.now();
    let tokens = 0;
    try {
      const resp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers,
        signal: ctrl.signal,
        body: JSON.stringify({
          model: $("#chat-model-name").value.trim() || "strata",
          stream: true,
          max_tokens: Number($("#chat-max-tokens").value || 512),
          messages: state.chatHistory.slice(0, -1).map((m) => ({ role: m.role, content: m.content })),
        }),
      });
      if (!resp.ok) {
        const txt = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${txt}`);
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data:")) continue;
          const payload = trimmed.slice(5).trim();
          if (payload === "[DONE]") continue;
          try {
            const parsed = JSON.parse(payload);
            const delta = parsed?.choices?.[0]?.delta || {};
            if (delta.reasoning_content) assistantMsg.thinking += delta.reasoning_content;
            if (delta.content) {
              assistantMsg.content += delta.content;
              tokens += 1;
            }
            renderChat();
          } catch {
            // ignore
          }
        }
      }
      const elapsed = Math.max(0.05, (performance.now() - t0) / 1000);
      $("#chat-metrics-line").textContent = `Completed in ${elapsed.toFixed(2)}s (~${tokens} chunks, ${(tokens / elapsed).toFixed(1)} chunks/s)`;
    } catch (err) {
      if (err.name === "AbortError") {
        $("#chat-metrics-line").textContent = "Aborted";
      } else {
        assistantMsg.content += `\n[Error: ${err.message}]`;
        renderChat();
        $("#chat-metrics-line").textContent = `Error: ${err.message}`;
      }
    } finally {
      state.chatAbort = null;
      $("#btn-chat-send").disabled = false;
      $("#btn-chat-abort").disabled = true;
    }
  }

  $("#btn-chat-send").addEventListener("click", sendChatPrompt);
  $("#btn-chat-abort").addEventListener("click", () => state.chatAbort?.abort());
  $("#btn-chat-clear").addEventListener("click", () => {
    state.chatHistory = [];
    renderChat();
  });

  // ------------------------------------------------------------------ Polling & Boot

  async function refreshSystem() {
    try {
      const data = await apiFetch("/setup-api/system");
      state.system = data.system;
      renderHardwareCards(state.system);
      renderTopPills(state.system, state.status);
    } catch {
      // ignore
    }
  }

  async function refreshStatus() {
    try {
      const data = await apiFetch("/setup-api/status");
      state.status = data;
      renderTopPills(state.system, state.status);
    } catch {
      // ignore
    }
  }

  async function refreshAll() {
    await Promise.all([refreshSystem(), refreshStatus(), refreshCatalog(false), refreshPresets(), refreshApiKey()]);
    await refreshHardwarePresets();
  }

  async function initAfterAuth() {
    connectEventsSSE();
    await refreshAll();
  }

  $("#btn-refresh-all").addEventListener("click", refreshAll);

  async function boot() {
    try {
      const auth = await apiFetch("/setup-api/auth/status");
      state.authRequired = auth.auth_required;
      state.authenticated = auth.authenticated;
      $("#btn-logout").hidden = !auth.auth_required;
      if (auth.auth_required && !auth.authenticated) {
        showAuthModal();
      } else {
        await initAfterAuth();
      }
    } catch {
      showAuthModal();
    }

    setInterval(() => {
      if (state.authenticated || !state.authRequired) {
        refreshStatus();
        refreshSystem();
        if ($("#tab-storage").classList.contains("active")) refreshJobs();
        if ($("#tab-monitor").classList.contains("active")) refreshMetrics();
      }
    }, 3500);
  }

  boot();
})();
