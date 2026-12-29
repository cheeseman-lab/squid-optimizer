/* Squid Optical Optimizer — Frontend Controller */
const state = {
  sbsAcqs: [],
  phenoAcqs: [],
  browserTarget: "sbs",
  browserCurrentPath: "/home/cephla/Documents/matteo_opt",
  browserEntries: [],
  sbsLastResult: null,
  sbsSelectedIdx: 0,
  phenoLastResult: null,
  phenoSelectedIdx: 0,
  squidStatus: null,
  liveJobId: null,
};

const KC_4X_SBS_DEFAULTS = [
  { enabled: true, name: "DAPI", file_tag: "DAPI", exposure_ms: 50, power_pct: 10, gain: 10 },
  { enabled: true, name: "MiSeq G", file_tag: "MiSeq_G", exposure_ms: 300, power_pct: 100, gain: 10 },
  { enabled: true, name: "MiSeq T", file_tag: "MiSeq_T", exposure_ms: 600, power_pct: 100, gain: 10 },
  { enabled: true, name: "MiSeq A", file_tag: "MiSeq_A", exposure_ms: 100, power_pct: 90, gain: 10 },
  { enabled: true, name: "MiSeq C", file_tag: "MiSeq_C", exposure_ms: 500, power_pct: 90, gain: 10 },
];

const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fmt(n, digits = 2) {
  return n === null || n === undefined || Number.isNaN(Number(n)) ? "—" : Number(n).toFixed(digits);
}

/* ==================== TABS ==================== */
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "live") refreshSquidStatus();
  });
});

/* ==================== SQUID STATUS ==================== */
async function refreshSquidStatus() {
  try {
    const r = await fetch("/api/squid/status");
    const st = await r.json();
    state.squidStatus = st;
    const dot = $("squid-dot");
    const txt = $("squid-pill-text");
    if (st.connected && st.python_exec_enabled) {
      dot.className = "dot online";
      txt.textContent = `Squid Online (${st.objective || "?"})`;
    } else if (st.connected) {
      dot.className = "dot warn";
      txt.textContent = `Squid Connected (Python Exec Off)`;
    } else {
      dot.className = "dot offline";
      txt.textContent = "Squid Offline";
    }
    $("st-conn").textContent = st.connected ? "Connected" : "Offline";
    $("st-pyexec").textContent = st.connected ? (st.python_exec_enabled ? "Enabled" : "Disabled") : "—";
    $("st-obj").textContent = st.objective || "—";
    $("st-pos").textContent = st.position
      ? `${fmt(st.position.x_mm, 2)}, ${fmt(st.position.y_mm, 2)}, ${fmt(st.position.z_mm, 3)}`
      : "—";
    $("live-pyexec-warn").classList.toggle("hidden", !(st.connected && !st.python_exec_enabled));
  } catch {
    $("squid-dot").className = "dot offline";
    $("squid-pill-text").textContent = "Server Offline";
  }
}
$("squid-pill").addEventListener("click", refreshSquidStatus);
$("btn-refresh-squid").addEventListener("click", refreshSquidStatus);

/* ==================== SELECTED CHIPS ==================== */
function renderSelected(kind) {
  const arr = kind === "sbs" ? state.sbsAcqs : state.phenoAcqs;
  const el = $(kind === "sbs" ? "sbs-selected-list" : "pheno-selected-list");
  if (!arr.length) {
    el.innerHTML = `<div class="empty-hint">No folders selected yet. Click <strong>+ Browse Folders</strong> to add test acquisitions.</div>`;
    return;
  }
  el.innerHTML = arr
    .map((p, i) => {
      const parts = p.split("/").filter(Boolean);
      const label = parts.slice(-2).join("/");
      return `<span class="chip" title="${esc(p)}"><span>${esc(label)}</span><button data-kind="${kind}" data-idx="${i}">✕</button></span>`;
    })
    .join("");
  el.querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      const target = b.dataset.kind === "sbs" ? state.sbsAcqs : state.phenoAcqs;
      target.splice(Number(b.dataset.idx), 1);
      renderSelected(b.dataset.kind);
    });
  });
}

function addAcq(kind, path) {
  const arr = kind === "sbs" ? state.sbsAcqs : state.phenoAcqs;
  if (!arr.includes(path)) arr.push(path);
  renderSelected(kind);
  updateBrowserCount();
}

$("btn-sbs-clear").addEventListener("click", () => { state.sbsAcqs = []; renderSelected("sbs"); });
$("btn-pheno-clear").addEventListener("click", () => { state.phenoAcqs = []; renderSelected("phenotype"); });

/* ==================== FOLDER BROWSER MODAL ==================== */
function updateBrowserCount() {
  const arr = state.browserTarget === "sbs" ? state.sbsAcqs : state.phenoAcqs;
  $("browser-selection-count").textContent = `${arr.length} folder${arr.length === 1 ? "" : "s"} selected`;
}

async function openBrowser(target) {
  state.browserTarget = target;
  $("browser-modal").classList.remove("hidden");
  updateBrowserCount();
  const startPath = target === "sbs" ? "/home/cephla/Documents/matteo_opt" : "/home/cephla/Documents";
  await loadBrowserPath(startPath);
}

async function loadBrowserPath(path) {
  const r = await fetch(`/api/browse?path=${encodeURIComponent(path)}`);
  const data = await r.json();
  state.browserCurrentPath = data.path;
  state.browserEntries = data.entries || [];
  $("browser-path-input").value = data.path;
  $("btn-browser-up").onclick = () => data.parent && loadBrowserPath(data.parent);

  $("browser-bookmarks").innerHTML = (data.bookmarks || [])
    .map((b) => `<button class="btn ghost small" data-p="${esc(b.path)}">${esc(b.label)}</button>`)
    .join("");
  $("browser-bookmarks").querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => loadBrowserPath(b.dataset.p));
  });

  const addHere = $("btn-browser-add-here");
  addHere.classList.toggle("hidden", !data.here_acq);
  addHere.onclick = () => addAcq(state.browserTarget, data.path);

  const matchingChildren = state.browserEntries.filter((e) => e.acq && (state.browserTarget === "sbs" ? e.acq.kind === "sbs" : true));
  const addAll = $("btn-browser-add-all");
  addAll.classList.toggle("hidden", matchingChildren.length < 2);
  addAll.onclick = () => matchingChildren.forEach((e) => addAcq(state.browserTarget, e.path));

  const selected = state.browserTarget === "sbs" ? state.sbsAcqs : state.phenoAcqs;
  const listEl = $("browser-list");
  if (!state.browserEntries.length) {
    listEl.innerHTML = `<div class="empty-hint" style="padding:14px;">No subdirectories here.</div>`;
    return;
  }
  listEl.innerHTML = state.browserEntries
    .map((e, i) => {
      const badge = e.acq
        ? `<span class="badge ${e.acq.kind === "sbs" ? "sbs" : "pheno"}">${e.acq.kind.toUpperCase()} · ${e.acq.n_fields} FOVs</span>`
        : "";
      const isAdded = selected.includes(e.path);
      const addBtn = e.acq
        ? `<button class="btn ${isAdded ? "ghost" : "secondary"} small" data-add="${i}">${isAdded ? "✓ Added" : "+ Add"}</button>`
        : "";
      return `<div class="browser-row">
        <div class="browser-name" data-open="${i}"><span>📁 ${esc(e.name)}</span>${badge}</div>
        ${addBtn}
      </div>`;
    })
    .join("");

  listEl.querySelectorAll("[data-open]").forEach((el) => {
    el.addEventListener("click", () => loadBrowserPath(state.browserEntries[Number(el.dataset.open)].path));
  });
  listEl.querySelectorAll("[data-add]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const e = state.browserEntries[Number(btn.dataset.add)];
      addAcq(state.browserTarget, e.path);
      btn.textContent = "✓ Added";
      btn.className = "btn ghost small";
    });
  });
}

$("btn-browse-sbs").addEventListener("click", () => openBrowser("sbs"));
$("btn-browse-pheno").addEventListener("click", () => openBrowser("phenotype"));
$("btn-close-browser").addEventListener("click", () => $("browser-modal").classList.add("hidden"));
$("btn-browser-done").addEventListener("click", () => $("browser-modal").classList.add("hidden"));
$("btn-browser-go").addEventListener("click", () => loadBrowserPath($("browser-path-input").value));

/* ==================== JOB POLLER ==================== */
async function pollJob(jobId, onProgress, onDone, onError) {
  while (true) {
    await new Promise((res) => setTimeout(res, 700));
    const r = await fetch(`/api/jobs/${jobId}`);
    const j = await r.json();
    onProgress(j);
    if (j.status === "done") return onDone(j.result);
    if (j.status === "error") return onError(j.error || "Unknown error");
  }
}

/* ==================== RUN SBS ==================== */
$("btn-run-sbs").addEventListener("click", async () => {
  if (!state.sbsAcqs.length) return alert("Select at least one SBS folder first.");
  const [nMin, nMax] = $("sbs-objective").value.split(",").map(Number);
  const fields = Number($("sbs-fields").value || 4);
  $("btn-run-sbs").disabled = true;
  $("sbs-progress").classList.remove("hidden");
  $("sbs-progress-fill").style.width = "12%";
  $("sbs-progress-text").textContent = "Launching SBS analysis...";
  try {
    const r = await fetch("/api/analyze/sbs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ acqs: state.sbsAcqs, fields, nuclei_area: [nMin, nMax] }),
    });
    const { job_id, error } = await r.json();
    if (error) throw new Error(error);
    await pollJob(
      job_id,
      (j) => {
        $("sbs-progress-fill").style.width = `${Math.max(12, j.pct || 20)}%`;
        $("sbs-progress-text").textContent = j.progress || "Scoring...";
      },
      (res) => {
        state.sbsLastResult = res;
        state.sbsSelectedIdx = 0;
        renderSbsResults();
      },
      (err) => alert("SBS analysis failed:\n" + err)
    );
  } catch (e) {
    alert(e.message);
  } finally {
    $("btn-run-sbs").disabled = false;
    $("sbs-progress").classList.add("hidden");
  }
});

function renderSbsResults() {
  const res = state.sbsLastResult;
  const wrap = $("sbs-results");
  if (!res || !res.acquisitions || !res.acquisitions.length) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  const acqs = res.acquisitions;
  const best = acqs[0];
  const sel = acqs[state.sbsSelectedIdx] || best;
  const bannerClass = best.saturated ? "bad" : best.min_eff_snr >= 12 ? "" : "warn";

  const rowsHtml = acqs
    .map(
      (a, idx) => `<tr class="clickable ${idx === state.sbsSelectedIdx ? "selected-row" : ""}" data-sbs-row="${idx}">
        <td><strong>${esc(a.name)}</strong>${idx === 0 ? ' <span class="badge good">Best</span>' : ""}</td>
        <td><strong>${fmt(a.min_eff_snr, 2)}</strong></td>
        <td>${fmt(a.eff_snr.G, 1)}</td>
        <td>${fmt(a.eff_snr.T, 1)}</td>
        <td>${fmt(a.eff_snr.A, 1)}</td>
        <td>${fmt(a.eff_snr.C, 1)}</td>
        <td><span class="badge ${a.min_eff_snr < 10 ? "warn" : "sbs"}">${esc(a.bottleneck)}</span></td>
        <td>${fmt(a.cond_W, 2)}</td>
        <td>${a.nuclei_med.toLocaleString()}</td>
        <td>${a.saturated ? '<span class="badge bad">Saturated</span>' : '<span class="badge good">Clean</span>'}</td>
      </tr>`
    )
    .join("");

  const maxBar = Math.max(20, ...Object.values(sel.eff_snr).map((v) => Number(v) || 0));
  const targetPct = Math.min(95, (12 / maxBar) * 100);
  const barsHtml = ["G", "T", "A", "C"]
    .map((b) => {
      const val = Number(sel.eff_snr[b]) || 0;
      const pct = Math.min(100, (val / maxBar) * 100);
      const isWeak = b === sel.bottleneck;
      const color = sel.sat[b] > 1e-3 ? "var(--bad)" : val >= 12 ? "var(--good)" : isWeak ? "var(--warn)" : "var(--accent)";
      return `<div class="bar-row">
        <div><strong>Base ${b}</strong></div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${pct}%;background:${color};"></div>
          <div class="bar-target" style="left:${targetPct}%;" title="Target eff_snr = 12"></div>
        </div>
        <div style="text-align:right;"><strong>${fmt(val, 1)}</strong> <span class="muted">(${fmt(sel.raw_snr[b], 1)})</span></div>
      </div>`;
    })
    .join("");

  wrap.innerHTML = `
    <div class="banner ${bannerClass}">
      <div>
        <h3>Top Setting: ${esc(best.name)} — min_eff_snr = ${fmt(best.min_eff_snr, 2)} ${best.saturated ? "(SATURATED)" : ""}</h3>
        <p class="muted">Bottleneck base: <strong>${esc(best.bottleneck)}</strong> · Crosstalk cond(W) = ${fmt(best.cond_W, 2)} · ${best.fields} FOVs scored</p>
      </div>
      <span class="badge ${best.saturated ? "bad" : best.min_eff_snr >= 12 ? "good" : "warn"}">
        ${best.saturated ? "Clipped" : best.min_eff_snr >= 12 ? "Ready for Multi-Cycle" : "Needs Boost"}
      </span>
    </div>

    <div class="card">
      <div class="card-head"><h3>Acquisition Ranking (click a row to inspect)</h3></div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Acquisition</th><th>min_eff_snr</th><th>eff G</th><th>eff T</th><th>eff A</th><th>eff C</th>
              <th>Bottleneck</th><th>cond(W)</th><th>Nuclei/FOV</th><th>Status</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h3>Inspecting: ${esc(sel.name)}</h3>
          <p class="muted">${esc(sel.path)}</p>
        </div>
      </div>
      <div class="detail-grid">
        <div>
          <h4 style="margin:0 0 10px;">Post-Unmixing Effective SNR <span class="muted">(raw SNR in parens · dashed line = 12)</span></h4>
          <div class="bar-list">${barsHtml}</div>
        </div>
        <div>
          <h4 style="margin:0 0 10px;">Exposure &amp; Optical Advice</h4>
          <ul class="advice-list">${(sel.advice || []).map((t) => `<li>${esc(t)}</li>`).join("")}</ul>
        </div>
      </div>
      ${sel.preview ? `<img class="preview-img" src="${sel.preview}" alt="SBS preview" />` : ""}
    </div>
  `;

  wrap.querySelectorAll("[data-sbs-row]").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.sbsSelectedIdx = Number(tr.dataset.sbsRow);
      renderSbsResults();
    });
  });
}

/* ==================== RUN PHENOTYPE ==================== */
$("btn-run-pheno").addEventListener("click", async () => {
  if (!state.phenoAcqs.length) return alert("Select at least one Phenotype folder first.");
  const [nMin, nMax] = $("pheno-objective").value.split(",").map(Number);
  const fields = Number($("pheno-fields").value || 4);
  const dapi_channel = $("pheno-dapi").value.trim() || "DAPI";
  const cyto_channel = $("pheno-cyto").value.trim() || null;
  $("btn-run-pheno").disabled = true;
  $("pheno-progress").classList.remove("hidden");
  $("pheno-progress-fill").style.width = "12%";
  $("pheno-progress-text").textContent = "Launching brieflow Phenotype segmentation...";
  try {
    const r = await fetch("/api/analyze/phenotype", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        acqs: state.phenoAcqs,
        fields,
        nuclei_area: [nMin, nMax],
        dapi_channel,
        cyto_channel,
      }),
    });
    const { job_id, error } = await r.json();
    if (error) throw new Error(error);
    await pollJob(
      job_id,
      (j) => {
        $("pheno-progress-fill").style.width = `${Math.max(12, j.pct || 20)}%`;
        $("pheno-progress-text").textContent = j.progress || "Segmenting...";
      },
      (res) => {
        state.phenoLastResult = res;
        state.phenoSelectedIdx = 0;
        renderPhenoResults();
      },
      (err) => alert("Phenotype analysis failed:\n" + err)
    );
  } catch (e) {
    alert(e.message);
  } finally {
    $("btn-run-pheno").disabled = false;
    $("pheno-progress").classList.add("hidden");
  }
});

function renderPhenoResults() {
  const res = state.phenoLastResult;
  const wrap = $("pheno-results");
  if (!res || !res.acquisitions || !res.acquisitions.length) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  const acqs = res.acquisitions;
  const best = acqs[0];
  const sel = acqs[state.phenoSelectedIdx] || best;
  const bannerClass = best.saturated ? "bad" : best.min_snr >= 8 && !best.seg_warnings.length ? "" : "warn";

  const rowsHtml = acqs
    .map(
      (a, idx) => `<tr class="clickable ${idx === state.phenoSelectedIdx ? "selected-row" : ""}" data-ph-row="${idx}">
        <td><strong>${esc(a.name)}</strong>${idx === 0 ? ' <span class="badge good">Best</span>' : ""}</td>
        <td><strong>${fmt(a.min_snr, 2)}</strong></td>
        <td>${a.nuclei_med.toLocaleString()}</td>
        <td>${a.cells_med.toLocaleString()}</td>
        <td>${fmt(a.nuclei_area_med, 0)} px</td>
        <td>${fmt(a.focus, 4)}</td>
        <td>${a.seg_warnings.length ? `<span class="badge warn">${a.seg_warnings.length} warn</span>` : '<span class="badge good">Pass</span>'}</td>
        <td>${a.saturated ? '<span class="badge bad">Saturated</span>' : '<span class="badge good">Clean</span>'}</td>
      </tr>`
    )
    .join("");

  const maxBar = Math.max(16, ...sel.channels.map((c) => Number(sel.snr[c]) || 0));
  const targetPct = Math.min(95, (8 / maxBar) * 100);
  const barsHtml = sel.channels
    .map((c) => {
      const val = Number(sel.snr[c]) || 0;
      const dyn = Number(sel.dyn[c]) || 0;
      const pct = Math.min(100, (val / maxBar) * 100);
      const color = sel.sat[c] > 1e-3 ? "var(--bad)" : val >= 8 ? "var(--good)" : "var(--warn)";
      return `<div class="bar-row">
        <div title="${esc(c)}" style="overflow:hidden;text-overflow:ellipsis;"><strong>${esc(c)}</strong></div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${pct}%;background:${color};"></div>
          <div class="bar-target" style="left:${targetPct}%;" title="Target compartment SNR = 8"></div>
        </div>
        <div style="text-align:right;"><strong>${fmt(val, 1)}</strong> <span class="muted">(${Math.round(dyn * 100)}%)</span></div>
      </div>`;
    })
    .join("");

  wrap.innerHTML = `
    <div class="banner ${bannerClass}">
      <div>
        <h3>Top Phenotype Setting: ${esc(best.name)} — min compartment SNR = ${fmt(best.min_snr, 2)}</h3>
        <p class="muted">${best.nuclei_med.toLocaleString()} nuclei · ${best.cells_med.toLocaleString()} cells · Cyto channel: ${esc(best.cyto_channel || "none")}</p>
      </div>
      <span class="badge ${best.saturated ? "bad" : best.min_snr >= 8 ? "good" : "warn"}">
        ${best.saturated ? "Clipped" : best.min_snr >= 8 ? "QC Pass" : "Tune Exposure"}
      </span>
    </div>

    <div class="card">
      <div class="card-head"><h3>Phenotype Comparison (click a row to inspect)</h3></div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Acquisition</th><th>min SNR</th><th>Nuclei</th><th>Cells</th><th>Med Nuc Area</th><th>Focus</th><th>Segmentation</th><th>Saturation</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h3>Inspecting: ${esc(sel.name)}</h3>
          <p class="muted">Cyan = brieflow nuclei mask · Amber = brieflow cell mask · Red = saturated pixels</p>
        </div>
      </div>
      <div class="detail-grid">
        <div>
          <h4 style="margin:0 0 10px;">Compartment SNR <span class="muted">(% sensor dynamic range in parens · dashed = 8)</span></h4>
          <div class="bar-list">${barsHtml}</div>
        </div>
        <div>
          <h4 style="margin:0 0 10px;">Segmentation &amp; Exposure Advice</h4>
          <ul class="advice-list">${(sel.advice || []).map((t) => `<li>${esc(t)}</li>`).join("")}</ul>
        </div>
      </div>
      ${sel.preview ? `<img class="preview-img" src="${sel.preview}" alt="Phenotype preview" />` : ""}
    </div>
  `;

  wrap.querySelectorAll("[data-ph-row]").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.phenoSelectedIdx = Number(tr.dataset.phRow);
      renderPhenoResults();
    });
  });
}

/* ==================== LIVE SQUID CHANNEL TABLE ==================== */
function renderLiveChannelTable(specs) {
  const tb = $("live-channels-body");
  tb.innerHTML = specs
    .map(
      (s, i) => `<tr>
        <td><input type="checkbox" data-col="enabled" data-i="${i}" ${s.enabled !== false ? "checked" : ""} /></td>
        <td><input class="wide-input" type="text" data-col="name" data-i="${i}" value="${esc(s.name)}" /></td>
        <td><input class="wide-input" type="text" data-col="file_tag" data-i="${i}" value="${esc(s.file_tag)}" /></td>
        <td><input type="number" data-col="exposure_ms" data-i="${i}" value="${s.exposure_ms ?? 150}" step="10" min="5" max="2000" /></td>
        <td><input type="number" data-col="power_pct" data-i="${i}" value="${s.power_pct ?? 90}" step="5" min="1" max="100" /></td>
        <td><input type="number" data-col="gain" data-i="${i}" value="${s.gain ?? 10}" step="1" min="0" max="40" /></td>
      </tr>`
    )
    .join("");
}

function readLiveChannelTable() {
  const rows = [];
  $("live-channels-body").querySelectorAll("tr").forEach((tr) => {
    const enabled = tr.querySelector('[data-col="enabled"]').checked;
    if (!enabled) return;
    rows.push({
      name: tr.querySelector('[data-col="name"]').value.trim(),
      file_tag: tr.querySelector('[data-col="file_tag"]').value.trim(),
      exposure_ms: Number(tr.querySelector('[data-col="exposure_ms"]').value),
      power_pct: Number(tr.querySelector('[data-col="power_pct"]').value),
      gain: Number(tr.querySelector('[data-col="gain"]').value),
    });
  });
  return rows;
}

$("btn-load-kc-defaults").addEventListener("click", () => renderLiveChannelTable(KC_4X_SBS_DEFAULTS));
$("btn-load-squid-ch").addEventListener("click", async () => {
  await refreshSquidStatus();
  const chs = state.squidStatus?.channels || [];
  if (!chs.length) return alert("No channels received from live Squid. Is Squid GUI running?");
  renderLiveChannelTable(
    chs.map((c) => ({
      enabled: true,
      name: c.name,
      file_tag: c.name.replace(/\s+/g, "_"),
      exposure_ms: c.exposure_ms ?? 150,
      power_pct: c.power_pct ?? 80,
      gain: c.gain ?? 10,
    }))
  );
});

$("live-mode").addEventListener("change", () => {
  const isSbs = $("live-mode").value === "sbs";
  $("live-target").value = isSbs ? "12" : "8";
  $("live-objective").value = isSbs ? "20,700" : "150,4000";
});

$("btn-start-live").addEventListener("click", async () => {
  const specs = readLiveChannelTable();
  if (!specs.length) return alert("Enable at least one channel in the table.");
  const [nMin, nMax] = $("live-objective").value.split(",").map(Number);
  $("btn-start-live").disabled = true;
  $("btn-stop-live").classList.remove("hidden");
  $("live-run-card").classList.remove("hidden");
  $("live-run-badge").className = "badge sbs";
  $("live-run-badge").textContent = "Running";
  $("live-log").textContent = "Starting live optimization loop...\n";
  $("live-iterations-out").innerHTML = "";

  try {
    const r = await fetch("/api/squid/live-optimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: $("live-mode").value,
        channel_specs: specs,
        n_fovs: Number($("live-fovs").value || 4),
        step_mm: Number($("live-step").value || 3.5),
        max_iters: Number($("live-iters").value || 3),
        target_snr: Number($("live-target").value || 12),
        nuclei_area: [nMin, nMax],
      }),
    });
    const { job_id, error } = await r.json();
    if (error) throw new Error(error);
    state.liveJobId = job_id;
    await pollJob(
      job_id,
      (j) => {
        if (j.live?.logs) {
          $("live-log").textContent = j.live.logs.join("\n");
          $("live-log").scrollTop = $("live-log").scrollHeight;
        }
        if (j.live?.iterations?.length) renderLiveIterations(j.live.iterations, j.live.best);
      },
      (res) => {
        $("live-run-badge").className = "badge good";
        $("live-run-badge").textContent = "Finished";
        if (res.logs) $("live-log").textContent = res.logs.join("\n");
        renderLiveIterations(res.iterations || [], res.best);
      },
      (err) => {
        $("live-run-badge").className = "badge bad";
        $("live-run-badge").textContent = "Error";
        $("live-log").textContent += `\nERROR: ${err}`;
      }
    );
  } catch (e) {
    $("live-run-badge").className = "badge bad";
    $("live-run-badge").textContent = "Error";
    $("live-log").textContent += `\nERROR: ${e.message}`;
  } finally {
    state.liveJobId = null;
    $("btn-start-live").disabled = false;
    $("btn-stop-live").classList.add("hidden");
  }
});

$("btn-stop-live").addEventListener("click", async () => {
  if (state.liveJobId) {
    await fetch(`/api/squid/stop/${state.liveJobId}`, { method: "POST" });
    $("live-run-badge").className = "badge warn";
    $("live-run-badge").textContent = "Stopping...";
  }
});

function renderLiveIterations(iters, best) {
  const out = $("live-iterations-out");
  if (!iters.length) return;
  const rows = iters
    .map((it) => {
      const settings = it.specs.map((s) => `${s.file_tag}: ${s.exposure_ms}ms/${s.power_pct}%`).join(" · ");
      const isBest = best && best.iter === it.iter;
      return `<tr>
        <td><strong>Iter ${it.iter}</strong>${isBest ? ' <span class="badge good">Best</span>' : ""}</td>
        <td><strong>${fmt(it.score, 2)}</strong></td>
        <td>${it.saturated ? '<span class="badge bad">Saturated</span>' : '<span class="badge good">Clean</span>'}</td>
        <td style="font-size:12px;">${esc(settings)}</td>
      </tr>`;
    })
    .join("");
  const bestRec = best
    ? `<div class="callout" style="margin-top:12px;">
        <strong>Recommended Settings (Iter ${best.iter}, score ${fmt(best.score, 2)}):</strong><br/>
        ${best.specs.map((s) => `<code>${esc(s.name)}: ${s.exposure_ms} ms, ${s.power_pct}% power, gain ${s.gain}</code>`).join(" &nbsp; ")}
      </div>`
    : "";
  out.innerHTML = `
    <div class="table-wrap" style="margin-top:12px;">
      <table class="data-table">
        <thead><tr><th>Iteration</th><th>Score</th><th>Status</th><th>Settings Tested</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    ${bestRec}
  `;
}

/* ==================== INIT ==================== */
renderSelected("sbs");
renderSelected("phenotype");
renderLiveChannelTable(KC_4X_SBS_DEFAULTS);
refreshSquidStatus();
