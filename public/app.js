/* TRUTHGUARD AI — Frontend Controller */

let HEALTH = null;

function outcomeBadge(outcome) {
  const low = (outcome || "").toLowerCase();
  let cls = "badge-inconclusive";
  if (low.includes("manipulated")) cls = "badge-manipulated";
  else if (low.includes("no strong")) cls = "badge-authentic";
  return `<span class="badge ${cls}">${outcome}</span>`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function switchPage(pageId) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.page === pageId));
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${pageId}`));
  if (pageId === "dashboard") loadDashboard();
  if (pageId === "history") loadHistory();
  if (pageId === "reports") loadReports();
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchPage(btn.dataset.page));
});

async function loadHealth() {
  const res = await fetch("/api/health");
  HEALTH = await res.json();

  document.getElementById("runtime-badge").textContent =
    `v${HEALTH.version} • ${HEALTH.is_vercel ? "Vercel Serverless" : "Local Mode"} (${HEALTH.device})`;
  document.getElementById("hw-device").textContent = HEALTH.device.toUpperCase();
  document.getElementById("hw-notes").textContent = `PyTorch: ${HEALTH.torch_version} — ${HEALTH.notes}`;
  document.getElementById("about-disclaimer").textContent = HEALTH.disclaimer;

  const limitHtml = (kind, maxMb) =>
    `<b>Security &amp; Upload Limit:</b> Max ${maxMb} MB (${kind}). ` +
    (HEALTH.is_vercel
      ? "Running on Vercel Serverless: history is stored in ephemeral /tmp and HF_TOKEN is used for remote AI inference when configured."
      : "Running locally with SHA-256 traceability and ephemeral temp cleanup.");

  document.getElementById("audio-limit-note").innerHTML = limitHtml("audio", HEALTH.max_audio_mb);
  document.getElementById("video-limit-note").innerHTML = limitHtml("video", HEALTH.max_video_mb);
  document.getElementById("av-limit-note").innerHTML = limitHtml("audio-video", HEALTH.max_video_mb);

  const fillModels = (selId, catalog) => {
    const sel = document.getElementById(selId);
    sel.innerHTML = "";
    Object.entries(catalog).forEach(([id, meta]) => {
      const opt = document.createElement("option");
      opt.value = id;
      opt.textContent = `${meta.display_name} [${meta.license}]`;
      sel.appendChild(opt);
    });
  };
  fillModels("audio-model-select", HEALTH.audio_models);
  fillModels("av-audio-model", HEALTH.audio_models);
  fillModels("video-model-select", HEALTH.video_models);
  fillModels("av-video-model", HEALTH.video_models);
}

async function loadDashboard() {
  const res = await fetch("/api/dashboard");
  const data = await res.json();
  const s = data.stats;
  document.getElementById("kpi-total").textContent = s.total_files;
  document.getElementById("kpi-audio").textContent = s.audio_files;
  document.getElementById("kpi-video").textContent = s.video_files;
  document.getElementById("kpi-manip").textContent = s.potential_manipulations;
  document.getElementById("kpi-inconc").textContent = s.inconclusive_count;

  const box = document.getElementById("recent-activity");
  if (!data.recent.length) {
    box.className = "card muted";
    box.textContent = "No analyses recorded yet. All counters start at zero with no fabricated metrics.";
    return;
  }
  box.className = "";
  box.innerHTML = data.recent
    .map(
      (r) => `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
          <div><b>${escapeHtml(r.file_name)}</b> <span class="muted">[${r.file_type.toUpperCase()}] • ${r.analysis_id} • ${r.timestamp_utc}</span></div>
          <div>${outcomeBadge(r.result_category)}</div>
        </div>
        <div style="margin-top:0.4rem;font-size:0.88rem;color:#cbd5e1;">${escapeHtml(r.summary)}</div>
      </div>`
    )
    .join("");
}

function renderFusionHtml(fusion, aid) {
  const conflictHtml =
    fusion.conflict_detected && fusion.conflict_summary
      ? `<div class="notice-warn"><b>Cross-Modal Conflict:</b> ${escapeHtml(fusion.conflict_summary)}</div>`
      : "";
  return `
    <div class="card">
      <div class="kpi-label">Multimodal Evidence Assessment</div>
      <div style="margin:0.4rem 0 0.6rem 0;">${outcomeBadge(fusion.outcome)}</div>
      <p style="margin:0.3rem 0;line-height:1.5;">${escapeHtml(fusion.explanation)}</p>
      <div class="muted" style="font-size:0.84rem;margin-top:0.5rem;">
        Internal Evidence Index: <b>${fusion.evidence_index ?? "N/A"}</b> |
        Uncertainty: <b>${fusion.uncertainty_level}</b> |
        Conflict: <b>${fusion.conflict_detected ? "Detected" : "None"}</b>
      </div>
      ${conflictHtml}
      <div style="margin-top:0.8rem;">
        <a class="btn-primary" href="/api/report/${encodeURIComponent(aid)}" target="_blank">Download Forensic PDF Report</a>
      </div>
    </div>`;
}

function plotDarkLayout(title, xTitle, yTitle) {
  return {
    title: { text: title, font: { color: "#f1f5f9", size: 14 } },
    paper_bgcolor: "#151e2e",
    plot_bgcolor: "#0f172a",
    font: { color: "#e2e8f0", size: 11 },
    margin: { l: 50, r: 20, t: 45, b: 42 },
    xaxis: { title: xTitle, gridcolor: "#24324a" },
    yaxis: { title: yTitle, gridcolor: "#24324a" },
  };
}

document.getElementById("form-audio").addEventListener("submit", async (e) => {
  e.preventDefault();
  const statusEl = document.getElementById("audio-status");
  const outEl = document.getElementById("audio-results");
  statusEl.textContent = "Validating and analyzing audio...";
  outEl.classList.add("hidden");

  try {
    const fd = new FormData(e.target);
    if (!e.target.run_ai_model.checked) fd.set("run_ai_model", "false");
    const res = await fetch("/api/analyze/audio", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Audio analysis failed.");

    statusEl.textContent = "";
    const a = data.audio;
    const ac = a.acoustic_summary || {};
    outEl.innerHTML = `
      ${renderFusionHtml(data.fusion, data.analysis_id)}
      <div class="hash-box"><b>ID:</b> ${data.analysis_id} | <b>Status:</b> ${a.status} | <b>Duration:</b> ${a.duration_sec}s | <b>Device:</b> ${a.device_used} | <b>SHA-256:</b> ${a.sha256}</div>
      <div class="two-col">
        <div class="card">
          <h3>AI Speech Detector</h3>
          <p><b>Model:</b> <code>${escapeHtml(a.model_id)}</code> (${escapeHtml(a.model_license)})</p>
          <p><b>Raw Mean Synthetic Score:</b> ${a.mean_fake_prob !== null ? (a.mean_fake_prob * 100).toFixed(1) + "%" : "Unavailable (Fallback mode)"}</p>
          <p><b>Prediction:</b> ${escapeHtml(a.model_prediction || "N/A")}</p>
        </div>
        <div class="card">
          <h3>Acoustic Descriptors</h3>
          <ul class="clean-list">
            <li>Spectral Centroid: ${ac.spectral_centroid_mean ?? "N/A"} Hz</li>
            <li>Spectral Flatness: ${ac.spectral_flatness_mean ?? "N/A"}</li>
            <li>Zero-Crossing Rate: ${ac.zcr_mean ?? "N/A"}</li>
            <li>Pitch (F0): ${ac.f0_mean_hz ?? "N/A"} Hz (std ${ac.f0_std_hz ?? "N/A"})</li>
          </ul>
        </div>
      </div>
      <div class="card">
        <h3>Indicators</h3>
        <ul class="clean-list">${(a.detected_indicators || []).map((i) => `<li>${escapeHtml(i)}</li>`).join("") || "<li>None</li>"}</ul>
      </div>
      <div class="card"><div id="plot-audio-wave" class="chart-box"></div></div>
      <div class="card"><div id="plot-audio-spec" class="chart-box"></div></div>
      <div class="card"><h3>Limitations</h3><ul class="clean-list">${(a.limitations || []).map((l) => `<li>${escapeHtml(l)}</li>`).join("")}</ul></div>
    `;
    outEl.classList.remove("hidden");

    if (data.charts && data.charts.waveform_t) {
      Plotly.newPlot("plot-audio-wave", [{ x: data.charts.waveform_t, y: data.charts.waveform_amp, type: "scatter", mode: "lines", line: { color: "#10b981", width: 1.2 }, name: "Amplitude" }], plotDarkLayout("Audio Waveform", "Time (s)", "Amplitude"), { responsive: true });
      Plotly.newPlot("plot-audio-spec", [{ z: data.charts.mel_db, x: data.charts.mel_times, y: data.charts.mel_freqs, type: "heatmap", colorscale: "Viridis" }], plotDarkLayout("Log-Mel Spectrogram", "Time (s)", "Hz"), { responsive: true });
    }
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
});

document.getElementById("form-video").addEventListener("submit", async (e) => {
  e.preventDefault();
  const statusEl = document.getElementById("video-status");
  const outEl = document.getElementById("video-results");
  statusEl.textContent = "Sampling video frames and detecting faces...";
  outEl.classList.add("hidden");

  try {
    const fd = new FormData(e.target);
    if (!e.target.run_ai_model.checked) fd.set("run_ai_model", "false");
    const res = await fetch("/api/analyze/video", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Video analysis failed.");

    statusEl.textContent = "";
    const v = data.video;
    const suspFrames = (v.frame_results || []).filter((f) => f.is_suspicious && f.annotated_thumbnail_b64);
    outEl.innerHTML = `
      ${renderFusionHtml(data.fusion, data.analysis_id)}
      <div class="hash-box"><b>ID:</b> ${data.analysis_id} | <b>Frames Analysed:</b> ${v.frames_analysed} | <b>Frames w/ Faces:</b> ${v.frames_with_faces} | <b>Backend:</b> ${v.face_detector_backend} | <b>SHA-256:</b> ${v.sha256}</div>
      <div class="card"><h3>Detected Indicators</h3><ul class="clean-list">${(v.detected_indicators || []).map((i) => `<li>${escapeHtml(i)}</li>`).join("") || "<li>None</li>"}</ul></div>
      <div class="card"><div id="plot-video-timeline" class="chart-box"></div></div>
      ${suspFrames.length ? `<div class="card"><h3>Suspicious Frame Snapshots</h3><div class="thumb-grid">${suspFrames.slice(0, 6).map((f) => `<div class="thumb-card"><img src="data:image/jpeg;base64,${f.annotated_thumbnail_b64}" /><div class="kpi-sub">t=${f.timestamp_sec}s (score=${(f.max_fake_prob * 100).toFixed(0)}%)</div></div>`).join("")}</div></div>` : ""}
      <div class="card"><h3>Limitations</h3><ul class="clean-list">${(v.limitations || []).map((l) => `<li>${escapeHtml(l)}</li>`).join("")}</ul></div>
    `;
    outEl.classList.remove("hidden");

    const ts = (v.frame_results || []).map((f) => f.timestamp_sec);
    const scores = (v.frame_results || []).map((f) => f.max_fake_prob);
    Plotly.newPlot("plot-video-timeline", [{ x: ts, y: scores, type: "scatter", mode: "lines+markers", line: { color: "#38bdf8" }, name: "Max Face Score" }], plotDarkLayout("Frame-Level Face Deepfake Timeline", "Timestamp (s)", "Score"), { responsive: true });
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
});

document.getElementById("form-av").addEventListener("submit", async (e) => {
  e.preventDefault();
  const statusEl = document.getElementById("av-status");
  const outEl = document.getElementById("av-results");
  statusEl.textContent = "Running multimodal audio, video, and experimental lip-sync analysis...";
  outEl.classList.add("hidden");

  try {
    const fd = new FormData(e.target);
    if (!e.target.run_ai_model.checked) fd.set("run_ai_model", "false");
    const res = await fetch("/api/analyze/audiovideo", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Multimodal analysis failed.");

    statusEl.textContent = "";
    const ls = data.lipsync;
    outEl.innerHTML = `
      ${renderFusionHtml(data.fusion, data.analysis_id)}
      <div class="notice-warn"><b>Experimental Lip-Sync Notice:</b> ${escapeHtml(ls.sync_status_label)} — ${escapeHtml(ls.confidence_note)}</div>
      <div class="card"><div id="plot-av-sync" class="chart-box"></div></div>
      <div class="card"><div id="plot-av-video" class="chart-box"></div></div>
    `;
    outEl.classList.remove("hidden");

    if (ls.timeline_timestamps_sec && ls.timeline_timestamps_sec.length) {
      Plotly.newPlot("plot-av-sync", [
        { x: ls.timeline_timestamps_sec, y: ls.audio_envelope_norm, mode: "lines", name: "Speech Envelope", line: { color: "#38bdf8" } },
        { x: ls.timeline_timestamps_sec, y: ls.mouth_activity_norm, mode: "lines", name: "Mouth Activity", line: { color: "#10b981" } },
      ], plotDarkLayout("Experimental Audio-Video Synchronization Timeline", "Timestamp (s)", "Normalized Activity"), { responsive: true });
    }
    const v = data.video;
    Plotly.newPlot("plot-av-video", [{ x: (v.frame_results || []).map((f) => f.timestamp_sec), y: (v.frame_results || []).map((f) => f.max_fake_prob), mode: "lines+markers", name: "Max Face Score", line: { color: "#38bdf8" } }], plotDarkLayout("Video Frame Deepfake Timeline", "Timestamp (s)", "Score"), { responsive: true });
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
});

async function loadHistory() {
  const fType = document.getElementById("hist-filter-type").value;
  const fRes = document.getElementById("hist-filter-result").value;
  const params = new URLSearchParams({ file_type: fType, result_category: fRes });
  const res = await fetch(`/api/history?${params}`);
  const data = await res.json();
  const list = document.getElementById("history-list");

  if (!data.records.length) {
    list.innerHTML = `<div class="card muted">No matching analysis records found.</div>`;
    return;
  }
  list.innerHTML = data.records
    .map(
      (r) => `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
          <div><b>${escapeHtml(r.file_name)}</b> <span class="muted">[${r.file_type.toUpperCase()}] • ${r.analysis_id} • ${r.timestamp_utc}</span></div>
          <div>${outcomeBadge(r.result_category)}</div>
        </div>
        <p style="font-size:0.86rem;color:#cbd5e1;margin:0.45rem 0;">${escapeHtml(r.summary)}</p>
        <div class="muted" style="font-size:0.78rem;margin-bottom:0.5rem;">SHA-256: <code>${r.sha256}</code></div>
        <div style="display:flex;gap:0.6rem;">
          <a class="btn-secondary" href="/api/report/${encodeURIComponent(r.analysis_id)}" target="_blank">Download PDF</a>
          <button class="btn-danger" onclick="deleteHistory('${r.analysis_id}')">Delete</button>
        </div>
      </div>`
    )
    .join("");
}

window.deleteHistory = async function (aid) {
  await fetch(`/api/history/${encodeURIComponent(aid)}`, { method: "DELETE" });
  loadHistory();
  loadDashboard();
};

async function loadReports() {
  const res = await fetch("/api/history?limit=50");
  const data = await res.json();
  const box = document.getElementById("reports-list");
  if (!data.records.length) {
    box.textContent = "No completed analyses found yet. Run an analysis first to generate a PDF report.";
    return;
  }
  box.innerHTML = data.records
    .map(
      (r) => `
      <div style="display:flex;justify-content:space-between;align-items:center;padding:0.55rem 0;border-bottom:1px solid #24324a;">
        <div><b>${escapeHtml(r.analysis_id)}</b> — ${escapeHtml(r.file_name)} (${escapeHtml(r.result_category)})</div>
        <a class="btn-primary" href="/api/report/${encodeURIComponent(r.analysis_id)}" target="_blank">Download PDF</a>
      </div>`
    )
    .join("");
}

document.getElementById("btn-refresh-history").addEventListener("click", loadHistory);
document.getElementById("hist-filter-type").addEventListener("change", loadHistory);
document.getElementById("hist-filter-result").addEventListener("change", loadHistory);

(async function init() {
  await loadHealth();
  await loadDashboard();
})();
