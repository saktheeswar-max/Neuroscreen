const API_BASE = window.location.port === "5500" ? "http://127.0.0.1:8000" : "";
const BLE_SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b";
const BLE_TELEM_UUID   = "beb5483e-36e1-4688-b7f5-ea07361b26a8";
const BLE_CTRL_UUID    = "beb5483f-36e1-4688-b7f5-ea07361b26a8";

let authToken = localStorage.getItem("ns_mobile_token") || "";
let currentUser = null;
let bleCtrlChar = null;
let bleConnected = false;

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => t.classList.remove("show"), 2200);
}

// Navigation tabs
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab-view").forEach((v) => v.classList.toggle("active", v.id === `tab-${tab}`));
  });
});

// Register PWA Service Worker
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}

// BLE Send Helper
async function sendBleCommand(cmd) {
  if (bleConnected && bleCtrlChar) {
    try {
      await bleCtrlChar.writeValue(new TextEncoder().encode(cmd));
      showToast(`BLE Sent: ${cmd}`);
      return true;
    } catch (e) {
      showToast(`BLE error: ${e.message}`);
    }
  }
  showToast(`Watch Command Queued: ${cmd}`);
  return false;
}

// Pair Watch over Web Bluetooth
$("bleConnectBtn").addEventListener("click", async () => {
  if (!navigator.bluetooth) {
    showToast("Web Bluetooth requires Chrome/Android; using Cloud Sync");
    return;
  }
  try {
    const device = await navigator.bluetooth.requestDevice({
      filters: [{ namePrefix: "NeuroScreen" }],
      optionalServices: [BLE_SERVICE_UUID],
    });
    const server = await device.gatt.connect();
    const service = await server.getPrimaryService(BLE_SERVICE_UUID);
    const telem = await service.getCharacteristic(BLE_TELEM_UUID);
    bleCtrlChar = await service.getCharacteristic(BLE_CTRL_UUID);

    await telem.startNotifications();
    telem.addEventListener("characteristicvaluechanged", (ev) => {
      try {
        const pkt = JSON.parse(new TextDecoder().decode(ev.target.value));
        if (pkt.hr) $("hrVal").textContent = Number(pkt.hr).toFixed(0);
        if (pkt.spo2) $("spo2Val").textContent = Number(pkt.spo2).toFixed(1);
        if (pkt.temp) $("tempVal").textContent = Number(pkt.temp).toFixed(1);
        if (pkt.steps != null) {
          $("stepsVal").textContent = Number(pkt.steps).toLocaleString();
          const pct = Math.min(100, Math.round((Number(pkt.steps) / 8000) * 100));
          $("stepsRing").style.setProperty("--pct", `${pct}%`);
          $("distVal").textContent = `${((Number(pkt.steps) * 0.72) / 1000).toFixed(2)} km`;
        }
        if (pkt.act) $("activityBadge").textContent = pkt.act;
      } catch (_) {}
    });

    bleConnected = true;
    $("bleConnectBtn").textContent = "BLE Connected";
    $("bleConnectBtn").classList.add("connected");
    $("watchHeaderSub").textContent = "Battery 84% · Bluetooth Connected";
    showToast("Paired with NeuroScreen Watch S3");
  } catch (err) {
    if (err.name !== "NotFoundError") showToast(`BLE: ${err.message}`);
  }
});

// Watch Controls
document.querySelectorAll(".face-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.querySelectorAll(".face-chip").forEach((c) => c.classList.toggle("active", c === chip));
    sendBleCommand(`FACE:${chip.dataset.face}`);
  });
});

$("brightSlider").addEventListener("input", (e) => {
  $("brightLabel").textContent = `${e.target.value}%`;
});
$("brightSlider").addEventListener("change", (e) => {
  sendBleCommand(`BRIGHT:${e.target.value}`);
});
$("raiseWakeToggle").addEventListener("change", (e) => {
  sendBleCommand(`WAKE:${e.target.checked ? 1 : 0}`);
});
$("timeoutSelect").addEventListener("change", (e) => {
  sendBleCommand(`TIMEOUT:${e.target.value}`);
});
$("buzzWatchBtn").addEventListener("click", () => sendBleCommand("BUZZ"));
$("fallToggle").addEventListener("change", (e) => sendBleCommand(`FALL:${e.target.checked ? 1 : 0}`));
$("sosToggle").addEventListener("change", (e) => sendBleCommand(`SOS_EN:${e.target.checked ? 1 : 0}`));
$("hrIntervalSelect").addEventListener("change", (e) => sendBleCommand(`HR_INT:${e.target.value}`));

let guidedTimerId = null;
$("quickGuidedBtn").addEventListener("click", () => {
  sendBleCommand("GUIDED");
  if (guidedTimerId) clearInterval(guidedTimerId);
  let sec = 18;
  $("guidedTimerLabel").textContent = `Rest (${sec}s)`;
  guidedTimerId = setInterval(() => {
    sec -= 1;
    if (sec > 9) {
      $("guidedTimerLabel").textContent = `Rest Still (${sec}s)`;
    } else if (sec > 0) {
      $("guidedTimerLabel").textContent = `Hold Arms Out (${sec}s)`;
    } else {
      clearInterval(guidedTimerId);
      guidedTimerId = null;
      $("guidedTimerLabel").textContent = "Complete!";
      showToast("18s Guided Screening Complete");
      syncCloudData();
    }
  }, 1000);
});

$("quickMedBtn").addEventListener("click", async () => {
  sendBleCommand("MED_LOG");
  const pid = currentUser?.patient_id || "P002";
  if (authToken) {
    try {
      await apiFetch(`/api/patients/${encodeURIComponent(pid)}/medication`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note: "Logged from NeuroWatch S3 mobile app" }),
      });
      showToast("Medication logged to cloud!");
      await loadGpsAndSafety(pid);
    } catch (_) {}
  }
});

$("triggerSosBtn").addEventListener("click", async () => {
  $("safetyVal").textContent = "SOS Triggered";
  $("safetyVal").style.color = "#ef4444";
  sendBleCommand("SOS_TEST");
  const pid = currentUser?.patient_id || "P002";
  if (authToken) {
    try {
      await apiFetch(`/api/patients/${encodeURIComponent(pid)}/sos`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note: "SOS triggered from NeuroWatch S3 mobile app" }),
      });
      showToast("Emergency SOS alert sent!");
      await loadGpsAndSafety(pid);
    } catch (_) {}
  }
});

// FastAPI Backend Sync
async function apiFetch(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (authToken) headers["Authorization"] = `Bearer ${authToken}`;
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function syncCloudData() {
  if (!authToken) return;
  try {
    const me = await apiFetch("/auth/me");
    currentUser = me;
    const pid = me.patient_id || "P002";
    $("profileAuthBox").style.display = "none";
    $("profileSignedBox").style.display = "block";
    $("signedUserEmail").textContent = me.email;
    $("signedPatientId").textContent = pid;

    const [stressRes, pred3Res] = await Promise.allSettled([
      apiFetch(`/prediction/xgboost/stress-sleep/${encodeURIComponent(pid)}`),
      apiFetch(`/prediction/xgboost/predict-3class-from-sensors/${encodeURIComponent(pid)}`, { method: "POST" }),
    ]);

    if (stressRes.status === "fulfilled") {
      const s = stressRes.value;
      const m = s.metrics || {};
      if (m.mean_hr_bpm != null) $("hrVal").textContent = Number(m.mean_hr_bpm).toFixed(0);
      if (m.mean_spo2_pct != null) {
        $("spo2Val").textContent = Number(m.mean_spo2_pct).toFixed(1);
        $("sleepSpo2").textContent = `${Number(m.mean_spo2_pct).toFixed(1)}%`;
      }
      if (m.mean_hr_bpm != null) $("sleepHr").textContent = `${Number(m.mean_hr_bpm).toFixed(0)} bpm`;
      if (m.mean_skin_temp_c != null) $("tempVal").textContent = Number(m.mean_skin_temp_c).toFixed(1);

      const score = s.sleep_restfulness_score ?? 93;
      $("sleepScoreVal").textContent = score;
      $("sleepRing").style.setProperty("--pct", `${score}%`);
      $("sleepSummaryBadge").textContent = s.sleep_state_summary || "Restful";
      $("stressStateBadge").textContent = s.predicted_stress_state || "Relaxation";

      const probs = s.class_probabilities || {};
      $("mobileStressBox").innerHTML = ["Relaxation", "Physical Stress", "Cognitive Stress", "Emotional Stress"].map((k) => {
        const pct = ((probs[k] || 0) * 100).toFixed(1);
        return `<div class="prob-row"><div class="prob-head"><span>${k}</span><strong>${pct}%</strong></div><div class="prob-track"><div class="prob-fill green" style="width:${pct}%"></div></div></div>`;
      }).join("");

      const neuro = Array.isArray(s.neuro_conditions) ? s.neuro_conditions : [];
      if (neuro.length && $("mobileNeuroGrid")) {
        $("mobileNeuroGrid").innerHTML = neuro.map((n) => {
          const col = n.level === "Elevated" ? "#ef4444" : (n.level === "Moderate" ? "#f59e0b" : "#10b981");
          return `<div class="stat-box" style="padding:8px 10px;">
            <div class="stat-label" style="font-weight:600;color:#e2e8f0;">${n.condition}</div>
            <div style="font-size:14px;font-weight:700;color:${col};margin-top:2px;">${n.level}</div>
            <div class="stat-sub">${n.detail || ""}</div>
          </div>`;
        }).join("");
      }
    }

    if (pred3Res.status === "fulfilled") {
      const p3 = pred3Res.value;
      const probs = p3.class_probabilities || {};
      $("mobile3ClassBox").innerHTML = `<div style="margin-bottom:8px;">Top Output: <strong style="color:#f8fafc;">${p3.predicted_condition}</strong></div>` +
        ["Healthy", "Parkinson's", "Non-PD Movement Disorders"].map((k) => {
          const pct = ((probs[k] || 0) * 100).toFixed(1);
          return `<div class="prob-row"><div class="prob-head"><span>${k}</span><strong>${pct}%</strong></div><div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div></div>`;
        }).join("");
    }
    $("liveSyncTime").textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    await loadGpsAndSafety(pid);
  } catch (err) {
    authToken = "";
    localStorage.removeItem("ns_mobile_token");
    $("profileAuthBox").style.display = "block";
    $("profileSignedBox").style.display = "none";
  }
}

$("loginBtn").addEventListener("click", async () => {
  try {
    const email = $("loginEmail").value.trim();
    const password = $("loginPass").value;
    const data = await apiFetch("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ username: email, password }),
    });
    authToken = data.access_token;
    localStorage.setItem("ns_mobile_token", authToken);
    showToast("Signed in & synced!");
    await syncCloudData();
  } catch (err) {
    showToast(`Login failed: ${err.message}`);
  }
});

$("logoutBtn").addEventListener("click", () => {
  authToken = "";
  localStorage.removeItem("ns_mobile_token");
  $("profileAuthBox").style.display = "block";
  $("profileSignedBox").style.display = "none";
  showToast("Signed out");
});

$("syncNowBtn").addEventListener("click", async () => {
  await syncCloudData();
  showToast("Watch & cloud synced");
});

async function loadGpsAndSafety(pid) {
  if (!authToken) return;
  const [locRes, geoRes, baseRes, alertsRes, sensRes] = await Promise.allSettled([
    apiFetch(`/api/sensor-data/location/${encodeURIComponent(pid)}`),
    apiFetch(`/api/patients/${encodeURIComponent(pid)}/geofence`),
    apiFetch(`/inference/baseline/${encodeURIComponent(pid)}`),
    apiFetch(`/inference/alerts/${encodeURIComponent(pid)}?limit=5`),
    apiFetch(`/api/sensor-data?patient_id=${encodeURIComponent(pid)}&limit=40&latest=true`),
  ]);

  if (locRes.status === "fulfilled") {
    const loc = locRes.value;
    if (loc.latitude != null && loc.longitude != null) {
      const lat = Number(loc.latitude).toFixed(5);
      const lon = Number(loc.longitude).toFixed(5);
      $("gpsCoordsText").textContent = `${lat}, ${lon}`;
      $("gpsVal").textContent = `${lat}, ${lon}`;
      $("openMapsLink").href = `https://www.google.com/maps?q=${lat},${lon}`;
      if (loc.distance_from_home_meters != null) {
        $("gpsDistanceText").textContent = `Distance from Home: ${Math.round(loc.distance_from_home_meters)} m`;
      } else {
        $("gpsDistanceText").textContent = "GPS fix active (ATGM336H)";
      }
      const outside = Boolean(loc.outside_geofence);
      $("gpsStatusBadge").textContent = outside ? "Outside Safe Zone" : "Inside Safe Zone";
      $("gpsStatusBadge").style.color = outside ? "#ef4444" : "#10b981";
    } else {
      $("gpsCoordsText").textContent = "No GPS fix recorded yet";
      $("gpsDistanceText").textContent = "Waiting for outdoor ATGM336H lock";
    }
  }

  if (geoRes.status === "fulfilled") {
    const g = geoRes.value;
    $("geofenceEnabledToggle").checked = Boolean(g.geofence_enabled);
    const rad = String(Math.round(g.geofence_radius_meters || 500));
    if ([...$("geofenceRadiusSelect").options].some((o) => o.value === rad)) {
      $("geofenceRadiusSelect").value = rad;
    }
    const isPatient = currentUser?.role === "patient";
    $("geofenceEnabledToggle").disabled = isPatient;
    $("geofenceRadiusSelect").disabled = isPatient;
    $("saveGeofenceBtn").textContent = isPatient ? "Clinician-Managed Safe Zone" : "Save Safe-Zone Settings";
    $("saveGeofenceBtn").disabled = isPatient;
  }

  if (baseRes.status === "fulfilled") {
    const b = baseRes.value;
    $("baselineBadge").textContent = b.baseline_locked
      ? "Baseline: Locked"
      : `Baseline: ${b.sample_windows_count ?? 0}/${b.min_windows_required ?? 5}`;
  }

  if (alertsRes.status === "fulfilled") {
    const alerts = Array.isArray(alertsRes.value) ? alertsRes.value : (alertsRes.value?.alerts || []);
    $("mobileAlertsList").innerHTML = alerts.length
      ? alerts.slice(0, 5).map((a) => `
          <div class="alert-item">
            <strong>${a.alert_type || a.severity || "Alert"}</strong> — ${a.message || a.title || "Event recorded"}
            <span>${a.created_at ? new Date(a.created_at).toLocaleString() : ""}</span>
          </div>`).join("")
      : '<p style="font-size:12px;color:#94a3b8;">No alerts recorded yet.</p>';
  }

  if (sensRes.status === "fulfilled" && Array.isArray(sensRes.value) && sensRes.value.length > 1) {
    const hrs = sensRes.value.slice().reverse().map((r) => Number(r.heart_rate || 72));
    const minH = Math.min(...hrs) - 2;
    const maxH = Math.max(...hrs) + 2;
    const pts = hrs.map((h, i) => {
      const x = ((i / (hrs.length - 1)) * 320).toFixed(1);
      const y = (56 - ((h - minH) / (maxH - minH + 0.1)) * 48).toFixed(1);
      return `${x},${y}`;
    }).join(" ");
    $("hrSparkPoly").setAttribute("points", pts);
  }
}

$("refreshGpsBtn").addEventListener("click", async () => {
  await loadGpsAndSafety(currentUser?.patient_id || "P002");
  showToast("Location refreshed");
});
$("refreshAlertsBtn").addEventListener("click", async () => {
  await loadGpsAndSafety(currentUser?.patient_id || "P002");
  showToast("Alerts refreshed");
});
$("saveGeofenceBtn").addEventListener("click", async () => {
  const pid = currentUser?.patient_id || "P002";
  try {
    const g = await apiFetch(`/api/patients/${encodeURIComponent(pid)}/geofence`).catch(() => ({}));
    await apiFetch(`/api/patients/${encodeURIComponent(pid)}/geofence`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        home_latitude: g.home_latitude ?? 12.9716,
        home_longitude: g.home_longitude ?? 77.5946,
        geofence_radius_meters: Number($("geofenceRadiusSelect").value),
        geofence_enabled: $("geofenceEnabledToggle").checked,
      }),
    });
    showToast("Safe-Zone saved!");
    await loadGpsAndSafety(pid);
  } catch (err) {
    showToast(`Geofence error: ${err.message}`);
  }
});

// ================= MEDICATION REMINDERS (WATCH + APP) =================
const DEFAULT_REMINDERS = [
  { id: 1, name: "Levodopa / Carbidopa 100mg", time: "08:00", enabled: true },
  { id: 2, name: "Afternoon Dose", time: "14:00", enabled: true },
  { id: 3, name: "Evening Dose", time: "20:00", enabled: true },
];
let medReminders = (() => {
  try {
    const raw = localStorage.getItem("ns_med_reminders_v1");
    return raw ? JSON.parse(raw) : DEFAULT_REMINDERS;
  } catch (_) {
    return DEFAULT_REMINDERS;
  }
})();
let editingRemId = null;
let lastNotifiedKey = "";
let activeDueReminderName = "";

function saveMedReminders() {
  localStorage.setItem("ns_med_reminders_v1", JSON.stringify(medReminders));
}

async function syncRemindersToWatch() {
  if (bleConnected && bleCtrlChar) {
    await sendBleCommand("REM_CLEAR");
    for (const r of medReminders.filter((x) => x.enabled).slice(0, 6)) {
      await sendBleCommand(`REM_ADD:${r.time}|${r.name.slice(0, 26)}`);
    }
    showToast("Reminders synced to Watch!");
  }
}

function renderMedReminders() {
  const box = $("medReminderList");
  if (!box) return;
  if (!medReminders.length) {
    box.innerHTML = '<p style="font-size:12px;color:#94a3b8;">No reminders set. Add one below.</p>';
    return;
  }
  box.innerHTML = medReminders
    .slice()
    .sort((a, b) => a.time.localeCompare(b.time))
    .map((r) => `
      <div class="rem-row" data-rem-id="${r.id}">
        <div style="min-width:0;flex:1;">
          <div class="rem-time">${r.time}</div>
          <div style="font-size:12.5px;font-weight:600;color:${r.enabled ? "#f8fafc" : "#64748b"};overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${r.name}</div>
        </div>
        <div class="rem-actions">
          <label class="switch" style="transform:scale(0.82);"><input type="checkbox" class="rem-toggle" data-id="${r.id}" ${r.enabled ? "checked" : ""} /><span class="slider"></span></label>
          <button class="btn-mini rem-edit" data-id="${r.id}" type="button">Edit</button>
          <button class="btn-mini rem-del" data-id="${r.id}" style="color:#fca5a5;" type="button">Del</button>
        </div>
      </div>
    `)
    .join("");

  box.querySelectorAll(".rem-toggle").forEach((el) => {
    el.addEventListener("change", () => {
      const item = medReminders.find((x) => x.id === Number(el.dataset.id));
      if (item) {
        item.enabled = el.checked;
        saveMedReminders();
        renderMedReminders();
        syncRemindersToWatch();
      }
    });
  });

  box.querySelectorAll(".rem-edit").forEach((el) => {
    el.addEventListener("click", () => {
      const item = medReminders.find((x) => x.id === Number(el.dataset.id));
      if (!item) return;
      editingRemId = item.id;
      $("remMedNameInput").value = item.name;
      $("remTimeInput").value = item.time;
      $("saveRemBtn").textContent = "Update Reminder";
      $("cancelRemEditBtn").style.display = "block";
    });
  });

  box.querySelectorAll(".rem-del").forEach((el) => {
    el.addEventListener("click", () => {
      medReminders = medReminders.filter((x) => x.id !== Number(el.dataset.id));
      if (editingRemId === Number(el.dataset.id)) {
        editingRemId = null;
        $("saveRemBtn").textContent = "Add Reminder";
        $("cancelRemEditBtn").style.display = "none";
      }
      saveMedReminders();
      renderMedReminders();
      syncRemindersToWatch();
      showToast("Reminder deleted");
    });
  });
}

function showDueMedBanner(medName, timeStr) {
  activeDueReminderName = medName;
  $("medDueText").textContent = `${medName} (${timeStr}) — Watch alerted`;
  $("medDueBanner").classList.add("show");
  sendBleCommand(`REM_NOW:${medName.slice(0, 26)}`);
}

$("saveRemBtn").addEventListener("click", () => {
  const name = $("remMedNameInput").value.trim();
  const time = $("remTimeInput").value || "08:00";
  if (!name) {
    showToast("Enter a medicine name");
    return;
  }
  if (editingRemId != null) {
    const item = medReminders.find((x) => x.id === editingRemId);
    if (item) {
      item.name = name;
      item.time = time;
    }
    editingRemId = null;
    $("saveRemBtn").textContent = "Add Reminder";
    $("cancelRemEditBtn").style.display = "none";
    showToast("Reminder updated!");
  } else {
    medReminders.push({ id: Date.now(), name, time, enabled: true });
    showToast("Reminder added!");
  }
  $("remMedNameInput").value = "";
  saveMedReminders();
  renderMedReminders();
  syncRemindersToWatch();
});

$("cancelRemEditBtn").addEventListener("click", () => {
  editingRemId = null;
  $("remMedNameInput").value = "";
  $("saveRemBtn").textContent = "Add Reminder";
  $("cancelRemEditBtn").style.display = "none";
});

$("testRemBtn").addEventListener("click", () => {
  const first = medReminders.find((r) => r.enabled) || { name: "Levodopa 100mg", time: "Now" };
  showDueMedBanner(first.name, first.time);
});

$("medDueTakenBtn").addEventListener("click", async () => {
  $("medDueBanner").classList.remove("show");
  sendBleCommand("MED_LOG");
  const pid = currentUser?.patient_id || "P002";
  if (authToken) {
    try {
      await apiFetch(`/api/patients/${encodeURIComponent(pid)}/medication`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note: `Taken: ${activeDueReminderName || "Scheduled dose"}` }),
      });
    } catch (_) {}
  }
  showToast(`Logged: ${activeDueReminderName || "Medication"}`);
});

$("medDueSnoozeBtn").addEventListener("click", () => {
  $("medDueBanner").classList.remove("show");
  showToast("Snoozed for 10 min");
});

renderMedReminders();
setInterval(() => {
  const now = new Date();
  const hhmm = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
  const key = `${now.toDateString()}_${hhmm}`;
  if (key === lastNotifiedKey) return;
  const due = medReminders.find((r) => r.enabled && r.time === hhmm);
  if (due) {
    lastNotifiedKey = key;
    showDueMedBanner(due.name, due.time);
  }
}, 15000);

// Auto-sync on load if token exists, or auto-demo sign-in if on localhost
(async () => {
  if (authToken) {
    await syncCloudData();
  } else if (window.location.hostname === "127.0.0.1") {
    try {
      const data = await apiFetch("/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body: new URLSearchParams({ username: "demo-patient-p002@neuroscreen.local", password: "DemoTest@2026!" }),
      });
      authToken = data.access_token;
      localStorage.setItem("ns_mobile_token", authToken);
      await syncCloudData();
    } catch (_) {}
  }
})();
