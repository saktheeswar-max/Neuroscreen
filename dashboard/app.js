/* ============================================================
   NEUROSCREEN DASHBOARD
   Real API data only
============================================================ */

const API_BASE = (() => {
    if (window.NEUROSCREEN_CONFIG?.apiBaseUrl) {
        return String(window.NEUROSCREEN_CONFIG.apiBaseUrl).replace(/\/+$/, "");
    }
    const saved = window.localStorage.getItem("neuroscreen_api_base");
    if (saved) {
        return saved.replace(/\/+$/, "");
    }
    if (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost") {
        return "http://127.0.0.1:8000";
    }
    return window.location.origin;
})();

const SENSOR_LIMIT = 512;
const TOKEN_STORAGE_KEY = "neuroscreen_access_token";

let authToken = null;
let currentUser = null;
let assignedPatients = [];

let currentPatientId = null;
let currentPatientProfile = null;
let sensorData = [];
let latestCnnResult = null;
let latestXgbResult = null;
let accelMeanCentered = false;
let backendAlerts = [];
let latestInferenceStatus = null;
let inferencePollTimer = null;

let heartRateChart = null;
let spo2Chart = null;
let accelerometerChart = null;
let gyroscopeChart = null;
let tremorSpectrumChart = null;
let longitudinalTrendChart = null;


/* ============================================================
   DOM HELPER
============================================================ */

function $(id) {
    return document.getElementById(id);
}


/* ============================================================
   SAFE NUMBER
============================================================ */

function number(value, digits = 3) {

    const n = Number(value);

    if (!Number.isFinite(n)) {
        return "--";
    }

    return n.toFixed(digits);
}


/* ============================================================
   API REQUEST
============================================================ */

async function apiRequest(url, options = {}) {

    const headers = new Headers(options.headers || {});

    if (authToken) {
        headers.set("Authorization", `Bearer ${authToken}`);
    }

    const response = await fetch(`${API_BASE}${url}`, {
        ...options,
        headers
    });

    let data = null;

    try {
        data = await response.json();
    } catch {
        data = null;
    }

    if (!response.ok) {
        if (response.status === 401 && authToken && !url.startsWith("/auth/login")) {
            handleSessionExpired();
            throw new Error("Session expired. Please sign in again.");
        }

        const detail =
            data?.detail ||
            `Request failed (${response.status})`;

        throw new Error(detail);
    }

    return data;
}


/* ============================================================
   API STATUS
============================================================ */

function setApiStatus(status, message) {

    const dot = $("apiStatusDot");
    const text = $("apiStatusText");
    const subtext = $("apiStatusSubtext");

    dot.classList.remove(
        "checking",
        "offline"
    );

    if (status === "connected") {

        text.textContent = "API Connected";
        subtext.textContent = message;

    } else if (status === "offline") {

        dot.classList.add("offline");

        text.textContent = "API Offline";
        subtext.textContent = message;

    } else {

        dot.classList.add("checking");

        text.textContent = "Checking API...";
        subtext.textContent = message;
    }
}


/* ============================================================
   PATIENT MESSAGE
============================================================ */

function showMessage(message, type = "normal") {

    const element = $("patientMessage");

    element.textContent = message;

    if (type === "error") {
        element.style.color = "#dc2626";
    } else if (type === "success") {
        element.style.color = "#16a34a";
    } else {
        element.style.color = "#64748b";
    }
}


/* ============================================================
   LOAD PATIENT
============================================================ */

async function loadPatient(overridePatientId = null) {

    const requestedId =
        typeof overridePatientId === "string"
            ? overridePatientId.trim()
            : $("patientId").value.trim();

    const patientId =
        currentUser?.role === "patient" && currentUser.patient_id
            ? currentUser.patient_id
            : requestedId;

    if (!patientId) {

        showMessage(
            "Please select or enter a patient ID.",
            "error"
        );

        return;
    }

    if ($("patientId")) {
        $("patientId").value = patientId;
    }

    if ($("assignedPatientsSelect") && Array.from($("assignedPatientsSelect").options).some(opt => opt.value === patientId)) {
        $("assignedPatientsSelect").value = patientId;
    }

    const button =
        $("loadPatientButton");

    if (button) {
        button.disabled = true;
        button.textContent = "Loading...";
    }

    // Prevent data from the previously selected patient remaining visible.
    currentPatientId = null;
    currentPatientProfile = null;
    sensorData = [];
    latestCnnResult = null;
    latestXgbResult = null;
    backendAlerts = [];
    latestInferenceStatus = null;
    stopInferencePolling();
    clearSensorDashboard();
    clearPredictionDashboard();
    clearXGBoostDashboard();
    clearAlertsAndReport();

    $("patientDisplay").textContent = "--";
    $("patientName").textContent = "--";
    $("patientAge").textContent = "--";

    $("predictionHistory").innerHTML = `
        <tr><td colspan="6" class="empty-table">Loading patient history...</td></tr>
    `;

    $("predictionCount").textContent = "0 results";

    $("modelStatus").textContent = "READY";

    $("xgbModelStatus").textContent = "CHECKING";

    try {

        const patient =
            await apiRequest(
                `/api/patients/${encodeURIComponent(patientId)}`
            );

        currentPatientId =
            patient.patient_id;
        currentPatientProfile = patient;

        $("patientDisplay").textContent =
            patient.patient_id ?? "--";

        $("patientName").textContent =
            patient.name ?? "--";

        $("patientAge").textContent =
            patient.age ?? "--";

        showMessage(
            `Patient ${patient.patient_id} loaded successfully.`,
            "success"
        );

        setApiStatus(
            "connected",
            "FastAPI backend responding"
        );

        await loadSensorData();

        await loadPredictionHistory();

        await loadXGBoostStatus();

        await loadXGBoostHistory();

        await loadXGBoost3ClassSummary(patient.patient_id);
        await loadStressSleepSummary(patient.patient_id);

        await loadInferenceStatus(patient.patient_id);

        await loadBackendAlerts(patient.patient_id);

        await loadPatientLocation(patient.patient_id);

        await loadPersonalBaseline(patient.patient_id);

        startInferencePolling(patient.patient_id);

        refreshAlertsAndReport();

        updateLastUpdated();

    } catch (error) {

        currentPatientId = null;
        currentPatientProfile = null;

        console.error(error);

        showMessage(
            error.message ||
            "Unable to load patient.",
            "error"
        );

    } finally {

        if (button) {
            button.disabled = false;
            button.textContent = "Load Patient";
        }
    }
}


/* ============================================================
   LOAD SENSOR DATA
============================================================ */

async function loadSensorData() {

    if (!currentPatientId) {
        return;
    }

    try {

        const data =
            await apiRequest(
                `/api/sensor-data?patient_id=${encodeURIComponent(currentPatientId)}&limit=${SENSOR_LIMIT}&latest=true`
            );

        if (!Array.isArray(data)) {
            throw new Error("Invalid sensor data response.");
        }

        sensorData = data;

        $("sensorCount").textContent =
            data.length;

        if (data.length === 0) {

            clearSensorDashboard();

            return;
        }

        const latest =
            data[data.length - 1];

        updateLatestSensorReadings(latest);

        updateDerivedMetrics(data);

        updateChannelBars(latest);

        updateDeviceStatus(data);

        renderCharts(data);

        updateLastUpdated();

    } catch (error) {

        console.error(
            "Sensor loading error:",
            error
        );

        showMessage(
            error.message ||
            "Unable to load sensor data.",
            "error"
        );
    }
}


/* ============================================================
   LATEST SENSOR READINGS
============================================================ */

function updateLatestSensorReadings(latest) {

    const heartRate =
        Number(latest.heart_rate);

    const spo2 =
        Number(latest.spo2);

    $("heartRate").textContent =
        Number.isFinite(heartRate)
            ? heartRate.toFixed(1)
            : "--";

    $("spo2").textContent =
        Number.isFinite(spo2)
            ? spo2.toFixed(1)
            : "--";

    $("acceleration").textContent =
        `${number(latest.accel_x)}, ` +
        `${number(latest.accel_y)}, ` +
        `${number(latest.accel_z)}`;

    $("gyroscope").textContent =
        `${number(latest.gyro_x)}, ` +
        `${number(latest.gyro_y)}, ` +
        `${number(latest.gyro_z)}`;

    updateVitalState(
        $("heartState"),
        heartRate,
        "BPM"
    );

    updateVitalState(
        $("spo2State"),
        spo2,
        "%"
    );
}


/* ============================================================
   VITAL STATE
   Only a simple sensor-range indicator.
   It is NOT a medical diagnosis.
============================================================ */

function updateVitalState(element, value, unit) {

    if (!element || !Number.isFinite(value)) {

        if (element) {
            element.textContent = "--";
        }

        return;
    }

    if (unit === "BPM") {

        if (value >= 60 && value <= 100) {
            element.textContent = "NORMAL";
        } else {
            element.textContent = "OUTSIDE RANGE";
        }

    } else if (unit === "%") {

        if (value >= 95) {
            element.textContent = "NORMAL";
        } else {
            element.textContent = "BELOW RANGE";
        }

    }
}


/* ============================================================
   DERIVED METRICS
============================================================ */

function updateDerivedMetrics(data) {

    const heartRates =
        data
            .map(row => Number(row.heart_rate))
            .filter(Number.isFinite);

    const spo2Values =
        data
            .map(row => Number(row.spo2))
            .filter(Number.isFinite);

    if (heartRates.length > 0) {

        const average =
            heartRates.reduce(
                (sum, value) => sum + value,
                0
            ) / heartRates.length;

        const minimum =
            Math.min(...heartRates);

        const maximum =
            Math.max(...heartRates);

        $("avgHeartRate").textContent =
            average.toFixed(1);

        $("hrRange").textContent =
            `${minimum.toFixed(1)} / ${maximum.toFixed(1)}`;

    } else {

        $("avgHeartRate").textContent = "--";

        $("hrRange").textContent = "--";
    }

    if (spo2Values.length > 0) {

        const average =
            spo2Values.reduce(
                (sum, value) => sum + value,
                0
            ) / spo2Values.length;

        $("avgSpo2").textContent =
            average.toFixed(1);

    } else {

        $("avgSpo2").textContent = "--";
    }

    /* Movement intensity */

    const movementValues =
        data
            .map(row => {

                const x =
                    Number(row.accel_x);

                const y =
                    Number(row.accel_y);

                const z =
                    Number(row.accel_z);

                if (
                    !Number.isFinite(x) ||
                    !Number.isFinite(y) ||
                    !Number.isFinite(z)
                ) {
                    return null;
                }

                return Math.sqrt(
                    x * x +
                    y * y +
                    z * z
                );
            })
            .filter(Number.isFinite);

    if (movementValues.length > 0) {

        const average =
            movementValues.reduce(
                (sum, value) => sum + value,
                0
            ) / movementValues.length;

        $("movementIntensity").textContent =
            average.toFixed(3);

    } else {

        $("movementIntensity").textContent =
            "--";
    }
}


/* ============================================================
   CHANNEL BARS
============================================================ */

function updateChannelBars(latest) {

    updateChannel(
        "accelXBar",
        "accelXValue",
        latest.accel_x
    );

    updateChannel(
        "accelYBar",
        "accelYValue",
        latest.accel_y
    );

    updateChannel(
        "accelZBar",
        "accelZValue",
        latest.accel_z
    );

    updateChannel(
        "gyroXBar",
        "gyroXValue",
        latest.gyro_x
    );

    updateChannel(
        "gyroYBar",
        "gyroYValue",
        latest.gyro_y
    );

    updateChannel(
        "gyroZBar",
        "gyroZValue",
        latest.gyro_z
    );
}


function updateChannel(
    barId,
    valueId,
    rawValue
) {

    const value =
        Number(rawValue);

    if (!Number.isFinite(value)) {

        $(valueId).textContent = "--";

        $(barId).style.width = "0%";

        return;
    }

    $(valueId).textContent =
        value.toFixed(3);

    /*
        Visualization only.

        We scale the absolute magnitude into a
        0-100% display range. This is NOT a
        medical threshold.
    */

    const magnitude =
        Math.min(
            Math.abs(value) * 100,
            100
        );

    $(barId).style.width =
        `${Math.max(magnitude, 2)}%`;
}


/* ============================================================
   CHART HELPERS
============================================================ */

function destroyChart(chart) {

    if (chart) {
        chart.destroy();
    }
}


/* ============================================================
   CHART COMMON OPTIONS
============================================================ */

function commonChartOptions(
    yTitle,
    beginAtZero = false
) {

    return {

        responsive: true,

        maintainAspectRatio: false,

        interaction: {
            mode: "index",
            intersect: false
        },

        plugins: {

            legend: {
                display: true,

                labels: {
                    usePointStyle: true,

                    boxWidth: 7,

                    padding: 14,

                    font: {
                        size: 10
                    }
                }
            },

            tooltip: {

                backgroundColor:
                    "rgba(15, 23, 42, 0.95)",

                titleFont: {
                    size: 11
                },

                bodyFont: {
                    size: 10
                },

                padding: 10,

                displayColors: true,

                callbacks: {

                    title(items) {

                        const index =
                            items[0]?.dataIndex;

                        const row =
                            sensorData[index];

                        if (
                            row &&
                            row.timestamp
                        ) {

                            return formatDate(
                                row.timestamp
                            );
                        }

                        return `Sample ${index + 1}`;
                    }
                }
            }
        },

        scales: {

            x: {

                grid: {
                    color: "rgba(148,163,184,0.12)"
                },

                ticks: {

                    color: "#64748b",

                    maxTicksLimit: 12,

                    font: {
                        size: 9
                    }
                },

                title: {
                    display: true,

                    text: "Sensor Sample",

                    color: "#64748b",

                    font: {
                        size: 9
                    }
                }
            },

            y: {

                beginAtZero,

                grid: {
                    color: "rgba(148,163,184,0.14)"
                },

                ticks: {

                    color: "#64748b",

                    font: {
                        size: 9
                    }
                },

                title: {

                    display: true,

                    text: yTitle,

                    color: "#64748b",

                    font: {
                        size: 9
                    }
                }
            }
        },

        elements: {

            line: {
                tension: 0.25,

                borderWidth: 2
            },

            point: {

                radius: 1.8,

                hoverRadius: 5,

                borderWidth: 1
            }
        }
    };
}


/* ============================================================
   RENDER ALL CHARTS
============================================================ */

function renderCharts(data) {

    if (
        typeof Chart === "undefined"
    ) {

        console.error(
            "Chart.js failed to load."
        );

        return;
    }

    renderHeartRateChart(data);

    renderSpo2Chart(data);

    renderAccelerometerChart(data);

    renderGyroscopeChart(data);

    renderTremorSpectrumChart(data);
}


/* ============================================================
   HEART RATE CHART
============================================================ */

function renderHeartRateChart(data) {

    destroyChart(
        heartRateChart
    );

    const labels =
        data.map(
            (_, index) => index + 1
        );

    const pointRadius =
        data.length > 80 ? 0 : 2;

    const values =
        data.map(
            row => {
                const v = Number(row.heart_rate);
                return Number.isFinite(v) ? v : null;
            }
        );

    const context =
        $("heartRateChart")
            .getContext("2d");

    heartRateChart =
        new Chart(
            context,
            {

                type: "line",

                data: {

                    labels,

                    datasets: [

                        {

                            label:
                                "Heart Rate",

                            data: values,

                            borderColor:
                                "#dc2626",

                            backgroundColor:
                                "rgba(220,38,38,0.08)",

                            fill: true,

                            spanGaps: true,

                            pointBackgroundColor:
                                "#dc2626",

                            pointBorderColor:
                                "#ffffff",

                            pointRadius,

                            pointHoverRadius: 5,

                            borderWidth: 2
                        }
                    ]
                },

                options:
                    commonChartOptions(
                        "BPM"
                    )
            }
        );
}


/* ============================================================
   SPO2 CHART
============================================================ */

function renderSpo2Chart(data) {

    destroyChart(
        spo2Chart
    );

    const labels =
        data.map(
            (_, index) => index + 1
        );

    const pointRadius =
        data.length > 80 ? 0 : 2;

    const values =
        data.map(
            row => {
                const v = Number(row.spo2);
                return Number.isFinite(v) ? v : null;
            }
        );

    const context =
        $("spo2Chart")
            .getContext("2d");

    spo2Chart =
        new Chart(
            context,
            {

                type: "line",

                data: {

                    labels,

                    datasets: [

                        {

                            label:
                                "SpO₂",

                            data: values,

                            borderColor:
                                "#0891b2",

                            backgroundColor:
                                "rgba(8,145,178,0.08)",

                            fill: true,

                            spanGaps: true,

                            pointBackgroundColor:
                                "#0891b2",

                            pointBorderColor:
                                "#ffffff",

                            pointRadius,

                            pointHoverRadius: 5,

                            borderWidth: 2
                        }
                    ]
                },

                options:
                    commonChartOptions(
                        "Percentage"
                    )
            }
        );
}


/* ============================================================
   ACCELEROMETER CHART
============================================================ */

function extractAxisSeries(data, key, centerMean = false) {
    const raw = data.map(row => {
        const v = Number(row[key]);
        return Number.isFinite(v) ? v : null;
    });

    if (!centerMean) {
        return raw;
    }

    const finite = raw.filter(v => v !== null);
    if (!finite.length) {
        return raw;
    }

    const mean = finite.reduce((sum, v) => sum + v, 0) / finite.length;
    return raw.map(v => (v === null ? null : v - mean));
}


function renderAccelerometerChart(data) {

    destroyChart(
        accelerometerChart
    );

    const labels =
        data.map(
            (_, index) => index + 1
        );

    const pointRadius =
        data.length > 80 ? 0 : 2;

    const datasets = [

        {

            label: accelMeanCentered ? "Accel X (centered)" : "Accelerometer X",

            data:
                extractAxisSeries(data, "accel_x", accelMeanCentered),

            borderColor:
                "#2563eb",

            backgroundColor:
                "#2563eb",

            pointBackgroundColor:
                "#2563eb",

            pointBorderColor:
                "#ffffff",

            pointRadius,

            pointHoverRadius: 5,

            spanGaps: true,

            borderWidth: 2,

            fill: false
        },


        {

            label: accelMeanCentered ? "Accel Y (centered)" : "Accelerometer Y",

            data:
                extractAxisSeries(data, "accel_y", accelMeanCentered),

            borderColor:
                "#16a34a",

            backgroundColor:
                "#16a34a",

            pointBackgroundColor:
                "#16a34a",

            pointBorderColor:
                "#ffffff",

            pointRadius,

            pointHoverRadius: 5,

            spanGaps: true,

            borderWidth: 2,

            fill: false
        },


        {

            label: accelMeanCentered ? "Accel Z (centered)" : "Accelerometer Z",

            data:
                extractAxisSeries(data, "accel_z", accelMeanCentered),

            borderColor:
                "#dc2626",

            backgroundColor:
                "#dc2626",

            pointBackgroundColor:
                "#dc2626",

            pointBorderColor:
                "#ffffff",

            pointRadius,

            pointHoverRadius: 5,

            spanGaps: true,

            borderWidth: 2,

            fill: false
        }

    ];

    const context =
        $("accelerometerChart")
            .getContext("2d");

    accelerometerChart =
        new Chart(
            context,
            {

                type: "line",

                data: {
                    labels,
                    datasets
                },

                options:
                    commonChartOptions(
                        accelMeanCentered ? "Centered Δ Acceleration" : "Acceleration"
                    )
            }
        );
}


/* ============================================================
   GYROSCOPE CHART
============================================================ */

function renderTremorSpectrumChart(data) {
    destroyChart(tremorSpectrumChart);
    if (!$("tremorSpectrumChart") || !Array.isArray(data) || data.length < 32) {
        if ($("dominantTremorFreq")) {
            $("dominantTremorFreq").textContent = "Peak: -- Hz";
        }
        return;
    }

    const hz = estimateSamplingHz(data) || 100.0;
    const mags = data.map(r => {
        const ax = Number(r.accel_x) || 0;
        const ay = Number(r.accel_y) || 0;
        const az = Number(r.accel_z) || 0;
        return Math.sqrt(ax * ax + ay * ay + az * az);
    });
    const mean = mags.reduce((s, v) => s + v, 0) / mags.length;
    const centered = mags.map(v => v - mean);
    const n = centered.length;

    const freqs = [];
    const powers = [];
    let peakFreq = 0;
    let peakPower = -1;

    // Evaluate DFT bins from 0.5 Hz to 20.0 Hz in 0.5 Hz steps
    for (let f = 0.5; f <= 20.0 + 1e-6; f += 0.5) {
        let re = 0;
        let im = 0;
        const omega = (2 * Math.PI * f) / hz;
        for (let t = 0; t < n; t++) {
            const w = 0.5 * (1 - Math.cos((2 * Math.PI * t) / (n - 1))); // Hann window
            const x = centered[t] * w;
            re += x * Math.cos(omega * t);
            im -= x * Math.sin(omega * t);
        }
        const power = (re * re + im * im) / n;
        freqs.push(`${f.toFixed(1)} Hz`);
        powers.push(Number(power.toFixed(4)));
        if (power > peakPower) {
            peakPower = power;
            peakFreq = f;
        }
    }

    if ($("dominantTremorFreq")) {
        $("dominantTremorFreq").textContent = `Peak: ${peakFreq.toFixed(1)} Hz`;
    }

    const barColors = freqs.map((_, idx) => {
        const f = 0.5 + idx * 0.5;
        return f >= 3.0 && f <= 8.0
            ? "rgba(239, 68, 68, 0.78)"
            : "rgba(37, 99, 235, 0.55)";
    });

    const ctx = $("tremorSpectrumChart").getContext("2d");
    tremorSpectrumChart = new Chart(ctx, {
        type: "bar",
        data: {
            labels: freqs,
            datasets: [
                {
                    label: "Accel Magnitude Power (3–8 Hz Tremor Band in Red)",
                    data: powers,
                    backgroundColor: barColors,
                    borderRadius: 4,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: true, position: "top" },
            },
            scales: {
                x: { grid: { display: false } },
                y: { beginAtZero: true, title: { display: true, text: "Relative Power" } },
            },
        },
    });
}


function renderGyroscopeChart(data) {

    destroyChart(
        gyroscopeChart
    );

    const labels =
        data.map(
            (_, index) => index + 1
        );

    const pointRadius =
        data.length > 80 ? 0 : 2;

    const datasets = [

        {

            label: "Gyroscope X",

            data:
                extractAxisSeries(data, "gyro_x", false),

            borderColor:
                "#7c3aed",

            backgroundColor:
                "#7c3aed",

            pointBackgroundColor:
                "#7c3aed",

            pointBorderColor:
                "#ffffff",

            pointRadius,

            pointHoverRadius: 5,

            spanGaps: true,

            borderWidth: 2,

            fill: false
        },


        {

            label: "Gyroscope Y",

            data:
                extractAxisSeries(data, "gyro_y", false),

            borderColor:
                "#db2777",

            backgroundColor:
                "#db2777",

            pointBackgroundColor:
                "#db2777",

            pointBorderColor:
                "#ffffff",

            pointRadius,

            pointHoverRadius: 5,

            spanGaps: true,

            borderWidth: 2,

            fill: false
        },


        {

            label: "Gyroscope Z",

            data:
                extractAxisSeries(data, "gyro_z", false),

            borderColor:
                "#0891b2",

            backgroundColor:
                "#0891b2",

            pointBackgroundColor:
                "#0891b2",

            pointBorderColor:
                "#ffffff",

            pointRadius,

            pointHoverRadius: 5,

            spanGaps: true,

            borderWidth: 2,

            fill: false
        }

    ];

    const context =
        $("gyroscopeChart")
            .getContext("2d");

    gyroscopeChart =
        new Chart(
            context,
            {

                type: "line",

                data: {
                    labels,
                    datasets
                },

                options:
                    commonChartOptions(
                        "Gyroscope"
                    )
            }
        );
}
/* ============================================================
   RUN CNN SCREENING
============================================================ */

async function runScreening() {

    if (!currentPatientId) {

        showMessage(
            "Load a patient before running screening.",
            "error"
        );

        return;
    }

    const button =
        $("screenButton");

    button.disabled = true;

    button.innerHTML =
        "<span>⏳</span> Running CNN Screening...";

    $("modelStatus").textContent =
        "PROCESSING";

    try {

        const result =
            await apiRequest(
                `/prediction/predict-from-sensors/${encodeURIComponent(currentPatientId)}`,
                {
                    method: "POST"
                }
            );

        displayPrediction(result);

        await loadPredictionHistory();

        refreshAlertsAndReport();

        showMessage(
            "CNN screening completed successfully.",
            "success"
        );

    } catch (error) {

        console.error(error);

        $("modelStatus").textContent =
            "ERROR";

        showMessage(
            error.message ||
            "CNN prediction failed.",
            "error"
        );

    } finally {

        button.disabled = false;

        button.innerHTML =
            "<span>▶</span> Run CNN Screening";
    }
}


/* ============================================================
   DISPLAY PREDICTION
============================================================ */

function displayPrediction(result) {

    latestCnnResult = result;

    const condition =
        result.predicted_condition ??
        "--";

    const probability =
        Number(result.probability);

    const threshold =
        Number(result.threshold);

    const samples =
        result.samples_used ??
        result.window_size ??
        "--";

    const predictionId =
        result.id ??
        "--";

    const predictedLabel =
        Number(result.predicted_label);

    const probValid =
        Number.isFinite(probability);

    const probabilityPercent =
        probValid
            ? Math.max(0, Math.min(1, probability)) * 100
            : null;

    const thresholdPercent =
        Number.isFinite(threshold)
            ? threshold * 100
            : null;

    const healthy =
        predictedLabel === 0;

    /* -----------------------------------------
       Main result
    ----------------------------------------- */

    $("screeningResult").innerHTML = `

        <div class="result-content">

            <span
                class="result-status ${healthy ? "healthy" : "alert"}"
            >
                ● SCREENING RESULT
            </span>

            <h3 class="result-title">
                ${escapeHtml(condition)}
            </h3>

            <p class="result-subtitle">
                Binary CNN (Healthy vs Parkinson's) · ${escapeHtml(String(samples))} sensor samples
            </p>

            <div class="result-metrics">

                <div class="result-metric">

                    <span>
                        Parkinson's Score
                    </span>

                    <strong>
                        ${probabilityPercent !== null ? probabilityPercent.toFixed(2) + "%" : "N/A"}
                    </strong>

                </div>


                <div class="result-metric">

                    <span>
                        Threshold
                    </span>

                    <strong>
                        ${
                            Number.isFinite(thresholdPercent)
                                ? thresholdPercent.toFixed(0) + "%"
                                : "--"
                        }
                    </strong>

                </div>


                <div class="result-metric">

                    <span>
                        Calibration Status
                    </span>

                    <strong>
                        Uncalibrated · Requires clinical assessment
                    </strong>

                </div>

            </div>

        </div>
    `;


    /* -----------------------------------------
       Gauge
    ----------------------------------------- */

    const gauge =
        $("probabilityGauge");

    const gaugePct =
        probabilityPercent !== null ? probabilityPercent : 0;

    gauge.style.setProperty(
        "--gauge-value",
        `${gaugePct * 3.6}deg`
    );

    $("gaugeProbability").textContent =
        probabilityPercent !== null ? `${probabilityPercent.toFixed(2)}%` : "N/A";

    $("predictionCondition").textContent =
        condition;

    $("predictionThreshold").textContent =
        Number.isFinite(threshold)
            ? threshold.toFixed(2)
            : "--";

    $("predictionSamples").textContent =
        samples;

    $("predictionId").textContent =
        predictionId;

    $("modelStatus").textContent =
        "COMPLETED";
}


function clearPredictionDashboard() {

    $("screeningResult").innerHTML = `
        <div class="result-placeholder">
            <h3>Screening not yet executed</h3>
            <p>Load a patient and run the CNN screening to generate a prediction.</p>
        </div>
    `;

    const gauge = $("probabilityGauge");
    if (gauge) {
        gauge.style.setProperty("--gauge-value", "0deg");
    }

    $("gaugeProbability").textContent = "--";
    $("predictionCondition").textContent = "--";
    $("predictionThreshold").textContent = "--";
    $("predictionSamples").textContent = "--";
    $("predictionId").textContent = "--";
    $("modelStatus").textContent = "READY";
}


/* ============================================================
   PREDICTION HISTORY
============================================================ */

async function loadPredictionHistory() {

    if (!currentPatientId) {
        return;
    }

    try {

        const results =
            await apiRequest(
                `/prediction/results/${encodeURIComponent(currentPatientId)}`
            );

        if (!Array.isArray(results)) {

            throw new Error(
                "Invalid prediction history response."
            );
        }

        if (results.length > 0 && !latestCnnResult) {
            displayPrediction(results[0]);
        }

        renderPredictionHistory(results);

    } catch (error) {

        console.error(
            "Prediction history error:",
            error
        );
    }
}


/* ============================================================
   RENDER HISTORY
============================================================ */

function renderLongitudinalTrendChart(results) {
    destroyChart(longitudinalTrendChart);
    if (!$("longitudinalTrendChart") || typeof Chart === "undefined") {
        longitudinalTrendChart = null;
        return;
    }
    const ordered = Array.isArray(results) ? [...results].reverse() : [];
    if (ordered.length === 0) {
        longitudinalTrendChart = null;
        return;
    }

    const labels = ordered.map(r => r.created_at ? formatDate(r.created_at) : `#${r.id}`);
    const scores = ordered.map(r => Number((Number(r.probability) * 100).toFixed(2)));
    const thresholds = ordered.map(r => Number((Number(r.threshold ?? 0.7) * 100).toFixed(2)));

    const ctx = $("longitudinalTrendChart").getContext("2d");
    longitudinalTrendChart = new Chart(ctx, {
        type: "line",
        data: {
            labels,
            datasets: [
                {
                    label: "CNN Parkinson's Score (%)",
                    data: scores,
                    borderColor: "#2563eb",
                    backgroundColor: "rgba(37, 99, 235, 0.12)",
                    fill: true,
                    tension: 0.25,
                    pointRadius: 3,
                },
                {
                    label: "Threshold (%)",
                    data: thresholds,
                    borderColor: "#ef4444",
                    borderDash: [5, 5],
                    pointRadius: 0,
                    fill: false,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { min: 0, max: 100, title: { display: true, text: "Score (%)" } },
            },
        },
    });
}


function renderPredictionHistory(results) {

    const table =
        $("predictionHistory");

    table.innerHTML = "";

    $("predictionCount").textContent =
        `${results.length} result${results.length === 1 ? "" : "s"}`;

    renderLongitudinalTrendChart(results);

    if (results.length === 0) {

        table.innerHTML = `

            <tr>

                <td
                    colspan="6"
                    class="empty-table"
                >
                    No predictions available for this patient.
                </td>

            </tr>
        `;

        return;
    }

    /*
       API returns newest first (created_at desc, id desc).
       Preserve API order without reversing.
    */

    const orderedResults =
        [...results];

    orderedResults.forEach(result => {

        const probability =
            Number(result.probability);

        const condition =
            result.predicted_condition ??
            "--";

        const label =
            Number(result.predicted_label);

        const conditionClass =
            label === 0
                ? "healthy"
                : "alert";

        const samplesCount =
            result.samples_used ?? result.window_size ?? "--";

        const row =
            document.createElement("tr");

        row.innerHTML = `

            <td>
                #${escapeHtml(String(result.id ?? "--"))}
            </td>

            <td class="probability-cell">

                ${
                    Number.isFinite(probability)
                        ? (probability * 100).toFixed(2) + "%"
                        : "--"
                }

            </td>

            <td>

                <span
                    class="condition-pill ${conditionClass}"
                >
                    ${escapeHtml(condition)}
                </span>

            </td>

            <td>
                ${
                    Number.isFinite(Number(result.threshold))
                        ? Number(result.threshold).toFixed(2)
                        : "--"
                }
            </td>

            <td>
                ${escapeHtml(String(samplesCount))}
            </td>

            <td>
                ${formatDate(result.created_at)}
            </td>
        `;

        table.appendChild(row);
    });
}


/* ============================================================
   CLEAR SENSOR DASHBOARD
============================================================ */

function clearSensorDashboard() {

    $("sensorCount").textContent = "0";

    $("heartRate").textContent = "--";

    $("spo2").textContent = "--";

    $("acceleration").textContent = "--";

    $("gyroscope").textContent = "--";

    $("avgHeartRate").textContent = "--";

    $("hrRange").textContent = "--";

    $("avgSpo2").textContent = "--";

    $("movementIntensity").textContent = "--";

    if ($("deviceConnectionStatus")) {
        $("deviceConnectionStatus").textContent = "Simulated stream · Hardware pending";
    }
    if ($("deviceSamplingRate")) {
        $("deviceSamplingRate").textContent = "--";
    }
    if ($("deviceLastSampleTime")) {
        $("deviceLastSampleTime").textContent = "--";
    }
    if ($("patientSteps")) {
        $("patientSteps").textContent = "-- steps";
    }
    if ($("patientActivityMeta")) {
        $("patientActivityMeta").textContent = "Distance: -- · Mode: --";
    }
    if ($("patientSkinTemp")) {
        $("patientSkinTemp").textContent = "-- °C · Sleep: --";
    }
    if ($("patientMedicalIdMeta")) {
        $("patientMedicalIdMeta").textContent = "Emergency ID: --";
    }

    [
        "accelXBar",
        "accelYBar",
        "accelZBar",
        "gyroXBar",
        "gyroYBar",
        "gyroZBar"
    ].forEach(id => {

        $(id).style.width = "0%";

    });

    destroyChart(heartRateChart);
    destroyChart(spo2Chart);
    destroyChart(accelerometerChart);
    destroyChart(gyroscopeChart);
    destroyChart(tremorSpectrumChart);

    heartRateChart = null;
    spo2Chart = null;
    accelerometerChart = null;
    gyroscopeChart = null;
    tremorSpectrumChart = null;
    if ($("dominantTremorFreq")) {
        $("dominantTremorFreq").textContent = "Peak: -- Hz";
    }
}


/* ============================================================
   DATE FORMAT
============================================================ */

function formatDate(timestamp) {

    if (!timestamp) {
        return "--";
    }

    const date =
        new Date(timestamp);

    if (Number.isNaN(date.getTime())) {
        return "--";
    }

    return date.toLocaleString(
        undefined,
        {
            year: "numeric",
            month: "short",
            day: "numeric",
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit"
        }
    );
}


/* ============================================================
   CURRENT TIME
============================================================ */

function updateClock() {

    $("currentTime").textContent =
        new Date().toLocaleTimeString(
            undefined,
            {
                hour: "2-digit",
                minute: "2-digit",
                second: "2-digit"
            }
        );
}


function updateLastUpdated() {

    $("lastUpdated").textContent =
        `Last update: ${new Date().toLocaleTimeString()}`;
}


/* ============================================================
   ESCAPE HTML
============================================================ */

function escapeHtml(value) {

    return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}


/* ============================================================
   ENTER KEY FOR PATIENT
============================================================ */

$("patientId").addEventListener(
    "keydown",
    event => {

        if (event.key === "Enter") {
            loadPatient();
        }
    }
);
// ============================================================
// XGBOOST MULTICLASS SCREENING
// ============================================================

const XGB_CLASS_ORDER = [
    "Healthy",
    "Parkinson's",
    "Essential Tremor",
    "Atypical Parkinsonism",
    "Multiple Sclerosis",
    "Other Movement Disorders"
];


async function loadXGBoostStatus() {

    const status =
        $("xgbModelStatus");

    const button =
        $("xgbScreenButton");

    try {

        const result =
            await apiRequest(
                "/prediction/xgboost/status"
            );

        const loaded =
            result.model_loaded === true;

        status.textContent =
            loaded
                ? "MODEL READY"
                : "MODEL UNAVAILABLE";

        status.style.color =
            loaded
                ? "#16a34a"
                : "#dc2626";

        button.disabled =
            !loaded;

    } catch (error) {

        console.error(
            "XGBoost status error:",
            error
        );

        status.textContent =
            "STATUS UNAVAILABLE";

        button.disabled = true;
    }
}


async function runXGBoostScreening() {

    if (!currentPatientId) {

        showMessage(
            "Load a patient before screening.",
            "error"
        );

        return;
    }

    const button =
        $("xgbScreenButton");

    button.disabled = true;

    button.textContent =
        "Running XGBoost...";

    $("xgbResult").textContent =
        "Processing movement data...";

    try {

        const result =
            await apiRequest(
                `/prediction/xgboost/predict-from-sensors/${encodeURIComponent(currentPatientId)}`,
                {
                    method: "POST"
                }
            );

        displayXGBoostPrediction(result);

        await loadXGBoost3ClassSummary(currentPatientId);
        await loadStressSleepSummary(currentPatientId);

        await loadXGBoostHistory();

        refreshAlertsAndReport();

        showMessage(
            "XGBoost research screening completed.",
            "success"
        );

    } catch (error) {

        console.error(
            "XGBoost prediction error:",
            error
        );

        $("xgbResult").textContent =
            error.message ||
            "XGBoost screening failed.";

        showMessage(
            error.message ||
            "XGBoost screening failed.",
            "error"
        );

    } finally {

        button.disabled = false;

        button.textContent =
            "Run XGBoost Screening";
    }
}


async function loadXGBoost3ClassSummary(patientId) {
    if (!patientId || !$("xgb3ClassSummary")) return;
    if (!Array.isArray(sensorData) || sensorData.length < 512) {
        $("xgb3ClassSummary").innerHTML = '<p class="xgb-muted">Requires 512 continuous 100 Hz samples.</p>';
        return;
    }
    try {
        const res3 = await apiRequest(
            `/prediction/xgboost/predict-3class-from-sensors/${encodeURIComponent(patientId)}`,
            { method: "POST" }
        );
        const probs = res3.class_probabilities || {};
        const order3 = ["Healthy", "Parkinson's", "Non-PD Movement Disorders"];
        const bars = order3.map(cls => {
            const val = Number(probs[cls]);
            const pct = Number.isFinite(val) ? (val * 100).toFixed(1) : "N/A";
            const w = Number.isFinite(val) ? Math.max(0, Math.min(100, val * 100)).toFixed(1) : "0";
            return `
                <div class="xgb-prob-row" style="margin-bottom:8px;">
                    <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:3px;"><span>${escapeHtml(cls)}</span><strong>${pct}%</strong></div>
                    <div class="xgb-progress-track"><div class="xgb-progress-fill" style="width:${w}%"></div></div>
                </div>
            `;
        }).join("");
        $("xgb3ClassSummary").innerHTML = `
            <p style="margin:0 0 8px 0;font-size:13px;">Top 3-Class Output: <strong>${escapeHtml(res3.predicted_condition || "--")}</strong> <small>(${escapeHtml(res3.model_name || "3-Class")})</small></p>
            ${bars}
        `;
    } catch (error) {
        $("xgb3ClassSummary").innerHTML = `<p class="xgb-muted">${escapeHtml(error.message || "3-class window not ready.")}</p>`;
    }
}


async function loadStressSleepSummary(patientId) {
    if (!patientId || !$("stressSleepSummary")) return;
    try {
        const res = await apiRequest(
            `/prediction/xgboost/stress-sleep/${encodeURIComponent(patientId)}`
        );
        const probs = res.class_probabilities || {};
        const order = ["Relaxation", "Physical Stress", "Cognitive Stress", "Emotional Stress"];
        const bars = order.map(cls => {
            const val = Number(probs[cls]);
            const pct = Number.isFinite(val) ? (val * 100).toFixed(1) : "N/A";
            const w = Number.isFinite(val) ? Math.max(0, Math.min(100, val * 100)).toFixed(1) : "0";
            return `
                <div class="xgb-prob-row" style="margin-bottom:6px;">
                    <div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:2px;"><span>${escapeHtml(cls)}</span><strong>${pct}%</strong></div>
                    <div class="xgb-progress-track"><div class="xgb-progress-fill" style="width:${w}%;background:#059669;"></div></div>
                </div>
            `;
        }).join("");
        const m = res.metrics || {};
        const neuro = Array.isArray(res.neuro_conditions) ? res.neuro_conditions : [];
        const neuroCards = neuro.length ? `
            <div style="margin-top:10px;padding-top:10px;border-top:1px solid #a7f3d0;">
                <strong style="font-size:11.5px;letter-spacing:0.04em;color:#065f46;">6-NEUROLOGICAL CONDITION RISK &amp; SAFETY PROXY</strong>
                <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:6px;margin-top:6px;">
                    ${neuro.map(item => {
                        const lvl = item.level || "Low";
                        const bg = lvl === "Elevated" ? "#fee2e2" : (lvl === "Moderate" ? "#fef3c7" : "#ffffff");
                        const fg = lvl === "Elevated" ? "#991b1b" : (lvl === "Moderate" ? "#92400e" : "#065f46");
                        return `<div style="padding:7px 9px;border-radius:8px;border:1px solid #d1fae5;background:${bg};font-size:12px;">
                            <div style="display:flex;justify-content:space-between;align-items:center;"><strong>${escapeHtml(item.condition)}</strong><span style="font-weight:700;color:${fg};">${escapeHtml(lvl)}</span></div>
                            <div style="font-size:11px;color:#475569;margin-top:2px;">${escapeHtml(item.detail || "")}</div>
                        </div>`;
                    }).join("")}
                </div>
            </div>` : "";
        $("stressSleepSummary").innerHTML = `
            <div style="display:flex;flex-wrap:wrap;gap:12px;margin-bottom:8px;font-size:13px;">
                <span>Stress State: <strong>${escapeHtml(res.predicted_stress_state || "--")}</strong></span>
                <span>Sleep Restfulness: <strong>${res.sleep_restfulness_score ?? "--"}/100</strong> (${escapeHtml(res.sleep_state_summary || "--")})</span>
            </div>
            <div style="font-size:11.5px;color:#475569;margin-bottom:8px;">
                HR: ${m.mean_hr_bpm ?? "--"} bpm · SpO₂: ${m.mean_spo2_pct ?? "--"}% · Skin Temp: ${m.mean_skin_temp_c ?? "--"} °C · Window: ${escapeHtml(m.window_shape || "150 x 7")}
            </div>
            ${bars}
            ${neuroCards}
        `;
    } catch (error) {
        $("stressSleepSummary").innerHTML = `<p class="xgb-muted">${escapeHtml(error.message || "Stress & sleep screening unavailable.")}</p>`;
    }
}


function displayXGBoostPrediction(result) {

    latestXgbResult = result;

    $("xgbResult").innerHTML = `
        <span class="xgb-label">PREDICTED CLASS</span>
        <h3>${escapeHtml(result.predicted_condition || "--")}</h3>
        <p>Research model output — not a clinical diagnosis.</p>
    `;

    const probabilities =
        result.class_probabilities || {};

    $("xgbProbabilities").innerHTML =
        XGB_CLASS_ORDER.map(className => {

            const raw =
                probabilities[className];

            const value =
                raw === undefined ||
                raw === null ||
                raw === "" ||
                typeof raw === "boolean"
                    ? null
                    : Number(raw);

            const valid =
                value !== null &&
                Number.isFinite(value);

            const percentage =
                valid
                    ? Math.max(
                        0,
                        Math.min(1, value)
                    ) * 100
                    : 0;

            const displayValue =
                valid
                    ? `${percentage.toFixed(2)}%`
                    : "N/A";

            return `
                <div class="xgb-probability-row">

                    <div class="xgb-probability-heading">

                        <span>
                            ${escapeHtml(className)}
                        </span>

                        <strong>
                            ${displayValue}
                        </strong>

                    </div>

                    <div class="xgb-progress-track">

                        <div
                            class="xgb-progress-fill${valid ? "" : " unavailable"}"
                            style="width:${percentage}%"
                        ></div>

                    </div>

                </div>
            `;

        }).join("");

    $("xgbModelName").textContent =
        result.model_name || "--";

    $("xgbModelVersion").textContent =
        result.model_version || "--";

    $("xgbFeatureCount").textContent =
        result.feature_count ?? "96";

    $("xgbPredictionId").textContent =
        result.id ?? "--";
}


async function loadXGBoostHistory() {

    if (!currentPatientId) {
        return;
    }

    try {

        const results =
            await apiRequest(
                `/prediction/xgboost/results/${encodeURIComponent(currentPatientId)}`
            );

        if (!Array.isArray(results)) {

            throw new Error(
                "Invalid XGBoost history response."
            );
        }

        if (results.length > 0 && !latestXgbResult) {
            displayXGBoostPrediction(results[0]);
        }

        renderXGBoostHistory(results);

    } catch (error) {

        console.error(
            "XGBoost history error:",
            error
        );
    }
}


function renderXGBoostHistory(results) {

    const table =
        $("xgbPredictionHistory");

    $("xgbHistoryCount").textContent =
        `${results.length} result${results.length === 1 ? "" : "s"}`;

    if (!results.length) {

        table.innerHTML = `
            <tr>
                <td colspan="4" class="empty-table">
                    No XGBoost predictions available.
                </td>
            </tr>
        `;

        return;
    }

    // Backend returns newest first (created_at desc, id desc).
    table.innerHTML =
        results.map(result => {

            const timestamp =
                result.created_at
                    ? formatDate(result.created_at)
                    : "--";

            return `
                <tr>
                    <td>#${escapeHtml(String(result.id ?? "--"))}</td>
                    <td>${escapeHtml(result.predicted_condition || "--")}</td>
                    <td>${escapeHtml(result.model_version || "--")}</td>
                    <td>${escapeHtml(timestamp)}</td>
                </tr>
            `;

        }).join("");
}


function clearXGBoostDashboard() {

    $("xgbResult").innerHTML =
        "<h3>No XGBoost prediction yet</h3><p>Load a patient and run screening.</p>";

    $("xgbProbabilities").innerHTML =
        '<p class="xgb-muted">Awaiting prediction.</p>';

    $("xgbModelName").textContent = "--";

    $("xgbModelVersion").textContent = "--";

    $("xgbFeatureCount").textContent = "--";

    $("xgbPredictionId").textContent = "--";

    $("xgbPredictionHistory").innerHTML = `
        <tr>
            <td colspan="4" class="empty-table">
                No XGBoost predictions available.
            </td>
        </tr>
    `;

    $("xgbHistoryCount").textContent =
        "0 results";
}


/* ============================================================
   BUTTON EVENTS
============================================================ */

$("loadPatientButton")
    .addEventListener(
        "click",
        loadPatient
    );


$("screenButton")
    .addEventListener(
        "click",
        runScreening
    );


$("xgbScreenButton").addEventListener(
    "click",
    runXGBoostScreening
);
/* ============================================================
   DEVICE STATUS, ALERTS & SCREENING REPORT (PHASE 4)
============================================================ */

function estimateSamplingHz(data) {
    if (!Array.isArray(data) || data.length < 2) {
        return null;
    }
    const diffs = [];
    for (let i = 1; i < data.length; i++) {
        const t1 = Date.parse(data[i - 1].timestamp);
        const t2 = Date.parse(data[i].timestamp);
        if (Number.isFinite(t1) && Number.isFinite(t2) && t2 > t1) {
            diffs.push((t2 - t1) / 1000);
        }
    }
    if (!diffs.length) {
        return null;
    }
    diffs.sort((a, b) => a - b);
    const medianSec = diffs[Math.floor(diffs.length / 2)];
    return medianSec > 0 ? 1 / medianSec : null;
}


function updateDeviceStatus(data) {
    const latest = data[data.length - 1];
    const hz = estimateSamplingHz(data);
    const mlReady = data.length >= 512 && hz !== null && hz >= 80 && hz <= 125;

    if ($("deviceConnectionStatus")) {
        $("deviceConnectionStatus").textContent = mlReady
            ? "Simulated stream · 100 Hz window ready"
            : "Simulated stream · Hardware pending";
    }
    if ($("deviceSamplingRate")) {
        $("deviceSamplingRate").textContent = hz !== null
            ? `${hz.toFixed(1)} Hz (${data.length}/512 samples)`
            : `${data.length}/512 samples`;
    }
    if ($("deviceLastSampleTime")) {
        $("deviceLastSampleTime").textContent = latest?.timestamp
            ? formatDate(latest.timestamp)
            : "--";
    }
    if ($("patientSteps") && $("patientActivityMeta")) {
        const hasSteps = latest?.step_count !== null && latest?.step_count !== undefined && Number.isFinite(Number(latest.step_count));
        const hasDist = latest?.distance_meters !== null && latest?.distance_meters !== undefined && Number.isFinite(Number(latest.distance_meters));
        const steps = Number(latest?.step_count);
        const distM = Number(latest?.distance_meters);
        const mode = latest?.activity_mode ? String(latest.activity_mode).toUpperCase() : "--";
        $("patientSteps").textContent = hasSteps ? `${steps.toLocaleString()} steps` : "-- steps";
        const distStr = hasDist
            ? (distM >= 1000 ? `${(distM / 1000).toFixed(2)} km` : `${distM.toFixed(0)} m`)
            : "--";
        $("patientActivityMeta").textContent = `Distance: ${distStr} · Mode: ${mode}`;
    }
    if ($("patientSkinTemp") && $("patientMedicalIdMeta")) {
        const hasTemp = latest?.skin_temp_c !== null && latest?.skin_temp_c !== undefined && Number.isFinite(Number(latest.skin_temp_c));
        const tempC = Number(latest?.skin_temp_c);
        const sleepStr = latest?.sleep_state ? String(latest.sleep_state).replace(/_/g, " ") : "--";
        const tempStr = hasTemp ? `${tempC.toFixed(1)} °C` : "-- °C";
        $("patientSkinTemp").textContent = `${tempStr} · Sleep: ${sleepStr}`;
        const medFlag = latest?.medication_taken ? " · Meds Logged ✓" : "";
        $("patientMedicalIdMeta").textContent = `ID: ${currentPatientProfile?.patient_id || "--"} (${currentPatientProfile?.name || "--"})${medFlag}`;
    }
}


function stopInferencePolling() {
    if (inferencePollTimer !== null) {
        clearInterval(inferencePollTimer);
        inferencePollTimer = null;
    }
}


function startInferencePolling(patientId) {
    stopInferencePolling();
    if (!patientId) return;
    inferencePollTimer = setInterval(async () => {
        if (!authToken || currentPatientId !== patientId) {
            stopInferencePolling();
            return;
        }
        await loadInferenceStatus(patientId);
        await loadBackendAlerts(patientId);
        await loadPatientLocation(patientId);
        await loadPersonalBaseline(patientId);
        refreshAlertsAndReport();
    }, 30000);
}


async function loadInferenceStatus(patientId) {
    if (!patientId) return;
    try {
        const statusData = await apiRequest(
            `/inference/status/${encodeURIComponent(patientId)}`
        );
        latestInferenceStatus = statusData;
        if ($("autoInferenceStatus")) {
            if (statusData.window_ready) {
                const hz = Number.isFinite(Number(statusData.estimated_hz))
                    ? ` · ${Number(statusData.estimated_hz).toFixed(1)} Hz`
                    : "";
                $("autoInferenceStatus").textContent = `Auto-Inference Active${hz}`;
            } else {
                $("autoInferenceStatus").textContent = `Pending (${statusData.samples_count}/512)`;
            }
        }
        if ($("deviceSamplingRate") && Number.isFinite(Number(statusData.estimated_hz))) {
            $("deviceSamplingRate").textContent = `${Number(statusData.estimated_hz).toFixed(1)} Hz`;
        }
        if ($("signalQualityStatus")) {
            const sqiScore = Number(statusData.signal_quality_score ?? 0);
            const sqiLabel = statusData.signal_quality_label || "--";
            $("signalQualityStatus").textContent = `Signal Quality: ${sqiScore}% (${sqiLabel})`;
        }
        if ($("motorSymptomStatus")) {
            const mp = statusData.motor_symptom_profile || {};
            const pat = mp.dominant_motor_pattern || "--";
            const tSc = Number.isFinite(Number(mp.tremor_score)) ? Number(mp.tremor_score).toFixed(2) : "--";
            const dSc = Number.isFinite(Number(mp.dyskinesia_score)) ? Number(mp.dyskinesia_score).toFixed(2) : "--";
            $("motorSymptomStatus").textContent = `Motor: ${pat} · Tremor: ${tSc} · Dyskinesia: ${dSc}`;
        }
        if ($("xaiFeaturesList")) {
            const feats = Array.isArray(statusData.xai_top_features) ? statusData.xai_top_features : [];
            $("xaiFeaturesList").innerHTML = feats.length
                ? feats.map(f => `<li><strong>${escapeHtml(f.description || f.channel)}</strong> — ${Number(f.share_pct).toFixed(1)}% band share</li>`).join("")
                : "<li>Awaiting 512-sample window analysis.</li>";
        }
        if ($("multiConditionGrid")) {
            const conds = Array.isArray(statusData.multi_condition_indicators)
                ? statusData.multi_condition_indicators
                : [];
            $("multiConditionGrid").innerHTML = conds.length
                ? conds.map(c => {
                    const st = String(c.status || "Low");
                    const bg = st === "Elevated" ? "#fee2e2" : st === "Watch" ? "#fef3c7" : "#dcfce7";
                    const fg = st === "Elevated" ? "#991b1b" : st === "Watch" ? "#92400e" : "#166534";
                    return `
                        <div style="padding:8px 10px;border-radius:8px;border:1px solid var(--border);background:#fff;">
                            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                                <strong style="font-size:12px;">${escapeHtml(c.name)}</strong>
                                <span style="font-size:11px;font-weight:700;padding:2px 7px;border-radius:999px;background:${bg};color:${fg};">${escapeHtml(st)}</span>
                            </div>
                            <small style="display:block;color:var(--muted,#64748b);font-size:11px;margin-top:3px;">${escapeHtml(c.detail || "")}</small>
                        </div>
                    `;
                }).join("")
                : '<p class="xgb-muted">Awaiting sensor window.</p>';
        }
    } catch (error) {
        console.error("Inference status error:", error);
    }
}


async function loadBackendAlerts(patientId) {
    if (!patientId) {
        backendAlerts = [];
        return;
    }
    try {
        const alerts = await apiRequest(
            `/alerts/${encodeURIComponent(patientId)}?limit=20`
        );
        backendAlerts = Array.isArray(alerts) ? alerts : [];
    } catch (error) {
        console.error("Backend alerts error:", error);
        backendAlerts = [];
    }
}


async function acknowledgeBackendAlert(alertId) {
    if (!alertId) return;
    try {
        await apiRequest(`/alerts/${encodeURIComponent(alertId)}/acknowledge`, {
            method: "POST",
        });
        if (currentPatientId) {
            await loadBackendAlerts(currentPatientId);
            refreshAlertsAndReport();
        }
    } catch (error) {
        console.error("Acknowledge alert error:", error);
    }
}


async function loadPersonalBaseline(patientId) {
    if (!patientId || !$("personalBaselineStatus")) return;
    try {
        const data = await apiRequest(`/baseline/${encodeURIComponent(patientId)}`);
        const profiles = Array.isArray(data?.profiles) ? data.profiles : [];
        if (!profiles.length) {
            $("personalBaselineStatus").textContent = `Baseline: 0/${data.min_windows_required || 5} windows`;
            return;
        }
        const primary = profiles.find(p => p.baseline_locked) || profiles[0];
        if (primary.baseline_locked) {
            const z = Number.isFinite(Number(primary.last_deviation_score))
                ? ` · Dev z=${Number(primary.last_deviation_score).toFixed(2)}`
                : "";
            $("personalBaselineStatus").textContent = `Baseline: Calibrated (${primary.activity_mode})${z}`;
        } else {
            $("personalBaselineStatus").textContent =
                `Baseline: Calibrating (${primary.activity_mode} ${primary.sample_windows_count}/${data.min_windows_required || 5})`;
        }
    } catch (error) {
        console.error("Personal baseline load error:", error);
    }
}


async function loadPatientLocation(patientId) {
    if (!patientId) return;
    try {
        const loc = await apiRequest(
            `/api/sensor-data/location/${encodeURIComponent(patientId)}`
        );
        if ($("patientGpsCoords") && $("patientGpsMeta") && $("patientMapLink")) {
            if (loc.has_fix) {
                $("patientGpsCoords").textContent = `${Number(loc.latitude).toFixed(5)}, ${Number(loc.longitude).toFixed(5)}`;
                const evt = loc.event_flag ? `Event: ${loc.event_flag.toUpperCase()} · ` : "";
                $("patientGpsMeta").textContent = `${evt}${formatDate(loc.timestamp)}`;
                $("patientMapLink").href = loc.map_url || "#";
                $("patientMapLink").hidden = false;
            } else {
                $("patientGpsCoords").textContent = "No GPS fix yet";
                $("patientGpsMeta").textContent = "Awaiting outdoor/event GPS lock";
                $("patientMapLink").hidden = true;
            }
        }
    } catch (error) {
        console.error("Location load error:", error);
    }
}


function clearAlertsAndReport() {
    if ($("autoInferenceStatus")) {
        $("autoInferenceStatus").textContent = "--";
    }
    if ($("signalQualityStatus")) {
        $("signalQualityStatus").textContent = "SQI: --";
    }
    if ($("personalBaselineStatus")) {
        $("personalBaselineStatus").textContent = "Baseline: --";
    }
    if ($("motorSymptomStatus")) {
        $("motorSymptomStatus").textContent = "Motor Pattern: --";
    }
    if ($("xaiFeaturesList")) {
        $("xaiFeaturesList").innerHTML = "<li>Awaiting 512-sample window analysis.</li>";
    }
    if ($("multiConditionGrid")) {
        $("multiConditionGrid").innerHTML = '<p class="xgb-muted">Awaiting sensor window.</p>';
    }
    if ($("doctorNotesInput")) {
        $("doctorNotesInput").value = "";
    }
    destroyChart(longitudinalTrendChart);
    longitudinalTrendChart = null;
    if ($("patientGpsCoords")) {
        $("patientGpsCoords").textContent = "No GPS fix yet";
    }
    if ($("patientGpsMeta")) {
        $("patientGpsMeta").textContent = "--";
    }
    if ($("patientMapLink")) {
        $("patientMapLink").hidden = true;
    }
    if ($("notificationsList")) {
        $("notificationsList").innerHTML = `
            <li class="notification-item info">
                Load a patient to review sensor bounds and screening flags.
            </li>
        `;
    }
    if ($("notificationCount")) {
        $("notificationCount").textContent = "0 alerts";
    }
    if ($("reportPreview")) {
        $("reportPreview").textContent =
            "Load a patient to generate a non-diagnostic screening summary report.";
    }
    if ($("downloadReportButton")) {
        $("downloadReportButton").disabled = true;
    }
    if ($("printReportButton")) {
        $("printReportButton").disabled = true;
    }
}


function refreshAlertsAndReport() {
    if (!currentPatientProfile) {
        clearAlertsAndReport();
        return;
    }

    const alerts = [];

    if (sensorData.length === 0) {
        alerts.push({
            level: "warning",
            text: "No sensor readings available for this patient yet.",
        });
    } else {
        const latest = sensorData[sensorData.length - 1];
        const hr = Number(latest.heart_rate);
        const spo2 = Number(latest.spo2);
        const hz = estimateSamplingHz(sensorData);

        if (Number.isFinite(hr) && (hr < 60 || hr > 100)) {
            alerts.push({
                level: "warning",
                text: `Latest heart rate (${hr.toFixed(1)} BPM) is outside the 60–100 BPM display range.`,
            });
        }
        if (Number.isFinite(spo2) && spo2 < 95) {
            alerts.push({
                level: "alert",
                text: `Latest SpO₂ (${spo2.toFixed(1)}%) is below the 95% display range.`,
            });
        }
        if (sensorData.length < 512) {
            alerts.push({
                level: "warning",
                text: `Only ${sensorData.length}/512 samples stored; 512 continuous 100 Hz samples are needed for ML inference.`,
            });
        } else if (hz !== null && (hz < 80 || hz > 125)) {
            alerts.push({
                level: "warning",
                text: `Estimated window sampling rate is ${hz.toFixed(1)} Hz; PADS-trained CNN/XGBoost models require 100 Hz (±20%).`,
            });
        }
    }

    if (latestCnnResult) {
        const p = Number(latestCnnResult.probability);
        if (Number(latestCnnResult.predicted_label) === 1) {
            alerts.push({
                level: "alert",
                text: `CNN screening flag: Parkinson's score ${(p * 100).toFixed(2)}% >= threshold ${Number(latestCnnResult.threshold).toFixed(2)} — requires clinical assessment.`,
            });
        } else if (Number.isFinite(p)) {
            alerts.push({
                level: "success",
                text: `Latest CNN screening: Healthy (score ${(p * 100).toFixed(2)}% < threshold ${Number(latestCnnResult.threshold).toFixed(2)}; uncalibrated research score).`,
            });
        }
    }

    if (latestXgbResult) {
        alerts.push({
            level: "info",
            text: `Latest 6-class XGBoost research output: ${latestXgbResult.predicted_condition} (experimental uncalibrated model).`,
        });
    }

    if (!alerts.length && !backendAlerts.length) {
        alerts.push({
            level: "success",
            text: "Latest simulated vitals are within display bounds and no screening flags are active.",
        });
    }

    const backendItemsHtml = backendAlerts.map(a => {
        const ackClass = a.acknowledged ? " acknowledged" : "";
        const ackBtn = a.acknowledged
            ? "<span>Acknowledged</span>"
            : `<button type="button" class="ack-button" data-alert-id="${escapeHtml(String(a.id))}">Acknowledge</button>`;
        return `<li class="notification-item ${escapeHtml(a.alert_level || "info")}${ackClass}"><span>${escapeHtml(a.message)}</span>${ackBtn}</li>`;
    });

    const localItemsHtml = alerts.map(
        a => `<li class="notification-item ${escapeHtml(a.level)}"><span>${escapeHtml(a.text)}</span></li>`
    );

    $("notificationsList").innerHTML = [...backendItemsHtml, ...localItemsHtml].join("");

    $("notificationsList").querySelectorAll(".ack-button").forEach(btn => {
        btn.addEventListener("click", () => {
            acknowledgeBackendAlert(btn.getAttribute("data-alert-id"));
        });
    });

    const unackedBackend = backendAlerts.filter(a => !a.acknowledged).length;
    const totalCount = backendAlerts.length + alerts.length;
    $("notificationCount").textContent = unackedBackend > 0
        ? `${unackedBackend} unread · ${totalCount} total`
        : `${totalCount} item${totalCount === 1 ? "" : "s"}`;

    $("reportPreview").textContent = buildScreeningReportText();
    $("downloadReportButton").disabled = false;
    $("printReportButton").disabled = false;
}


function buildScreeningReportText() {
    const p = currentPatientProfile;
    const latest = sensorData.length ? sensorData[sensorData.length - 1] : null;
    const hz = estimateSamplingHz(sensorData);
    const lines = [
        "NEUROSCREEN SCREENING SUMMARY REPORT (RESEARCH PROTOTYPE)",
        "==========================================================",
        `Generated UTC : ${new Date().toISOString()}`,
        `Viewer Role   : ${currentUser?.role || "--"} (${currentUser?.email || "--"})`,
        `Patient ID    : ${p?.patient_id ?? "--"}`,
        `Patient Name  : ${p?.name ?? "--"}`,
        `Age           : ${p?.age ?? "--"}`,
        "",
        "SENSOR SNAPSHOT (SIMULATED / HARDWARE PENDING)",
        "----------------------------------------------------------",
        `Samples Loaded: ${sensorData.length}`,
        `Est. Rate (Hz): ${hz !== null ? hz.toFixed(2) : "--"}`,
        `Latest Time   : ${latest?.timestamp || "--"}`,
        `Heart Rate    : ${latest ? number(latest.heart_rate, 1) + " BPM" : "--"}`,
        `SpO2          : ${latest ? number(latest.spo2, 1) + " %" : "--"}`,
        `Accelerometer : ${latest ? `${number(latest.accel_x)}, ${number(latest.accel_y)}, ${number(latest.accel_z)}` : "--"}`,
        `Gyroscope     : ${latest ? `${number(latest.gyro_x)}, ${number(latest.gyro_y)}, ${number(latest.gyro_z)}` : "--"}`,
        `Signal Quality: ${latestInferenceStatus ? `${latestInferenceStatus.signal_quality_score ?? "--"}% (${latestInferenceStatus.signal_quality_label ?? "--"})` : "--"}`,
    ];

    const notesText = $("doctorNotesInput")?.value?.trim();
    if (notesText) {
        lines.push(
            "",
            "CLINICIAN OBSERVATION NOTES",
            "----------------------------------------------------------",
            notesText
        );
    }

    lines.push(
        "",
        "BINARY CNN SCREENING (HEALTHY vs PARKINSON'S)",
        "----------------------------------------------------------"
    );

    if (latestCnnResult) {
        lines.push(
            `Result ID     : #${latestCnnResult.id ?? "--"}`,
            `Output        : ${latestCnnResult.predicted_condition ?? "--"}`,
            `Score (p)     : ${(Number(latestCnnResult.probability) * 100).toFixed(2)}% (uncalibrated)`,
            `Threshold     : ${Number(latestCnnResult.threshold).toFixed(2)}`,
            `Timestamp     : ${latestCnnResult.created_at ?? "--"}`
        );
    } else {
        lines.push("No CNN screening result available.");
    }

    lines.push(
        "",
        "SIX-CLASS XGBOOST RESEARCH MODEL (UNVALIDATED MULTICLASS)",
        "----------------------------------------------------------"
    );

    if (latestXgbResult) {
        lines.push(
            `Result ID     : #${latestXgbResult.id ?? "--"}`,
            `Top Class     : ${latestXgbResult.predicted_condition ?? "--"}`,
            `Model Version : ${latestXgbResult.model_version ?? "--"}`,
            `Calibrated    : No (research_only=true)`,
            `Timestamp     : ${latestXgbResult.created_at ?? "--"}`
        );
        const probs = latestXgbResult.class_probabilities || {};
        XGB_CLASS_ORDER.forEach(cls => {
            const v = Number(probs[cls]);
            lines.push(`  - ${cls.padEnd(25)}: ${Number.isFinite(v) ? (v * 100).toFixed(2) + "%" : "N/A"}`);
        });
    } else {
        lines.push("No XGBoost research prediction available.");
    }

    lines.push(
        "",
        "DISCLAIMER",
        "----------------------------------------------------------",
        "Research and screening prototype only. Not a clinically",
        "validated diagnostic device. Requires clinical assessment."
    );
    return lines.join("\n");
}


function downloadScreeningReport() {
    if (!currentPatientProfile) {
        return;
    }
    const text = buildScreeningReportText();
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `neuroscreen_report_${currentPatientProfile.patient_id}.txt`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
}


/* ============================================================
   AUTHENTICATION
============================================================ */

function showLogin() {

    document.body.classList.remove("authenticated");

    $("loginSection").hidden = false;

    $("accountBar").hidden = true;

    $("loginPassword").value = "";
}


function showDashboard(user) {

    currentUser = user;

    document.body.classList.add("authenticated");

    $("loginSection").hidden = true;

    $("accountBar").hidden = false;

    $("accountEmail").textContent =
        user.email || "Authenticated user";

    const roleBadge = $("accountRoleBadge");
    if (roleBadge) {
        const isPatient = user.role === "patient";
        roleBadge.textContent = isPatient ? "PATIENT" : "DOCTOR";
        roleBadge.classList.toggle("patient", isPatient);
    }

    if ($("doctorPatientControls")) {
        $("doctorPatientControls").hidden = user.role === "patient";
    }
    if ($("patientPortalBanner")) {
        $("patientPortalBanner").hidden = user.role !== "patient";
    }

    setApiStatus(
        "connected",
        "Authenticated with NeuroScreen backend"
    );
}


async function loadAuthorizedPatients(user) {
    try {
        const patients = await apiRequest("/api/patients");
        assignedPatients = Array.isArray(patients) ? patients : [];
    } catch (error) {
        console.error("Patient list error:", error);
        assignedPatients = [];
    }

    if (user.role === "patient") {
        const ownId = user.patient_id || assignedPatients[0]?.patient_id;
        if (ownId) {
            await loadPatient(ownId);
        } else {
            showMessage("No linked patient profile found for this account.", "error");
        }
        return;
    }

    const select = $("assignedPatientsSelect");
    if (select) {
        select.innerHTML = assignedPatients.length
            ? '<option value="">Select an assigned patient...</option>' +
              assignedPatients
                  .map(p => `<option value="${escapeHtml(p.patient_id)}">${escapeHtml(p.patient_id)} — ${escapeHtml(p.name)}</option>`)
                  .join("")
            : '<option value="">No assigned patients found</option>';
    }

    if (assignedPatients.length > 0) {
        await loadPatient(assignedPatients[0].patient_id);
    } else {
        showMessage("Signed in. No assigned patients found yet — enter a patient ID to check access.", "normal");
        $("patientId").focus();
    }
}


function resetDashboardState() {
    currentPatientId = null;
    currentPatientProfile = null;
    assignedPatients = [];
    sensorData = [];
    latestCnnResult = null;
    latestXgbResult = null;
    backendAlerts = [];
    latestInferenceStatus = null;
    stopInferencePolling();

    clearSensorDashboard();
    clearPredictionDashboard();
    clearXGBoostDashboard();
    clearAlertsAndReport();

    $("patientDisplay").textContent = "--";
    $("patientName").textContent = "--";
    $("patientAge").textContent = "--";
    $("predictionHistory").innerHTML = "";
    $("predictionCount").textContent = "0 results";
    if ($("patientId")) {
        $("patientId").value = "";
    }
    if ($("assignedPatientsSelect")) {
        $("assignedPatientsSelect").innerHTML = '<option value="">Select an assigned patient...</option>';
    }
}


function handleSessionExpired() {
    authToken = null;
    currentUser = null;
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    resetDashboardState();
    showLogin();
    $("loginMessage").textContent = "Session expired. Please sign in again.";
    setApiStatus("checking", "Session expired — sign in again");
}


async function login(event) {

    event.preventDefault();

    const button =
        $("loginButton");

    const message =
        $("loginMessage");

    const email =
        $("loginEmail").value.trim();

    const password =
        $("loginPassword").value;

    button.disabled = true;

    button.textContent =
        "Signing in...";

    message.textContent = "";

    try {

        const response =
            await fetch(`${API_BASE}/auth/login`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/x-www-form-urlencoded"
                },
                body: new URLSearchParams({
                    username: email,
                    password: password
                })
            });

        const result =
            await response.json();

        if (!response.ok) {

            throw new Error(
                result?.detail ||
                "Login failed."
            );
        }

        if (!result.access_token) {

            throw new Error(
                "The server did not return an access token."
            );
        }

        authToken =
            result.access_token;
        sessionStorage.setItem(TOKEN_STORAGE_KEY, authToken);

        const user =
            await apiRequest("/auth/me");

        showDashboard(user);

        await loadAuthorizedPatients(user);

    } catch (error) {

        authToken = null;
        currentUser = null;
        sessionStorage.removeItem(TOKEN_STORAGE_KEY);

        console.error(
            "Login error:",
            error
        );

        message.textContent =
            error.message ||
            "Unable to sign in.";

    } finally {

        button.disabled = false;

        button.textContent =
            "Sign In";
    }
}


function logout() {

    authToken = null;
    currentUser = null;
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);

    resetDashboardState();

    $("patientMessage").textContent =
        "Please sign in to continue.";

    $("loginMessage").textContent = "";

    showLogin();

    setApiStatus(
        "checking",
        "Sign in to access protected dashboard data"
    );
}


/* ============================================================
   INITIALIZATION
============================================================ */

$("loginForm").addEventListener(
    "submit",
    login
);

$("logoutButton").addEventListener(
    "click",
    logout
);

if ($("assignedPatientsSelect")) {
    $("assignedPatientsSelect").addEventListener("change", event => {
        const selectedId = event.target.value;
        if (selectedId) {
            loadPatient(selectedId);
        }
    });
}

if ($("accelCenterToggle")) {
    $("accelCenterToggle").addEventListener("click", () => {
        accelMeanCentered = !accelMeanCentered;
        $("accelCenterToggle").setAttribute("aria-pressed", String(accelMeanCentered));
        $("accelCenterToggle").textContent = accelMeanCentered
            ? "Show Raw Acceleration"
            : "Mean-Center Axes";
        if (sensorData.length > 0) {
            renderAccelerometerChart(sensorData);
        }
    });
}

if ($("downloadReportButton")) {
    $("downloadReportButton").addEventListener("click", downloadScreeningReport);
}

if ($("printReportButton")) {
    $("printReportButton").addEventListener("click", () => {
        if ($("reportPreview") && currentPatientProfile) {
            $("reportPreview").textContent = buildScreeningReportText();
        }
        window.print();
    });
}
if ($("doctorNotesInput")) {
    $("doctorNotesInput").addEventListener("input", () => {
        if ($("reportPreview") && currentPatientProfile) {
            $("reportPreview").textContent = buildScreeningReportText();
        }
    });
}


window.addEventListener("load", async () => {

    console.log(
        "NeuroScreen dashboard loaded."
    );

    updateClock();

    setInterval(
        updateClock,
        1000
    );

    showLogin();

    setApiStatus(
        "checking",
        "Checking NeuroScreen backend..."
    );

    try {

        await apiRequest("/auth/status");

        const savedToken = sessionStorage.getItem(TOKEN_STORAGE_KEY);
        if (savedToken) {
            authToken = savedToken;
            try {
                const user = await apiRequest("/auth/me");
                showDashboard(user);
                await loadAuthorizedPatients(user);
                return;
            } catch {
                authToken = null;
                currentUser = null;
                sessionStorage.removeItem(TOKEN_STORAGE_KEY);
            }
        }

        setApiStatus(
            "connected",
            "Backend available. Please sign in."
        );

    } catch (error) {

        console.error(
            "Backend connection failed:",
            error
        );

        setApiStatus(
            "offline",
            "Start the NeuroScreen FastAPI backend"
        );

        $("loginMessage").textContent =
            "Cannot reach the backend. Check that FastAPI is running on port 8000.";
    }
});