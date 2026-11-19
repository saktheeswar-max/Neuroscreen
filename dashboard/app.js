/* ============================================================
   NEUROSCREEN DASHBOARD
   Real API data only
============================================================ */

const API_BASE = "http://127.0.0.1:8000";

const SENSOR_LIMIT = 512;

let authToken = null;

let currentPatientId = null;
let sensorData = [];

let heartRateChart = null;
let spo2Chart = null;
let accelerometerChart = null;
let gyroscopeChart = null;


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

async function loadPatient() {

    const patientId =
        $("patientId").value.trim();

    if (!patientId) {

        showMessage(
            "Please enter a patient ID.",
            "error"
        );

        return;
    }

    const button =
        $("loadPatientButton");

    button.disabled = true;

    button.textContent = "Loading...";

    // Prevent data from the previously selected patient remaining visible.
    currentPatientId = null;
    sensorData = [];
    clearSensorDashboard();
    clearXGBoostDashboard();

    $("patientDisplay").textContent = "--";
    $("patientName").textContent = "--";
    $("patientAge").textContent = "--";

    $("predictionHistory").innerHTML = `
        <tr><td colspan="6" class="empty-table">Loading patient history...</td></tr>
    `;

    $("predictionCount").textContent = "0 predictions";

    $("screeningResult").innerHTML =
        "<p>Awaiting screening.</p>";

    $("modelStatus").textContent = "READY";

    $("xgbModelStatus").textContent = "CHECKING";

    try {

        const patient =
            await apiRequest(
                `/api/patients/${encodeURIComponent(patientId)}`
            );

        currentPatientId =
            patient.patient_id;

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

        updateLastUpdated();

    } catch (error) {

        currentPatientId = null;

        console.error(error);

        showMessage(
            error.message ||
            "Unable to load patient.",
            "error"
        );

        setApiStatus(
            "offline",
            "Unable to communicate with backend"
        );

    } finally {

        button.disabled = false;

        button.textContent = "Load Patient";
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
                `/api/sensor-data?patient_id=${encodeURIComponent(currentPatientId)}&limit=${SENSOR_LIMIT}`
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

    const values =
        data.map(
            row => Number(row.heart_rate)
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

                            pointBackgroundColor:
                                "#dc2626",

                            pointBorderColor:
                                "#ffffff",

                            pointRadius: 2,

                            pointHoverRadius: 6,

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

    const values =
        data.map(
            row => Number(row.spo2)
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

                            pointBackgroundColor:
                                "#0891b2",

                            pointBorderColor:
                                "#ffffff",

                            pointRadius: 2,

                            pointHoverRadius: 6,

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

function renderAccelerometerChart(data) {

    destroyChart(
        accelerometerChart
    );

    const labels =
        data.map(
            (_, index) => index + 1
        );

    const datasets = [

        {

            label: "Accelerometer X",

            data:
                data.map(
                    row => Number(row.accel_x)
                ),

            borderColor:
                "#2563eb",

            backgroundColor:
                "#2563eb",

            pointBackgroundColor:
                "#2563eb",

            pointBorderColor:
                "#ffffff",

            pointRadius: 2,

            pointHoverRadius: 6,

            borderWidth: 2,

            fill: false
        },


        {

            label: "Accelerometer Y",

            data:
                data.map(
                    row => Number(row.accel_y)
                ),

            borderColor:
                "#16a34a",

            backgroundColor:
                "#16a34a",

            pointBackgroundColor:
                "#16a34a",

            pointBorderColor:
                "#ffffff",

            pointRadius: 2,

            pointHoverRadius: 6,

            borderWidth: 2,

            fill: false
        },


        {

            label: "Accelerometer Z",

            data:
                data.map(
                    row => Number(row.accel_z)
                ),

            borderColor:
                "#dc2626",

            backgroundColor:
                "#dc2626",

            pointBackgroundColor:
                "#dc2626",

            pointBorderColor:
                "#ffffff",

            pointRadius: 2,

            pointHoverRadius: 6,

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
                        "Acceleration"
                    )
            }
        );
}


/* ============================================================
   GYROSCOPE CHART
============================================================ */

function renderGyroscopeChart(data) {

    destroyChart(
        gyroscopeChart
    );

    const labels =
        data.map(
            (_, index) => index + 1
        );

    const datasets = [

        {

            label: "Gyroscope X",

            data:
                data.map(
                    row => Number(row.gyro_x)
                ),

            borderColor:
                "#7c3aed",

            backgroundColor:
                "#7c3aed",

            pointBackgroundColor:
                "#7c3aed",

            pointBorderColor:
                "#ffffff",

            pointRadius: 2,

            pointHoverRadius: 6,

            borderWidth: 2,

            fill: false
        },


        {

            label: "Gyroscope Y",

            data:
                data.map(
                    row => Number(row.gyro_y)
                ),

            borderColor:
                "#db2777",

            backgroundColor:
                "#db2777",

            pointBackgroundColor:
                "#db2777",

            pointBorderColor:
                "#ffffff",

            pointRadius: 2,

            pointHoverRadius: 6,

            borderWidth: 2,

            fill: false
        },


        {

            label: "Gyroscope Z",

            data:
                data.map(
                    row => Number(row.gyro_z)
                ),

            borderColor:
                "#0891b2",

            backgroundColor:
                "#0891b2",

            pointBackgroundColor:
                "#0891b2",

            pointBorderColor:
                "#ffffff",

            pointRadius: 2,

            pointHoverRadius: 6,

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

    const condition =
        result.predicted_condition ??
        "--";

    const probability =
        Number(result.probability);

    const threshold =
        Number(result.threshold);

    const samples =
        result.samples_used ??
        "--";

    const predictionId =
        result.id ??
        "--";

    const predictedLabel =
        Number(result.predicted_label);

    const probabilityPercent =
        Number.isFinite(probability)
            ? probability * 100
            : 0;

    const thresholdPercent =
        Number.isFinite(threshold)
            ? threshold * 100
            : null;

    const confidence =
        predictedLabel === 1
            ? probability
            : 1 - probability;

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
                CNN classification from ${samples} sensor samples
            </p>

            <div class="result-metrics">

                <div class="result-metric">

                    <span>
                        Probability
                    </span>

                    <strong>
                        ${probabilityPercent.toFixed(2)}%
                    </strong>

                </div>


                <div class="result-metric">

                    <span>
                        Confidence
                    </span>

                    <strong>
                        ${(confidence * 100).toFixed(2)}%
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

            </div>

        </div>
    `;


    /* -----------------------------------------
       Gauge
    ----------------------------------------- */

    const gauge =
        $("probabilityGauge");

    gauge.style.setProperty(
        "--gauge-value",
        `${probabilityPercent * 3.6}deg`
    );

    $("gaugeProbability").textContent =
        `${probabilityPercent.toFixed(2)}%`;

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

function renderPredictionHistory(results) {

    const table =
        $("predictionHistory");

    table.innerHTML = "";

    $("predictionCount").textContent =
        `${results.length} result${results.length === 1 ? "" : "s"}`;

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
       Latest prediction first.
       We do not create or modify any results.
    */

    const orderedResults =
        [...results].reverse();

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
                ${escapeHtml(String(result.samples_used ?? "--"))}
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

    heartRateChart = null;
    spo2Chart = null;
    accelerometerChart = null;
    gyroscopeChart = null;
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

        await loadXGBoostHistory();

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


function displayXGBoostPrediction(result) {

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
                raw === ""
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
                            class="xgb-progress-fill"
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
        result.feature_count ?? "--";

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

    table.innerHTML =
        [...results].reverse().map(result => {

            const timestamp =
                result.created_at
                    ? new Date(result.created_at).toLocaleString()
                    : "--";

            return `
                <tr>
                    <td>${escapeHtml(String(result.id ?? "--"))}</td>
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
   AUTHENTICATION
============================================================ */

function showLogin() {

    document.body.classList.remove("authenticated");

    $("loginSection").hidden = false;

    $("accountBar").hidden = true;

    $("loginPassword").value = "";
}


function showDashboard(user) {

    document.body.classList.add("authenticated");

    $("loginSection").hidden = true;

    $("accountBar").hidden = false;

    $("accountEmail").textContent =
        user.email || "Authenticated user";

    setApiStatus(
        "connected",
        "Authenticated with NeuroScreen backend"
    );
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

        const user =
            await apiRequest("/auth/me");

        showDashboard(user);

        showMessage(
            "Signed in successfully. Enter a patient ID to continue.",
            "success"
        );

        $("patientId").focus();

    } catch (error) {

        authToken = null;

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

    currentPatientId = null;

    sensorData = [];

    clearSensorDashboard();

    $("patientDisplay").textContent = "--";

    $("patientName").textContent = "--";

    $("patientAge").textContent = "--";

    $("predictionHistory").innerHTML = "";

    $("predictionCount").textContent =
        "0 predictions";

    clearXGBoostDashboard();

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