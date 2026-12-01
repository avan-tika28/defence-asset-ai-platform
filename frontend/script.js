// Check demo login session
if (
    sessionStorage.getItem("defence_demo_authenticated") !== "true"
) {
    window.location.replace("login.html");
}
const API_URL = "http://127.0.0.1:8000";


// EQUIPMENT READINESS PREDICTION

const predictionForm = document.getElementById("prediction-form");
const predictionResult = document.getElementById("prediction-result");

predictionForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const button = predictionForm.querySelector("button");
    button.disabled = true;
    button.textContent = "Analyzing Equipment...";

    predictionResult.classList.remove("hidden");
    predictionResult.innerHTML = `
        <p>Analyzing equipment readiness and calculating risk...</p>
    `;

    try {
        const formData = new FormData(predictionForm);
        const equipmentData = Object.fromEntries(formData.entries());

        const numericFields = [
            "age_years",
            "operating_hours",
            "temperature_c",
            "maintenance_count",
            "days_since_maintenance",
            "failure_count",
            "inspection_score"
        ];

        numericFields.forEach((field) => {
            equipmentData[field] = Number(equipmentData[field]);
        });

        const response = await fetch(`${API_URL}/predict-readiness`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(equipmentData)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "Prediction failed.");
        }

        const probabilities = result.class_probabilities || {};

        const riskColors = {
            Low: "#22c55e",
            Medium: "#f59e0b",
            High: "#ef4444"
        };

        const riskColor = riskColors[result.risk_level] || "#94a3b8";

        const probabilityHTML = Object.entries(probabilities)
            .map(([label, value]) => {
                const percentage = Number(value) * 100;

                return `
                    <div class="prediction-probability">
                        <div class="probability-heading">
                            <span>${escapeHTML(label.replaceAll("_", " "))}</span>
                            <strong>${percentage.toFixed(2)}%</strong>
                        </div>
                        <div class="probability-track">
                            <div class="probability-fill"
                                 style="width: ${Math.min(100, Math.max(0, percentage))}%">
                            </div>
                        </div>
                    </div>
                `;
            }).join("");

        predictionResult.innerHTML = `
            <div class="prediction-result-card">

                <div class="prediction-result-header">
                    <div>
                        <h3>AI Readiness Assessment</h3>
                        <p>Equipment analysis completed successfully</p>
                    </div>
                    <span class="risk-badge"
                          style="background:${riskColor}20; color:${riskColor}; border:1px solid ${riskColor}60;">
                        ${escapeHTML(result.risk_level)} Risk
                    </span>
                </div>

                <div class="prediction-main-status">
                    <span>Predicted Readiness Status</span>
                    <h2>${escapeHTML(result.predicted_readiness_status)}</h2>
                </div>

                <div class="prediction-recommendation">
                    <strong>Recommended Action</strong>
                    <p>${escapeHTML(result.recommendation)}</p>
                </div>

                <div class="prediction-confidence">
                    <h4>Model Class Probabilities</h4>
                    ${probabilityHTML}
                </div>

                <p class="prediction-footer">
                    Educational prototype · Model-generated assessment
                </p>

            </div>
        `;

    } catch (error) {
        predictionResult.textContent = "Error: " + error.message;
    } finally {
        button.disabled = false;
        button.textContent = "Predict Readiness →";
    }
});



// AI KNOWLEDGE ASSISTANT

const assistantForm = document.getElementById("assistant-form");
const assistantResult = document.getElementById("assistant-result");

assistantForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const button = assistantForm.querySelector("button");
    const question = assistantForm.querySelector("input").value.trim();

    if (!question) return;

    button.disabled = true;
    button.textContent = "Thinking...";

    assistantResult.classList.remove("hidden");
    assistantResult.textContent = "Searching the knowledge base...";

    try {
        const response = await fetch(`${API_URL}/ask`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ question })
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "Assistant request failed.");
        }

        const sources = result.sources || [];

        assistantResult.innerHTML = `
            <h3>AI Assistant Response</h3>
            <p>${escapeHTML(result.answer)}</p>
            <p><strong>Sources:</strong> ${
                sources.length
                    ? sources.map(escapeHTML).join(", ")
                    : "No supporting documents found"
            }</p>
        `;

    } catch (error) {
        assistantResult.textContent = "Error: " + error.message;
    } finally {
        button.disabled = false;
        button.textContent = "Ask AI →";
    }
});


// SAFE TEXT DISPLAY

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, (character) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[character]);
}

// LOAD LIVE DASHBOARD STATISTICS

window.loadDashboardStats = async function () {
    try {
        const response = await fetch(`${API_URL}/stats`);

        if (!response.ok) {
            throw new Error("Unable to load dashboard statistics");
        }

        const stats = await response.json();

        document.getElementById("total-equipment").textContent =
            stats.total_equipment.toLocaleString();

        document.getElementById("ready-equipment").textContent =
            stats.ready.toLocaleString();

        document.getElementById("maintenance-equipment").textContent =
            stats.needs_maintenance.toLocaleString();

        document.getElementById("unavailable-equipment").textContent =
            stats.unavailable.toLocaleString();

        document.getElementById("total-maintenance").textContent =
            stats.total_maintenance_records.toLocaleString();

        document.getElementById("total-inventory").textContent =
            stats.total_inventory_records.toLocaleString();

        document.getElementById("available-parts").textContent =
            stats.total_available_parts.toLocaleString();

    } catch (error) {
        console.error("Dashboard statistics error:", error);

        document.querySelectorAll(".stats-grid .stat-card h2")
            .forEach(element => {
                element.textContent = "Unavailable";
            });
    }
};

// LOAD MAINTENANCE RECORDS

async function loadMaintenanceRecords() {

    const tableBody = document.getElementById("maintenance-table-body");
    const totalElement = document.getElementById("maintenance-total");

    try {

        const response = await fetch(`${API_URL}/maintenance`);

        if (!response.ok) {
            throw new Error("Unable to load maintenance records");
        }

        const data = await response.json();

        totalElement.textContent =
            data.total_records.toLocaleString();

        tableBody.innerHTML = data.maintenance_records.map(record => `
            <tr>
                <td>${escapeHTML(record.maintenance_id)}</td>
                <td>${escapeHTML(record.asset_id)}</td>
                <td>
                    <span class="maintenance-type">
                        ${escapeHTML(record.maintenance_type)}
                    </span>
                </td>
                <td>${escapeHTML(record.maintenance_date)}</td>
                <td>${Number(record.cost_units).toLocaleString("en-IN", {
                    minimumFractionDigits: 2,
                    maximumFractionDigits: 2
                })}</td>
                <td>${escapeHTML(record.duration_hours)}</td>
            </tr>
        `).join("");

    } catch (error) {

        console.error("Maintenance loading error:", error);

        totalElement.textContent = "Unavailable";

        tableBody.innerHTML = `
            <tr>
                <td colspan="6">Unable to load maintenance records.</td>
            </tr>
        `;
    }
}

loadMaintenanceRecords();


window.loadDashboardStats();

console.log("Dashboard JavaScript loaded successfully");

// LOAD INVENTORY RECORDS

async function loadInventoryRecords() {
    const tableBody = document.getElementById("inventory-table-body");
    const totalElement = document.getElementById("inventory-total");

    try {
        const response = await fetch(`${API_URL}/inventory`);

        if (!response.ok) {
            throw new Error("Unable to load inventory records");
        }

        const data = await response.json();

        totalElement.textContent = data.total_records.toLocaleString();

        tableBody.innerHTML = data.inventory_records.map(record => `
            <tr>
                <td>${escapeHTML(record.part_id)}</td>
                <td>${escapeHTML(record.asset_id)}</td>
                <td>${escapeHTML(record.part_category)}</td>
                <td>${Number(record.quantity_available).toLocaleString("en-IN")}</td>
                <td>${Number(record.unit_cost).toLocaleString("en-IN", {
                    minimumFractionDigits: 2,
                    maximumFractionDigits: 2
                })}</td>
            </tr>
        `).join("");

    } catch (error) {
        console.error("Inventory loading error:", error);
        totalElement.textContent = "Unavailable";
        tableBody.innerHTML = `
            <tr>
                <td colspan="5">Unable to load inventory records.</td>
            </tr>
        `;
    }
}

loadInventoryRecords();
// LOAD INCIDENT RECORDS

async function loadIncidentRecords() {
    const tableBody = document.getElementById("incident-table-body");
    const totalElement = document.getElementById("incident-total");

    try {
        const response = await fetch(`${API_URL}/incidents`);

        if (!response.ok) {
            throw new Error("Unable to load incident records");
        }

        const data = await response.json();

        totalElement.textContent = data.total_records.toLocaleString();

        tableBody.innerHTML = data.incident_records.map(record => `
            <tr>
                <td>${escapeHTML(record.incident_id)}</td>
                <td>${escapeHTML(record.asset_id)}</td>
                <td>${escapeHTML(record.incident_category)}</td>
                <td>
    <span class="severity-badge severity-${String(record.severity).toLowerCase()}">
        ${escapeHTML(record.severity)}
    </span>
</td>
<td>
    <span class="resolved-badge ${record.resolved === "Yes" ? "resolved-yes" : "resolved-no"}">
        ${escapeHTML(record.resolved === "Yes" ? "Resolved" : "Pending")}
    </span>
</td>
        `).join("");

    } catch (error) {
        console.error("Incident loading error:", error);

        totalElement.textContent = "Unavailable";

        tableBody.innerHTML = `
            <tr>
                <td colspan="5">Unable to load incident records.</td>
            </tr>
        `;
    }
}

loadIncidentRecords();
// Logout functionality
const logoutButton = document.getElementById("logout-button");

if (logoutButton) {
    logoutButton.addEventListener("click", () => {
        sessionStorage.removeItem("defence_demo_authenticated");
        window.location.replace("login.html");
    });
}
// Display logged-in username
const currentUsername =
    sessionStorage.getItem("defence_demo_username") || "admin";

const profileElement = document.getElementById("user-profile");

if (profileElement) {
    profileElement.textContent =
        currentUsername.substring(0, 2).toUpperCase();

    profileElement.title = currentUsername;
}
// Display full logged-in name
const displayName =
    sessionStorage.getItem("defence_demo_fullname") || "Administrator";

const nameElement = document.getElementById("user-display-name");

if (nameElement) {
    nameElement.textContent = displayName;
}
// LOAD MAINTENANCE RECORDS

async function loadMaintenanceRecords() {

    const tableBody = document.getElementById("maintenance-table-body");
    const totalElement = document.getElementById("maintenance-total");

    try {

        const response = await fetch(`${API_URL}/maintenance`);

        if (!response.ok) {
            throw new Error("Unable to load maintenance records");
        }

        const data = await response.json();

        totalElement.textContent =
            data.total_records.toLocaleString();

        tableBody.innerHTML = data.maintenance_records.map(record => `
            <tr>
                <td>${escapeHTML(record.maintenance_id)}</td>
                <td>${escapeHTML(record.asset_id)}</td>
                <td>
                    <span class="maintenance-type">
                        ${escapeHTML(record.maintenance_type)}
                    </span>
                </td>
                <td>${escapeHTML(record.maintenance_date)}</td>
                <td>${Number(record.cost_units).toLocaleString("en-IN", {
                    minimumFractionDigits: 2,
                    maximumFractionDigits: 2
                })}</td>
                <td>${escapeHTML(record.duration_hours)}</td>
            </tr>
        `).join("");

    } catch (error) {

        console.error("Maintenance loading error:", error);

        totalElement.textContent = "Unavailable";

        tableBody.innerHTML = `
            <tr>
                <td colspan="6">Unable to load maintenance records.</td>
            </tr>
        `;
    }
}

loadMaintenanceRecords();