/**
 * ResaleValue Predictor - Client-Side Controller
 * ===============================================
 * Handles form submit events, dynamic brand-to-model dropdown suggestions,
 * API requests to FastAPI endpoint, & Chart.js rendering.
 */

// API Configuration
const API_BASE_URL = 'http://127.0.0.1:8000';

// Global Chart Instance & Brand Models Cache
let chartInstance = null;
let brandModelsMap = {};

// DOM Elements
const predictionForm = document.getElementById('predictionForm');
const submitBtn = document.getElementById('submitBtn');
const btnSpinner = document.getElementById('btnSpinner');
const btnText = submitBtn.querySelector('.btn-text');

const brandSelect = document.getElementById('brand');
const modelSelect = document.getElementById('model_name');

// Metric Elements
const currentPriceDisplay = document.getElementById('currentPriceDisplay');
const vehicleSubtitle = document.getElementById('vehicleSubtitle');
const depreciationBadge = document.getElementById('depreciationBadge');
const depreciationPct = document.getElementById('depreciationPct');

// Visualization Elements
const chartPlaceholder = document.getElementById('chartPlaceholder');
const chartCanvas = document.getElementById('depreciationChart');
const tableCard = document.getElementById('tableCard');
const tableBody = document.getElementById('tableBody');
const errorToast = document.getElementById('errorToast');
const errorMessage = document.getElementById('errorMessage');

// Format number as currency string (₹ XX,XX,XXX using Indian numbering system)
function formatCurrency(amount) {
    return new Intl.NumberFormat('en-IN', {
        style: 'decimal',
        minimumFractionDigits: 0,
        maximumFractionDigits: 0
    }).format(amount);
}

// Format kilometers string
function formatKM(km) {
    return new Intl.NumberFormat('en-IN').format(Math.round(km)) + ' km';
}

// Show Error Alert Toast
function showError(msg) {
    errorMessage.textContent = msg;
    errorToast.classList.remove('hidden');
}

// Hide Error Alert Toast
function hideError() {
    errorToast.classList.add('hidden');
}

// Load Brand -> Models Dictionary from FastAPI Backend
async function fetchBrandModels() {
    try {
        const response = await fetch(`${API_BASE_URL}/brand-models`);
        if (!response.ok) return;

        const data = await response.json();
        brandModelsMap = data.brand_models || {};
        const brandsList = data.brands || Object.keys(brandModelsMap);

        // Dynamically populate Brand dropdown
        brandSelect.innerHTML = '<option value="" disabled selected>Select Brand</option>';
        brandsList.forEach(b => {
            const opt = document.createElement('option');
            opt.value = b;
            opt.textContent = b;
            brandSelect.appendChild(opt);
        });

        // Select Ford as default brand if available, or first brand
        if (brandsList.includes("Ford")) {
            brandSelect.value = "Ford";
            updateModelOptions("Ford");
        } else if (brandsList.length > 0) {
            brandSelect.value = brandsList[0];
            updateModelOptions(brandsList[0]);
        }
    } catch (err) {
        console.warn("Could not fetch brand-models mapping from server:", err);
    }
}

// Update Model Select Options dynamically based on Selected Brand
function updateModelOptions(selectedBrand) {
    modelSelect.innerHTML = '';
    const models = brandModelsMap[selectedBrand] || ['Standard Model'];

    models.forEach(model => {
        const opt = document.createElement('option');
        opt.value = model;
        opt.textContent = model;
        modelSelect.appendChild(opt);
    });

    modelSelect.disabled = false;
    modelSelect.selectedIndex = 0;
}

// Brand Change Listener
brandSelect.addEventListener('change', (e) => {
    updateModelOptions(e.target.value);
});

// Initialize & Render Chart.js Graph
function renderChart(labels, prices) {
    const ctx = chartCanvas.getContext('2d');

    const gradient = ctx.createLinearGradient(0, 0, 0, 300);
    gradient.addColorStop(0, 'rgba(6, 182, 212, 0.4)');
    gradient.addColorStop(1, 'rgba(99, 102, 241, 0.02)');

    if (chartInstance) {
        chartInstance.destroy();
    }

    chartPlaceholder.classList.add('hidden');
    chartCanvas.classList.remove('hidden');

    chartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Projected Resale Price (₹)',
                data: prices,
                borderColor: '#06b6d4',
                borderWidth: 3,
                backgroundColor: gradient,
                fill: true,
                tension: 0.35,
                pointBackgroundColor: '#6366f1',
                pointBorderColor: '#ffffff',
                pointBorderWidth: 2,
                pointRadius: 6,
                pointHoverRadius: 9,
                pointHoverBackgroundColor: '#06b6d4',
                pointHoverBorderColor: '#ffffff',
                pointHoverBorderWidth: 3
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: '#151c2c',
                    titleColor: '#f3f4f6',
                    bodyColor: '#06b6d4',
                    borderColor: 'rgba(255, 255, 255, 0.1)',
                    borderWidth: 1,
                    padding: 12,
                    displayColors: false,
                    callbacks: {
                        label: function(context) {
                            return `Est. Resale Price: ₹${formatCurrency(context.parsed.y)}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#9ca3af', font: { family: 'Inter', size: 11 } }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: {
                        color: '#9ca3af',
                        font: { family: 'Inter', size: 11 },
                        callback: function(value) { return '₹' + formatCurrency(value); }
                    }
                }
            }
        }
    });
}

// Populate Valuation Table
function updateTable(curve) {
    tableBody.innerHTML = '';
    
    curve.forEach(pt => {
        const row = document.createElement('tr');
        row.innerHTML = `
            <td><strong>${pt.year_label}</strong></td>
            <td>${pt.calendar_year}</td>
            <td>${formatKM(pt.predicted_km)}</td>
            <td>₹${formatCurrency(pt.predicted_price)}</td>
        `;
        tableBody.appendChild(row);
    });

    tableCard.classList.remove('hidden');
}

// Handle Form Submission
predictionForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    hideError();

    const brand = brandSelect.value;
    const modelName = modelSelect.value || 'Standard Model';
    const manufactureYear = parseInt(document.getElementById('manufacture_year').value);
    const kmDriven = parseFloat(document.getElementById('km_driven').value);
    const fuelType = document.getElementById('fuel_type').value;
    const ownerCount = parseInt(document.getElementById('owner_count').value);

    btnSpinner.classList.remove('hidden');
    btnText.textContent = 'Calculating Model Prediction...';
    submitBtn.disabled = true;

    const payload = {
        brand: brand,
        model_name: modelName,
        manufacture_year: manufactureYear,
        km_driven: kmDriven,
        fuel_type: fuelType,
        owner_count: ownerCount
    };

    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.detail || `Server error (Status ${response.status})`);
        }

        const data = await response.json();
        const curve = data.depreciation_curve;

        const initialPrice = curve[0].predicted_price;
        const finalPrice = curve[curve.length - 1].predicted_price;
        
        currentPriceDisplay.textContent = formatCurrency(initialPrice);
        vehicleSubtitle.textContent = `${data.brand} ${data.model_name} (${manufactureYear}) • ${fuelType}`;

        if (initialPrice > 0) {
            const dropPct = (((initialPrice - finalPrice) / initialPrice) * 100).toFixed(1);
            depreciationPct.textContent = `${dropPct}% drop`;
            depreciationBadge.classList.remove('hidden');
        }

        const labels = curve.map(pt => pt.year_label);
        const prices = curve.map(pt => pt.predicted_price);

        renderChart(labels, prices);
        updateTable(curve);

    } catch (err) {
        console.error('Prediction API Error:', err);
        showError(err.message || 'Could not connect to FastAPI backend service. Ensure backend main.py is running on port 8000.');
    } finally {
        btnSpinner.classList.add('hidden');
        btnText.innerHTML = '<i class="fa-solid fa-chart-line"></i> Predict Resale Value';
        submitBtn.disabled = false;
    }
});

// On DOM ready, fetch brand-models mapping
document.addEventListener('DOMContentLoaded', () => {
    fetchBrandModels();
});
