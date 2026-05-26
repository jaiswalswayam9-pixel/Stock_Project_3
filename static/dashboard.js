/* =============================================================================
   dashboard.js
   StockVision AI — Dynamic Charting & Interactive Dashboard Engine
   ============================================================================= */

const CHART_COLORS = {
    tsla: '#fbbf24',     // Amber
    aapl: '#0ea5e9',     // Sky Blue
    msft: '#8b5cf6',     // Royal Purple
    accent: '#00e5ff',   // Cyber Teal
    success: '#10b981',  // Emerald Green
    danger: '#ef4444',   // Rose Red
    grid: '#1b2844',     // Dark Border
    text: '#94a3b8'      // Secondary Text
};

// Global Chart.js Configuration
if (typeof Chart !== 'undefined') {
    Chart.defaults.font.family = "'Inter', sans-serif";
    Chart.defaults.color = CHART_COLORS.text;
    Chart.defaults.borderColor = CHART_COLORS.grid;
    Chart.defaults.plugins.tooltip.backgroundColor = '#0f1524';
    Chart.defaults.plugins.tooltip.titleColor = '#f8fafc';
    Chart.defaults.plugins.tooltip.bodyColor = '#94a3b8';
    Chart.defaults.plugins.tooltip.borderColor = CHART_COLORS.grid;
    Chart.defaults.plugins.tooltip.borderWidth = 1;
}

// ─── Chart Initializers ──────────────────────────────────────────────────────

function initStockPriceChart() {
    const ctx = document.getElementById('stockPriceChart');
    if (!ctx || !window.chartData) return;
    
    const data = window.chartData;
    
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: data.labels,
            datasets: [
                {
                    label: 'TSLA',
                    data: data.tsla,
                    borderColor: CHART_COLORS.tsla,
                    backgroundColor: 'rgba(245, 158, 11, 0.05)',
                    tension: 0.3,
                    borderWidth: 2,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    fill: true
                },
                {
                    label: 'AAPL',
                    data: data.aapl,
                    borderColor: CHART_COLORS.aapl,
                    backgroundColor: 'rgba(14, 165, 233, 0.05)',
                    tension: 0.3,
                    borderWidth: 2,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    fill: true
                },
                {
                    label: 'MSFT',
                    data: data.msft,
                    borderColor: CHART_COLORS.msft,
                    backgroundColor: 'rgba(139, 92, 246, 0.05)',
                    tension: 0.3,
                    borderWidth: 2,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    fill: true
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: {
                intersect: false,
                mode: 'index'
            },
            plugins: {
                legend: {
                    position: 'top',
                    labels: { boxWidth: 12, usePointStyle: true, pointStyle: 'circle' }
                }
            },
            scales: {
                x: { grid: { display: false } },
                y: {
                    title: { display: true, text: 'Price (USD)' },
                    ticks: {
                        callback: function(value) { return '$' + value; }
                    }
                }
            }
        }
    });
}

function initPredictionChart() {
    const ctx = document.getElementById('predictionChart');
    if (!ctx || !window.predictionChartData) return;

    const data = window.predictionChartData;
    
    // We expect window.predictionChartData = { symbol, labels: [], prices: [], predicted_price: 123.45 }
    // Create an extension for prediction
    const labels = [...data.labels];
    const historicalPrices = [...data.prices];
    
    // Add next day prediction point
    labels.push('Tomorrow (Pred)');
    const predPrices = new Array(historicalPrices.length).fill(null);
    // Connect the last historical point with prediction
    predPrices[historicalPrices.length - 1] = historicalPrices[historicalPrices.length - 1];
    predPrices.push(data.predicted_price);
    
    // Select color based on symbol
    let symbolColor = CHART_COLORS.accent;
    if (data.symbol === 'TSLA') symbolColor = CHART_COLORS.tsla;
    if (data.symbol === 'AAPL') symbolColor = CHART_COLORS.aapl;
    if (data.symbol === 'MSFT') symbolColor = CHART_COLORS.msft;

    new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Historical Close',
                    data: historicalPrices,
                    borderColor: symbolColor,
                    backgroundColor: 'rgba(0, 229, 255, 0.02)',
                    borderWidth: 2,
                    pointRadius: 2,
                    fill: false
                },
                {
                    label: 'Next Day Prediction',
                    data: predPrices,
                    borderColor: CHART_COLORS.success,
                    borderDash: [6, 4],
                    backgroundColor: 'transparent',
                    borderWidth: 2,
                    pointRadius: 6,
                    pointBackgroundColor: CHART_COLORS.success,
                    pointBorderColor: '#ffffff',
                    pointBorderWidth: 1,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: {
                intersect: false,
                mode: 'index'
            },
            plugins: {
                legend: { position: 'top' }
            },
            scales: {
                x: { grid: { display: false } },
                y: {
                    title: { display: true, text: 'Price (USD)' },
                    ticks: {
                        callback: function(value) { return '$' + value; }
                    }
                }
            }
        }
    });
}

function initFeatureImportanceChart() {
    const ctx = document.getElementById('featureImportanceChart');
    if (!ctx || !window.featureImportance || window.featureImportance.length === 0) return;

    const data = window.featureImportance.slice(0, 10); // Top 10
    const labels = data.map(item => item.feature);
    const importances = data.map(item => item.importance * 100); // percentage

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Relative Importance (%)',
                data: importances,
                backgroundColor: 'rgba(0, 229, 255, 0.65)',
                borderColor: CHART_COLORS.accent,
                borderWidth: 1,
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    title: { display: true, text: 'Importance (%)' },
                    grid: { color: CHART_COLORS.grid },
                    max: Math.max(...importances) * 1.1
                },
                y: {
                    grid: { display: false }
                }
            }
        }
    });
}

function initModelComparisonChart() {
    const ctx = document.getElementById('modelComparisonChart');
    if (!ctx || !window.modelChartData) return;

    const data = window.modelChartData;
    // expect modelChartData = { models: [], mae: [], rmse: [] }

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.models,
            datasets: [
                {
                    label: 'MAE (Mean Absolute Error)',
                    data: data.mae,
                    backgroundColor: 'rgba(14, 165, 233, 0.65)',
                    borderColor: CHART_COLORS.aapl,
                    borderWidth: 1,
                    borderRadius: 4
                },
                {
                    label: 'RMSE (Root Mean Squared Error)',
                    data: data.rmse,
                    backgroundColor: 'rgba(139, 92, 246, 0.65)',
                    borderColor: CHART_COLORS.msft,
                    borderWidth: 1,
                    borderRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'top' }
            },
            scales: {
                x: { grid: { display: false } },
                y: {
                    title: { display: true, text: 'Error Value (Lower is Better)' },
                    grid: { color: CHART_COLORS.grid }
                }
            }
        }
    });
}

function initR2ScoreChart() {
    const ctx = document.getElementById('r2ScoreChart');
    if (!ctx || !window.modelChartData) return;

    const data = window.modelChartData;
    // expect modelChartData = { models: [], r2: [], best_model: "" }
    
    // Generate colors: highlight the best model
    const bgColors = data.models.map(model => 
        model === data.best_model ? 'rgba(16, 185, 129, 0.75)' : 'rgba(148, 163, 184, 0.3)'
    );
    const borderColors = data.models.map(model => 
        model === data.best_model ? CHART_COLORS.success : CHART_COLORS.text
    );

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.models,
            datasets: [{
                label: 'R² Score (Closer to 1.0 is Better)',
                data: data.r2,
                backgroundColor: bgColors,
                borderColor: borderColors,
                borderWidth: 1,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: { grid: { display: false } },
                y: {
                    title: { display: true, text: 'R-Squared (R²)' },
                    grid: { color: CHART_COLORS.grid },
                    min: 0,
                    max: 1.0
                }
            }
        }
    });
}

// ─── UI Interactions & Helpers ───────────────────────────────────────────────

function toggleSidebar() {
    const container = document.querySelector('.app-container');
    if (container) {
        container.classList.toggle('sidebar-open');
    }
}

function animateCounters() {
    const counters = document.querySelectorAll('.animate-counter');
    counters.forEach(counter => {
        const valueText = counter.getAttribute('data-value');
        const isPercentage = valueText.includes('%');
        const isDecimal = valueText.includes('.') && !isPercentage;
        
        let target = parseFloat(valueText.replace(/[^\d.-]/g, ''));
        if (isNaN(target)) return;
        
        let count = 0;
        const duration = 1200; // ms
        const stepTime = 16; // ms
        const increment = target / (duration / stepTime);
        
        const updateCount = () => {
            count += increment;
            if ((increment > 0 && count >= target) || (increment < 0 && count <= target)) {
                counter.innerText = valueText; // Apply final formatting exactly
            } else {
                if (isDecimal) {
                    counter.innerText = count.toFixed(2);
                } else if (isPercentage) {
                    counter.innerText = count.toFixed(2) + '%';
                } else {
                    counter.innerText = Math.floor(count).toLocaleString();
                }
                requestAnimationFrame(updateCount);
            }
        };
        updateCount();
    });
}

// ─── Event Binding ───────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    // Bind Sidebar Hamburger
    const hamburger = document.querySelector('.hamburger-btn');
    if (hamburger) {
        hamburger.addEventListener('click', toggleSidebar);
    }
    
    // Initialize active chart components
    initStockPriceChart();
    initPredictionChart();
    initFeatureImportanceChart();
    initModelComparisonChart();
    initR2ScoreChart();
    
    // Animate KPI items
    animateCounters();
});
