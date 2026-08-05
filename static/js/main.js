// DOM Elements
const navToggle = document.querySelector('.nav-toggle');
const navMenu = document.querySelector('.nav-menu');
const navbar = document.querySelector('.navbar');
const predictionForm = document.getElementById('predictionForm');
const resultsCard = document.getElementById('resultsCard');
const resultMain = document.getElementById('resultMain');
const predictionsList = document.getElementById('predictionsList');
const confidenceBadge = document.getElementById('confidenceBadge');
const cropsGrid = document.getElementById('cropsGrid');
const cropSearch = document.getElementById('cropSearch');
const cropCategoryFilter = document.getElementById('cropCategoryFilter');
const cropDetailBox = document.getElementById('cropDetailBox');
const cropDetailContent = document.getElementById('cropDetailContent');

let cropData = {};
let allCrops = [];

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    loadCropData();
    initRangeInputs();
    initNavbar();
    initSmoothScroll();
    initPasswordToggles();
    initPasswordStrength();
    initConfirmModal();
    initFlashMessages();
});

function escapeHTML(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

function createToast(message, type = 'info') {
    let toastBox = document.querySelector('.toast-box');
    if (!toastBox) {
        toastBox = document.createElement('div');
        toastBox.className = 'toast-box';
        document.body.appendChild(toastBox);
    }
    const toast = document.createElement('div');
    toast.className = `app-toast toast-${type}`;
    toast.innerHTML = `<i class="fas ${type === 'danger' ? 'fa-circle-exclamation' : 'fa-circle-check'}"></i><span>${escapeHTML(message)}</span>`;
    toastBox.appendChild(toast);
    setTimeout(() => toast.classList.add('show'), 10);
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 300);
    }, 3500);
}

// Load crop data from API
async function loadCropData() {
    try {
        const response = await fetch('/api/crops');
        const crops = await response.json();
        allCrops = crops;
        cropData = {};
        crops.forEach(crop => { cropData[crop.id] = crop; });
        populateCropFilters(crops);
        displayCrops(crops);
        initCropSearch();
    } catch (error) {
        console.error('Error loading crops:', error);
    }
}

function populateCropFilters(crops) {
    if (!cropCategoryFilter) return;
    const categories = [...new Set(crops.map(crop => crop.category).filter(Boolean))].sort();
    cropCategoryFilter.innerHTML = `<option value="all">All Categories</option>` +
        categories.map(category => `<option value="${escapeHTML(category)}">${escapeHTML(category)}</option>`).join('');
}

function initCropSearch() {
    if (cropSearch) cropSearch.addEventListener('input', filterCrops);
    if (cropCategoryFilter) cropCategoryFilter.addEventListener('change', filterCrops);
}

function filterCrops() {
    const query = (cropSearch?.value || '').toLowerCase().trim();
    const category = cropCategoryFilter?.value || 'all';
    const filtered = allCrops.filter(crop => {
        const searchable = [crop.name, crop.id, crop.category, crop.season, crop.soil, crop.description, crop.best_for]
            .filter(Boolean).join(' ').toLowerCase();
        const matchesQuery = !query || searchable.includes(query);
        const matchesCategory = category === 'all' || crop.category === category;
        return matchesQuery && matchesCategory;
    });
    displayCrops(filtered);
}

// Display crops in grid
function displayCrops(crops) {
    if (!cropsGrid) return;

    if (!crops.length) {
        cropsGrid.innerHTML = `<div class="empty-crops"><i class="fas fa-seedling"></i><p>No crops match your search.</p></div>`;
        return;
    }
    
    cropsGrid.innerHTML = crops.map(crop => `
        <button class="crop-card" type="button" data-crop-id="${escapeHTML(crop.id)}" onclick="selectCrop('${escapeHTML(crop.id)}')" style="--crop-color: ${escapeHTML(crop.color || '#2E7D32')}">
            <span class="crop-card-glow"></span>
            <div class="crop-icon">${escapeHTML(crop.icon || '🌱')}</div>
            <h3 class="crop-name">${escapeHTML(crop.name)}</h3>
            <p class="crop-description-short">${escapeHTML(crop.description || '').substring(0, 80)}${(crop.description || '').length > 80 ? '...' : ''}</p>
            <div class="crop-card-meta">
                <span>${escapeHTML(crop.category || 'Crop')}</span>
                <span>${escapeHTML(crop.growth_duration || 'Seasonal')}</span>
            </div>
        </button>
    `).join('');
}

// Initialize range inputs with live value display
function initRangeInputs() {
    const inputs = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'];
    inputs.forEach(id => {
        const input = document.getElementById(id);
        const display = document.getElementById(`${id}-value`);
        if (input && display) {
            display.textContent = input.value;
            input.addEventListener('input', (e) => { display.textContent = e.target.value; });
        }
    });
}

// Initialize navbar
function initNavbar() {
    if (navToggle) {
        navToggle.addEventListener('click', () => navMenu.classList.toggle('active'));
    }
    document.querySelectorAll('.nav-menu a').forEach(link => {
        link.addEventListener('click', () => navMenu.classList.remove('active'));
    });
    window.addEventListener('scroll', () => {
        if (!navbar) return;
        navbar.classList.toggle('scrolled', window.scrollY > 100);
    });
}

// Smooth scroll for navigation
function initSmoothScroll() {
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                e.preventDefault();
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        });
    });
}

// Handle form submission
if (predictionForm) {
    predictionForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const predictBtn = document.getElementById('predictBtn');
        const originalText = predictBtn.innerHTML;
        predictBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
        predictBtn.disabled = true;
        
        try {
            const formData = {
                N: parseFloat(document.getElementById('N').value),
                P: parseFloat(document.getElementById('P').value),
                K: parseFloat(document.getElementById('K').value),
                temperature: parseFloat(document.getElementById('temperature').value),
                humidity: parseFloat(document.getElementById('humidity').value),
                ph: parseFloat(document.getElementById('ph').value),
                rainfall: parseFloat(document.getElementById('rainfall').value)
            };
            
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(formData)
            });
            
            if (response.status === 401) {
                window.location.href = '/login';
                return;
            }
            
            const result = await response.json();
            if (result.success) {
                displayResults(result);
                resultsCard.style.display = 'block';
                resultsCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
            } else {
                createToast(result.error || 'Unable to generate prediction.', 'danger');
            }
        } catch (error) {
            console.error('Error:', error);
            createToast('An error occurred. Please try again.', 'danger');
        } finally {
            predictBtn.innerHTML = originalText;
            predictBtn.disabled = false;
        }
    });
}

function displayResults(result) {
    if (!resultMain) return;
    const confidence = result.confidence || 0;
    let confidenceClass = 'high';
    let confidenceText = 'High Confidence';
    if (confidence < 60) { confidenceClass = 'low'; confidenceText = 'Low Confidence'; }
    else if (confidence < 80) { confidenceClass = 'medium'; confidenceText = 'Moderate Confidence'; }
    
    confidenceBadge.textContent = confidenceText;
    confidenceBadge.className = `confidence-badge ${confidenceClass}`;
    const details = result.details || {};
    const tips = details.care_tips || [];
    
    resultMain.innerHTML = `
        <div class="result-hero" style="--crop-color: ${escapeHTML(result.color || '#2E7D32')}">
            <div class="crop-icon result-icon">${escapeHTML(result.icon || '🌱')}</div>
            <div>
                <h2 class="crop-name">${escapeHTML(result.crop_name)}</h2>
                <p class="crop-description">${escapeHTML(result.description || '')}</p>
            </div>
        </div>
        <div class="confidence-meter">
            <div class="meter-bar"><div class="meter-fill" style="width: ${Math.max(0, Math.min(confidence, 100))}%"></div></div>
            <div class="meter-text">Model confidence: ${confidence.toFixed(1)}%</div>
        </div>
        <div class="input-summary">
            <div class="summary-item"><span class="label">N/P/K</span><span class="value">${result.input_conditions.N}/${result.input_conditions.P}/${result.input_conditions.K}</span></div>
            <div class="summary-item"><span class="label">Temp</span><span class="value">${result.input_conditions.temperature}°C</span></div>
            <div class="summary-item"><span class="label">Humidity</span><span class="value">${result.input_conditions.humidity}%</span></div>
            <div class="summary-item"><span class="label">pH</span><span class="value">${result.input_conditions.ph}</span></div>
            <div class="summary-item"><span class="label">Rainfall</span><span class="value">${result.input_conditions.rainfall}mm</span></div>
        </div>
        <div class="result-detail-grid">
            <div><strong>Best Season</strong><span>${escapeHTML(details.season || 'Seasonal crop')}</span></div>
            <div><strong>Soil Type</strong><span>${escapeHTML(details.soil || 'Suitable well-drained soil')}</span></div>
            <div><strong>Water Need</strong><span>${escapeHTML(details.water || 'Moderate water requirement')}</span></div>
            <div><strong>Growth Duration</strong><span>${escapeHTML(details.growth_duration || 'Varies by variety')}</span></div>
        </div>
        ${tips.length ? `<div class="care-tip-strip"><strong>Care tips:</strong> ${tips.slice(0, 3).map(escapeHTML).join(' • ')}</div>` : ''}
        ${buildWhyRecommended(result.explanation || [])}
        ${buildAdvicePanel('Fertilizer Recommendation', 'fa-flask-vial', result.fertilizer_advice || [])}
        ${buildAdvicePanel('Irrigation Advice', 'fa-droplet', result.irrigation_advice || [])}
        ${buildCalendarPanel(result.crop_calendar || {})}
        ${buildDiseasePanel(result.disease_tips || [])}
        <div class="result-action-row">
            <button type="button" class="btn-view-crop" onclick="selectCrop('${escapeHTML(result.prediction)}')"><i class="fas fa-book-open"></i> View Full Crop Guide</button>
            <button type="button" class="btn-save-plan" onclick="saveCropPlan('${escapeHTML(result.prediction)}')"><i class="fas fa-bookmark"></i> Save Crop Plan</button>
        </div>
    `;
    
    predictionsList.innerHTML = (result.top_predictions || []).map(pred => `
        <div class="prediction-item" onclick="selectCrop('${escapeHTML(pred.crop)}')">
            <div class="crop-info"><span class="crop-icon-small">${escapeHTML(pred.icon || '🌱')}</span><span class="crop-name-small">${escapeHTML(pred.crop_name)}</span></div>
            <span class="probability">${pred.probability.toFixed(1)}%</span>
        </div>
    `).join('');
}


function buildWhyRecommended(rows) {
    if (!rows.length) return '';
    return `
        <div class="why-card">
            <h4><i class="fas fa-circle-question"></i> Why this crop was recommended</h4>
            <div class="why-table-wrap">
                <table class="why-table">
                    <thead><tr><th>Parameter</th><th>Your Input</th><th>Suitable Range</th><th>Status</th></tr></thead>
                    <tbody>
                        ${rows.map(row => `<tr>
                            <td>${escapeHTML(row.label)}</td>
                            <td>${escapeHTML(row.input)}</td>
                            <td>${escapeHTML(row.range)}</td>
                            <td><span class="status-pill ${row.status === 'Good' ? 'good' : 'warn'}">${escapeHTML(row.status)}</span></td>
                        </tr>`).join('')}
                    </tbody>
                </table>
            </div>
        </div>`;
}

function buildAdvicePanel(title, icon, items) {
    if (!items.length) return '';
    return `
        <div class="advice-panel">
            <h4><i class="fas ${escapeHTML(icon)}"></i> ${escapeHTML(title)}</h4>
            <ul>${items.map(item => `<li>${escapeHTML(item)}</li>`).join('')}</ul>
        </div>`;
}

function buildCalendarPanel(calendar) {
    if (!Object.keys(calendar).length) return '';
    return `
        <div class="crop-calendar-card">
            <h4><i class="fas fa-calendar-days"></i> Crop Calendar</h4>
            <div class="calendar-grid">
                <div><strong>Season</strong><span>${escapeHTML(calendar.season)}</span></div>
                <div><strong>Sowing</strong><span>${escapeHTML(calendar.sowing)}</span></div>
                <div><strong>Fertilizer Period</strong><span>${escapeHTML(calendar.fertilizer_period)}</span></div>
                <div><strong>Growth Duration</strong><span>${escapeHTML(calendar.growth_duration)}</span></div>
                <div><strong>Harvest</strong><span>${escapeHTML(calendar.harvest)}</span></div>
            </div>
        </div>`;
}

function buildDiseasePanel(items) {
    if (!items.length) return '';
    return `
        <div class="disease-panel">
            <h4><i class="fas fa-bug"></i> Disease & Prevention Tips</h4>
            <div class="disease-grid">
                ${items.map(item => `<div><strong>${escapeHTML(item.disease)}</strong><span>${escapeHTML(item.prevention)}</span></div>`).join('')}
            </div>
        </div>`;
}

async function saveCropPlan(crop) {
    try {
        const response = await fetch('/save-plan', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ crop })
        });
        const result = await response.json();
        createToast(result.message || result.error || 'Crop plan saved.', result.success ? 'success' : 'danger');
        if (result.success && result.redirect) {
            setTimeout(() => { window.location.href = result.redirect; }, 900);
        }
    } catch (error) {
        createToast('Could not save crop plan. Please try again.', 'danger');
    }
}


function fillExampleValues() {
    const examples = { N: 78, P: 42, K: 48, temperature: 27.5, humidity: 78, ph: 6.4, rainfall: 145 };
    Object.entries(examples).forEach(([id, value]) => {
        const input = document.getElementById(id);
        const display = document.getElementById(`${id}-value`);
        if (input) input.value = value;
        if (display) display.textContent = value;
    });
    createToast('Example field values added. You can now predict the crop.', 'success');
}

function resetForm() {
    if (resultsCard) resultsCard.style.display = 'none';
    if (predictionForm) predictionForm.reset();
    const inputs = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'];
    inputs.forEach(id => {
        const input = document.getElementById(id);
        const display = document.getElementById(`${id}-value`);
        if (input && display) display.textContent = input.value;
    });
    document.getElementById('predictor')?.scrollIntoView({ behavior: 'smooth' });
}

function profileMetric(label, data) {
    if (!data) return '';
    return `
        <div class="metric-card">
            <span>${escapeHTML(label)}</span>
            <strong>${escapeHTML(data.avg)}${escapeHTML(data.unit === 'pH' ? '' : data.unit)}</strong>
            <small>${escapeHTML(data.min)}-${escapeHTML(data.max)} ${escapeHTML(data.unit)}</small>
        </div>
    `;
}

function selectCrop(cropId) {
    const crop = cropData[cropId];
    if (!crop || !cropDetailBox || !cropDetailContent) return;

    document.querySelectorAll('.crop-card').forEach(card => {
        card.classList.toggle('active', card.dataset.cropId === cropId);
    });

    const profile = crop.dataset_profile || {};
    const careTips = crop.care_tips || [];
    const commonIssues = crop.common_issues || [];

    cropDetailContent.innerHTML = `
        <div class="crop-detail-hero" style="--crop-color: ${escapeHTML(crop.color || '#2E7D32')}">
            <div class="crop-detail-icon">${escapeHTML(crop.icon || '🌱')}</div>
            <div>
                <span class="crop-category-chip">${escapeHTML(crop.category || 'Crop')}</span>
                <h3>${escapeHTML(crop.name)}</h3>
                <p>${escapeHTML(crop.description || '')}</p>
            </div>
        </div>

        <div class="crop-detail-grid">
            <div class="detail-card"><i class="fas fa-calendar-alt"></i><strong>Best Season</strong><span>${escapeHTML(crop.season || 'Not specified')}</span></div>
            <div class="detail-card"><i class="fas fa-mountain"></i><strong>Soil Type</strong><span>${escapeHTML(crop.soil || 'Not specified')}</span></div>
            <div class="detail-card"><i class="fas fa-droplet"></i><strong>Water Need</strong><span>${escapeHTML(crop.water || 'Not specified')}</span></div>
            <div class="detail-card"><i class="fas fa-clock"></i><strong>Growth Duration</strong><span>${escapeHTML(crop.growth_duration || 'Not specified')}</span></div>
            <div class="detail-card"><i class="fas fa-flask"></i><strong>Nutrient Need</strong><span>${escapeHTML(crop.nutrient_need || 'Not specified')}</span></div>
            <div class="detail-card"><i class="fas fa-location-dot"></i><strong>Best For</strong><span>${escapeHTML(crop.best_for || 'Not specified')}</span></div>
        </div>

        <div class="crop-info-split">
            <div class="crop-advice-card">
                <h4><i class="fas fa-list-check"></i> Cultivation Tips</h4>
                <ul>${careTips.map(tip => `<li>${escapeHTML(tip)}</li>`).join('') || '<li>Use recommended local farming practices.</li>'}</ul>
            </div>
            <div class="crop-advice-card warning-card">
                <h4><i class="fas fa-triangle-exclamation"></i> Common Issues</h4>
                <ul>${commonIssues.map(issue => `<li>${escapeHTML(issue)}</li>`).join('') || '<li>Monitor field condition regularly.</li>'}</ul>
            </div>
        </div>

        <div class="crop-dataset-box">
            <div>
                <h4><i class="fas fa-database"></i> Dataset-Based Ideal Profile</h4>
                <p>These values are calculated from the training dataset and help explain why the model recommends this crop.</p>
            </div>
            <div class="metric-grid">
                ${profileMetric('Nitrogen', profile.N)}
                ${profileMetric('Phosphorus', profile.P)}
                ${profileMetric('Potassium', profile.K)}
                ${profileMetric('Temperature', profile.temperature)}
                ${profileMetric('Humidity', profile.humidity)}
                ${profileMetric('pH', profile.ph)}
                ${profileMetric('Rainfall', profile.rainfall)}
            </div>
        </div>

        <div class="farmer-note"><i class="fas fa-lightbulb"></i><span>${escapeHTML(crop.farmer_note || 'Use this information as a guide and verify with local agricultural experts.')}</span></div>
        <div class="harvest-note"><strong>Harvest guidance:</strong> ${escapeHTML(crop.harvest || 'Harvest when the crop reaches proper maturity.')}</div>
        <div class="crop-detail-action-row"><a class="btn-view-crop" href="/crop/${encodeURIComponent(crop.id)}"><i class="fas fa-up-right-from-square"></i> Open Full Crop Information Page</a></div>
    `;

    cropDetailBox.hidden = false;
    cropDetailBox.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

function closeCropDetail() {
    if (cropDetailBox) cropDetailBox.hidden = true;
    document.querySelectorAll('.crop-card').forEach(card => card.classList.remove('active'));
}

function initPasswordToggles() {
    document.querySelectorAll('.password-toggle').forEach(button => {
        button.addEventListener('click', () => {
            const target = document.getElementById(button.dataset.target);
            if (!target) return;
            const isPassword = target.type === 'password';
            target.type = isPassword ? 'text' : 'password';
            button.innerHTML = `<i class="fas ${isPassword ? 'fa-eye-slash' : 'fa-eye'}"></i>`;
            button.setAttribute('aria-label', isPassword ? 'Hide password' : 'Show password');
        });
    });
}

function initPasswordStrength() {
    const password = document.getElementById('password');
    const strength = document.getElementById('passwordStrength');
    const hint = document.getElementById('passwordHint');
    if (!password || !strength) return;
    password.addEventListener('input', () => {
        const value = password.value;
        let score = 0;
        if (value.length >= 8) score++;
        if (/[A-Z]/.test(value) && /[a-z]/.test(value)) score++;
        if (/\d/.test(value)) score++;
        if (/[^A-Za-z0-9]/.test(value)) score++;
        strength.dataset.score = String(score);
        if (hint) {
            const labels = ['Very weak', 'Weak', 'Medium', 'Strong', 'Very strong'];
            hint.textContent = value ? `Password strength: ${labels[score]}` : 'Use uppercase, lowercase, number, and special character.';
        }
    });
}

function initConfirmModal() {
    const modal = document.createElement('div');
    modal.className = 'confirm-modal-backdrop';
    modal.innerHTML = `
        <div class="confirm-modal">
            <div class="confirm-icon"><i class="fas fa-triangle-exclamation"></i></div>
            <h3>Confirm Action</h3>
            <p id="confirmMessage">Are you sure?</p>
            <div class="confirm-actions">
                <button type="button" class="btn-modal-cancel">Cancel</button>
                <button type="button" class="btn-modal-confirm">Yes, Continue</button>
            </div>
        </div>
    `;
    document.body.appendChild(modal);

    let pendingForm = null;
    document.querySelectorAll('form[data-confirm]').forEach(form => {
        form.addEventListener('submit', (event) => {
            event.preventDefault();
            pendingForm = form;
            modal.querySelector('#confirmMessage').textContent = form.dataset.confirm;
            modal.classList.add('active');
        });
    });

    modal.querySelector('.btn-modal-cancel').addEventListener('click', () => {
        pendingForm = null;
        modal.classList.remove('active');
    });

    modal.querySelector('.btn-modal-confirm').addEventListener('click', () => {
        if (pendingForm) {
            const form = pendingForm;
            pendingForm = null;
            form.submit();
        }
        modal.classList.remove('active');
    });
}

function initFlashMessages() {
    document.querySelectorAll('.flash-close').forEach(close => {
        close.addEventListener('click', () => close.parentElement.remove());
    });
    setTimeout(() => {
        document.querySelectorAll('.flash-message').forEach(message => {
            message.style.opacity = '0';
            message.style.transform = 'translateX(30px)';
            setTimeout(() => message.remove(), 300);
        });
    }, 5000);
}



// Intersection Observer for scroll animations
const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) entry.target.classList.add('visible');
    });
}, { threshold: 0.1 });

document.querySelectorAll('.stat-card, .crop-card, .feature, .admin-panel').forEach(el => observer.observe(el));
