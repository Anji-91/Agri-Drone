/* ═══════════════ Agri-Drone Dashboard — app.js ═══════════════ */

const API_BASE = 'http://localhost:5000';
let jobCount = 0;
let lastResult = null;

// ── Particle Background ─────────────────────────────────────────
(function initParticles() {
    const canvas = document.getElementById('particle-canvas');
    const ctx = canvas.getContext('2d');
    let particles = [];
    const resize = () => { canvas.width = window.innerWidth; canvas.height = window.innerHeight; };
    resize(); window.addEventListener('resize', resize);

    for (let i = 0; i < 60; i++) {
        particles.push({
            x: Math.random() * canvas.width, y: Math.random() * canvas.height,
            vx: (Math.random() - 0.5) * 0.3, vy: (Math.random() - 0.5) * 0.3,
            r: Math.random() * 2 + 0.5,
            color: ['rgba(74,222,128,', 'rgba(34,211,238,', 'rgba(167,139,250,'][Math.floor(Math.random() * 3)]
        });
    }
    function draw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        particles.forEach(p => {
            p.x += p.vx; p.y += p.vy;
            if (p.x < 0) p.x = canvas.width; if (p.x > canvas.width) p.x = 0;
            if (p.y < 0) p.y = canvas.height; if (p.y > canvas.height) p.y = 0;
            ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
            ctx.fillStyle = p.color + '0.4)'; ctx.fill();
        });
        // Draw lines between close particles
        for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 150) {
                    ctx.beginPath(); ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    ctx.strokeStyle = `rgba(74,222,128,${0.06 * (1 - dist / 150)})`;
                    ctx.lineWidth = 0.5; ctx.stroke();
                }
            }
        }
        requestAnimationFrame(draw);
    }
    draw();
})();

// ── Navigation ──────────────────────────────────────────────────
document.querySelectorAll('.nav-link').forEach(link => {
    link.addEventListener('click', (e) => {
        e.preventDefault();
        const section = link.dataset.section;
        document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
        link.classList.add('active');
        document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
        document.getElementById(section).classList.add('active');
    });
});

// ── Toast Notifications ─────────────────────────────────────────
function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    const icons = {
        success: '&#10003;', error: '&#10007;', info: '&#8505;'
    };
    toast.innerHTML = `<span>${icons[type] || ''}</span> ${message}`;
    container.appendChild(toast);
    setTimeout(() => { toast.style.opacity = '0'; toast.style.transform = 'translateX(100%)'; setTimeout(() => toast.remove(), 300); }, 4000);
}

// ── API Health Check ────────────────────────────────────────────
async function checkHealth() {
    const dot = document.querySelector('.status-dot');
    const text = document.querySelector('.status-text');
    try {
        const start = performance.now();
        const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(3000) });
        const latency = Math.round(performance.now() - start);
        if (res.ok) {
            const data = await res.json();
            dot.className = 'status-dot online';
            text.textContent = 'API Online';
            document.getElementById('api-latency').textContent = `${latency}ms latency`;
            document.getElementById('model-status-text').textContent = data.model_loaded ? 'Loaded' : 'Not Loaded';
            fetchModelInfo();
        }
    } catch {
        dot.className = 'status-dot offline';
        text.textContent = 'API Offline';
        document.getElementById('model-status-text').textContent = 'Offline';
        document.getElementById('api-latency').textContent = 'Unreachable';
    }
}

async function fetchModelInfo() {
    try {
        const res = await fetch(`${API_BASE}/model/info`);
        if (res.ok) {
            const d = await res.json();
            document.getElementById('model-name').textContent = d.name || '--';
            const params = d.total_params;
            document.getElementById('param-count').textContent =
                params > 1e6 ? `${(params / 1e6).toFixed(1)}M` : params.toLocaleString();
            document.getElementById('model-shape').textContent =
                `In: ${d.input_shape.join('x')} | Out: ${d.output_shape.join('x')}`;
        }
    } catch { /* silent */ }
}

// ── File Upload Handling ────────────────────────────────────────
let selectedFile = null;

function setupUploadZone(zoneId, inputId, onFile) {
    const zone = document.getElementById(zoneId);
    const input = document.getElementById(inputId);
    if (!zone || !input) return;

    zone.addEventListener('click', () => input.click());
    zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('drag-over'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
    zone.addEventListener('drop', (e) => {
        e.preventDefault(); zone.classList.remove('drag-over');
        if (e.dataTransfer.files.length) onFile(e.dataTransfer.files[0]);
    });
    input.addEventListener('change', () => { if (input.files.length) onFile(input.files[0]); });
}

function handleFileSelected(file) {
    selectedFile = file;
    const preview = document.getElementById('image-preview');
    const previewImg = document.getElementById('preview-img');
    if (file.type.startsWith('image/')) {
        const reader = new FileReader();
        reader.onload = (e) => { previewImg.src = e.target.result; preview.style.display = 'block'; };
        reader.readAsDataURL(file);
    } else {
        preview.style.display = 'none';
    }
    document.getElementById('run-analysis-btn').disabled = false;
    document.getElementById('run-ndvi-btn').disabled = false;
    showToast(`Selected: ${file.name}`, 'info');
    // Switch to analyze tab
    document.querySelector('[data-section="analyze"]').click();
}

setupUploadZone('dashboard-upload-zone', 'dashboard-file-input', handleFileSelected);
setupUploadZone('analyze-upload-zone', 'analyze-file-input', handleFileSelected);

document.getElementById('dashboard-browse-btn')?.addEventListener('click', (e) => {
    e.stopPropagation();
    document.getElementById('dashboard-file-input').click();
});

document.getElementById('remove-preview')?.addEventListener('click', (e) => {
    e.stopPropagation();
    selectedFile = null;
    document.getElementById('image-preview').style.display = 'none';
    document.getElementById('run-analysis-btn').disabled = true;
    document.getElementById('run-ndvi-btn').disabled = true;
    document.querySelectorAll('.sample-card').forEach(c => c.classList.remove('selected'));
});

// ── Sample Image Selection ──────────────────────────────────────
document.querySelectorAll('.sample-card').forEach(card => {
    card.addEventListener('click', async () => {
        const sampleName = card.dataset.sample;
        showToast(`Loading sample: ${sampleName}...`, 'info');

        // Highlight selected card
        document.querySelectorAll('.sample-card').forEach(c => c.classList.remove('selected'));
        card.classList.add('selected');

        try {
            const response = await fetch(`/ui/samples/${sampleName}`);
            const blob = await response.blob();
            const file = new File([blob], sampleName, { type: blob.type });
            handleFileSelected(file);
        } catch (err) {
            showToast(`Failed to load sample: ${err.message}`, 'error');
        }
    });
});

// ── Run Full Analysis ───────────────────────────────────────────
document.getElementById('run-analysis-btn')?.addEventListener('click', async () => {
    if (!selectedFile) return;
    showLoading('Running U-Net Segmentation...', 'Analyzing crop health & generating flight path');

    const formData = new FormData();
    formData.append('image', selectedFile);
    const lat = document.getElementById('origin-lat').value;
    const lon = document.getElementById('origin-lon').value;
    const res = document.getElementById('pixel-res').value;
    if (lat) formData.append('origin_lat', lat);
    if (lon) formData.append('origin_lon', lon);
    if (res) formData.append('pixel_res', res);

    // Fake progress
    let progress = 0;
    const progInterval = setInterval(() => {
        progress = Math.min(progress + Math.random() * 8, 90);
        document.getElementById('progress-fill').style.width = progress + '%';
    }, 500);

    try {
        const response = await fetch(`${API_BASE}/predict`, { method: 'POST', body: formData });
        clearInterval(progInterval);
        document.getElementById('progress-fill').style.width = '100%';

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.error || 'Analysis failed');
        }

        const result = await response.json();
        lastResult = result;
        jobCount++;
        document.getElementById('job-count').textContent = jobCount;

        displayResults(result);
        displayFlightPlan(result.flight_plan);
        showToast('Analysis complete!', 'success');
    } catch (err) {
        clearInterval(progInterval);
        showToast(`Error: ${err.message}`, 'error');
        hideLoading();
    }
});

// ── Run NDVI Only ───────────────────────────────────────────────
document.getElementById('run-ndvi-btn')?.addEventListener('click', async () => {
    if (!selectedFile) return;
    showLoading('Computing NDVI...', 'Quick vegetation index analysis');

    const formData = new FormData();
    formData.append('image', selectedFile);

    try {
        const response = await fetch(`${API_BASE}/predict/ndvi-only`, { method: 'POST', body: formData });
        if (!response.ok) throw new Error('NDVI analysis failed');
        const result = await response.json();
        displayNdviResults(result);
        jobCount++;
        document.getElementById('job-count').textContent = jobCount;
        showToast('NDVI analysis complete!', 'success');
    } catch (err) {
        showToast(`Error: ${err.message}`, 'error');
        hideLoading();
    }
});

// ── Display Helpers ─────────────────────────────────────────────
function showLoading(title, detail) {
    document.getElementById('empty-state').style.display = 'none';
    document.getElementById('results-content').style.display = 'none';
    document.getElementById('ndvi-results-content').style.display = 'none';
    document.getElementById('loading-state').style.display = 'block';
    document.getElementById('loading-text').textContent = title;
    document.getElementById('loading-detail').textContent = detail;
    document.getElementById('progress-fill').style.width = '0%';
}

function hideLoading() {
    document.getElementById('loading-state').style.display = 'none';
    document.getElementById('empty-state').style.display = 'block';
}

function displayResults(result) {
    document.getElementById('loading-state').style.display = 'none';
    document.getElementById('empty-state').style.display = 'none';
    document.getElementById('ndvi-results-content').style.display = 'none';
    document.getElementById('results-content').style.display = 'block';

    // Images
    if (result.artefacts) {
        document.getElementById('seg-map-img').src = `${API_BASE}${result.artefacts.segmentation}`;
        document.getElementById('flight-path-img').src = `${API_BASE}${result.artefacts.flight_path}`;
    }

    // NDVI stats
    if (result.ndvi_stats) {
        document.getElementById('ndvi-min').textContent = result.ndvi_stats.min?.toFixed(4) || '--';
        document.getElementById('ndvi-mean').textContent = result.ndvi_stats.mean?.toFixed(4) || '--';
        document.getElementById('ndvi-max').textContent = result.ndvi_stats.max?.toFixed(4) || '--';
    }

    // Class distribution
    const classBars = document.getElementById('class-bars');
    classBars.innerHTML = '';
    if (result.class_stats) {
        const classes = [
            { name: 'Non-Crop', key: 'Non-Crop', cls: 'non-crop' },
            { name: 'Healthy', key: 'Healthy', cls: 'healthy' },
            { name: 'Stressed', key: 'Stressed', cls: 'stressed' }
        ];
        classes.forEach(c => {
            const stat = result.class_stats[c.key];
            if (!stat) return;
            const pct = stat.percent || 0;
            classBars.innerHTML += `
                <div class="class-bar-item">
                    <span class="class-bar-label">${c.name}</span>
                    <div class="class-bar-track">
                        <div class="class-bar-fill ${c.cls}" style="width:${pct}%">
                            <span>${pct}%</span>
                        </div>
                    </div>
                </div>`;
        });
    }

    // Metrics
    const metricsGrid = document.getElementById('metrics-grid');
    metricsGrid.innerHTML = '';
    if (result.metrics) {
        const metricsList = [
            { label: 'Pixel Accuracy', value: result.metrics.pixel_accuracy },
            { label: 'Mean IoU', value: result.metrics.mean_iou },
        ];
        if (result.metrics.per_class_iou) {
            Object.entries(result.metrics.per_class_iou).forEach(([k, v]) => {
                metricsList.push({ label: `IoU: ${k}`, value: v });
            });
        }
        metricsList.forEach(m => {
            metricsGrid.innerHTML += `
                <div class="metric-item">
                    <span class="metric-label">${m.label}</span>
                    <span class="metric-value">${(m.value * 100).toFixed(1)}%</span>
                </div>`;
        });
    }
}

function displayNdviResults(result) {
    document.getElementById('loading-state').style.display = 'none';
    document.getElementById('empty-state').style.display = 'none';
    document.getElementById('results-content').style.display = 'none';
    document.getElementById('ndvi-results-content').style.display = 'block';

    if (result.ndvi_stats) {
        document.getElementById('ndvi-only-min').textContent = result.ndvi_stats.min?.toFixed(4) || '--';
        document.getElementById('ndvi-only-mean').textContent = result.ndvi_stats.mean?.toFixed(4) || '--';
        document.getElementById('ndvi-only-max').textContent = result.ndvi_stats.max?.toFixed(4) || '--';
        document.getElementById('ndvi-only-std').textContent = result.ndvi_stats.std?.toFixed(4) || '--';
    }

    const classBars = document.getElementById('ndvi-class-bars');
    classBars.innerHTML = '';
    if (result.class_pixel_pct) {
        [
            { name: 'Non-Crop', key: 'Non-Crop', cls: 'non-crop' },
            { name: 'Healthy', key: 'Healthy', cls: 'healthy' },
            { name: 'Stressed', key: 'Stressed', cls: 'stressed' }
        ].forEach(c => {
            const pct = result.class_pixel_pct[c.key] || 0;
            classBars.innerHTML += `
                <div class="class-bar-item">
                    <span class="class-bar-label">${c.name}</span>
                    <div class="class-bar-track">
                        <div class="class-bar-fill ${c.cls}" style="width:${pct}%">
                            <span>${pct}%</span>
                        </div>
                    </div>
                </div>`;
        });
    }
}

function displayFlightPlan(plan) {
    if (!plan) return;
    document.getElementById('flight-empty').style.display = 'none';
    document.getElementById('flight-data').style.display = 'block';

    const s = plan.summary;
    document.getElementById('fp-waypoints').textContent = s.total_waypoints;
    document.getElementById('fp-distance').textContent = `${s.total_distance_m} m`;
    document.getElementById('fp-time').textContent = `${s.estimated_time_min} min`;
    document.getElementById('fp-stressed').textContent = `${s.stressed_area_pct}%`;
    document.getElementById('zone-count').textContent = `${s.n_zones} zones`;

    // Zones table
    const tbody = document.getElementById('zones-tbody');
    tbody.innerHTML = '';
    (plan.zones || []).forEach(z => {
        const severityPct = Math.round((z.severity_score || 0) * 100);
        tbody.innerHTML += `<tr>
            <td>${z.zone_id}</td>
            <td>${z.pixel_count.toLocaleString()}</td>
            <td><div class="severity-bar"><div class="severity-fill" style="width:${severityPct}%"></div></div>${severityPct}%</td>
            <td>(${z.centroid_px?.[0]?.toFixed(0)}, ${z.centroid_px?.[1]?.toFixed(0)})</td>
            <td>${z.centroid_gps ? `${z.centroid_gps[0].toFixed(5)}, ${z.centroid_gps[1].toFixed(5)}` : '--'}</td>
        </tr>`;
    });

    // Draw waypoints on canvas
    drawWaypointsCanvas(plan);
}

function drawWaypointsCanvas(plan) {
    const canvas = document.getElementById('waypoints-canvas');
    const ctx = canvas.getContext('2d');
    const wps = plan.waypoints || [];
    if (!wps.length) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = 600 * dpr; canvas.height = 400 * dpr;
    canvas.style.width = '600px'; canvas.style.height = '400px';
    ctx.scale(dpr, dpr);

    // Find bounds
    let minR = Infinity, maxR = -Infinity, minC = Infinity, maxC = -Infinity;
    wps.forEach(w => { minR = Math.min(minR, w.row_px); maxR = Math.max(maxR, w.row_px); minC = Math.min(minC, w.col_px); maxC = Math.max(maxC, w.col_px); });

    const pad = 40;
    const scaleX = (600 - pad * 2) / Math.max(maxC - minC, 1);
    const scaleY = (400 - pad * 2) / Math.max(maxR - minR, 1);
    const scale = Math.min(scaleX, scaleY);
    const offX = pad + (600 - pad * 2 - (maxC - minC) * scale) / 2;
    const offY = pad + (400 - pad * 2 - (maxR - minR) * scale) / 2;

    const tx = (c) => offX + (c - minC) * scale;
    const ty = (r) => offY + (r - minR) * scale;

    // Background
    ctx.fillStyle = '#0d1117'; ctx.fillRect(0, 0, 600, 400);

    // Grid
    ctx.strokeStyle = 'rgba(255,255,255,0.04)'; ctx.lineWidth = 0.5;
    for (let x = 0; x < 600; x += 30) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 400); ctx.stroke(); }
    for (let y = 0; y < 400; y += 30) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(600, y); ctx.stroke(); }

    // Draw zones as rects
    (plan.zones || []).forEach(z => {
        if (!z.bbox) return;
        const x1 = tx(z.bbox.col_min), y1 = ty(z.bbox.row_min);
        const w = (z.bbox.col_max - z.bbox.col_min) * scale;
        const h = (z.bbox.row_max - z.bbox.row_min) * scale;
        ctx.fillStyle = 'rgba(248,113,113,0.08)';
        ctx.strokeStyle = 'rgba(248,113,113,0.3)';
        ctx.lineWidth = 1;
        ctx.fillRect(x1, y1, w, h);
        ctx.strokeRect(x1, y1, w, h);
    });

    // Draw path lines
    ctx.lineWidth = 1.5;
    for (let i = 1; i < wps.length; i++) {
        ctx.beginPath();
        ctx.moveTo(tx(wps[i-1].col_px), ty(wps[i-1].row_px));
        ctx.lineTo(tx(wps[i].col_px), ty(wps[i].row_px));
        ctx.strokeStyle = wps[i].action === 'spray' ? 'rgba(74,222,128,0.6)' : 'rgba(34,211,238,0.4)';
        ctx.stroke();
    }

    // Draw waypoint dots
    wps.forEach((w, i) => {
        const x = tx(w.col_px), y = ty(w.row_px);
        ctx.beginPath(); ctx.arc(x, y, w.action === 'spray' ? 3 : 2, 0, Math.PI * 2);
        ctx.fillStyle = w.action === 'spray' ? '#4ade80' : '#22d3ee';
        ctx.fill();
    });

    // Start / End markers
    if (wps.length) {
        ctx.beginPath(); ctx.arc(tx(wps[0].col_px), ty(wps[0].row_px), 6, 0, Math.PI * 2);
        ctx.strokeStyle = '#4ade80'; ctx.lineWidth = 2; ctx.stroke();
        ctx.beginPath(); ctx.arc(tx(wps[wps.length-1].col_px), ty(wps[wps.length-1].row_px), 6, 0, Math.PI * 2);
        ctx.strokeStyle = '#f87171'; ctx.lineWidth = 2; ctx.stroke();
    }

    // Legend
    ctx.font = '11px Inter, sans-serif'; ctx.fillStyle = 'rgba(255,255,255,0.4)';
    ctx.fillText('● Start', 12, 390); ctx.fillText('● End', 70, 390);
    ctx.fillStyle = '#4ade80'; ctx.fillText('●', 12, 390);
    ctx.fillStyle = '#f87171'; ctx.fillText('●', 70, 390);
}

// ── Download JSON ───────────────────────────────────────────────
document.getElementById('download-json-btn')?.addEventListener('click', () => {
    if (!lastResult?.flight_plan) return;
    const blob = new Blob([JSON.stringify(lastResult.flight_plan, null, 2)], { type: 'application/json' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
    a.download = `flight_plan_${lastResult.job_id || 'export'}.json`;
    a.click(); URL.revokeObjectURL(a.href);
    showToast('Flight plan JSON downloaded', 'success');
});

// ── Refresh Button ──────────────────────────────────────────────
document.getElementById('refresh-health-btn')?.addEventListener('click', () => {
    checkHealth();
    showToast('Refreshing API status...', 'info');
});

// ── Initialize ──────────────────────────────────────────────────
checkHealth();
setInterval(checkHealth, 30000);
