document.addEventListener('DOMContentLoaded', () => {
    // --- Application State ---
    let currentK = 3;
    let customerData = [];      // Full array of clustering points
    let originalData = [];      // Raw dataset preview
    let tablePage = 1;
    const tableLimit = 15;
    let tableSearchQuery = '';

    // Color definitions for Plotly charts (matching CSS variables)
    const colorMap = {
        'emerald': '#10b981',
        'blue': '#3b82f6',
        'amber': '#f59e0b',
        'purple': '#a855f7',
        'pink': '#ec4899',
        'indigo': '#6366f1',
        'cyan': '#00f2fe',
        'violet': '#8a2be2'
    };

    // --- DOM Elements ---
    const sidebarNavItems = document.querySelectorAll('.sidebar-nav li');
    const tabPanes = document.querySelectorAll('.tab-content');
    const vizTabs = document.querySelectorAll('.btn-tab');
    const vizPanes = document.querySelectorAll('.tab-pane');
    
    // Controls
    const kSlider = document.getElementById('k-slider');
    const kValDisplay = document.getElementById('k-val-display');
    const runClusterBtn = document.getElementById('run-cluster-btn');
    const samplesInput = document.getElementById('samples-input');
    const regenerateBtn = document.getElementById('regenerate-btn');
    
    // Stats
    const topStatSamples = document.getElementById('top-stat-samples');
    const topStatNulls = document.getElementById('top-stat-nulls');
    const topStatK = document.getElementById('top-stat-k');
    
    // Prediction Form & Result
    const predictionForm = document.getElementById('prediction-form');
    const predResultCard = document.getElementById('pred-result-card');
    const initialResultState = predResultCard.querySelector('.initial-result-state');
    const activeResultState = predResultCard.querySelector('.active-result-state');
    const predResultBadge = document.getElementById('pred-result-badge');
    const predResultTitle = document.getElementById('pred-result-title');
    const predResultAction = document.getElementById('pred-result-action');
    const predResultDesc = document.getElementById('pred-result-desc');
    const predResultId = document.getElementById('pred-result-id');
    const predResultPct = document.getElementById('pred-result-pct');
    
    // Table
    const tableBody = document.getElementById('customer-table-body');
    const tableSearch = document.getElementById('table-search');
    const downloadCsvBtn = document.getElementById('download-csv-btn');
    const paginationText = document.getElementById('pagination-text');
    const prevPageBtn = document.getElementById('prev-page-btn');
    const nextPageBtn = document.getElementById('next-page-btn');

    // --- Navigation Router ---
    sidebarNavItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            const targetSection = item.getAttribute('data-section');
            
            // Toggle active menu item
            sidebarNavItems.forEach(nav => nav.classList.remove('active'));
            item.classList.add('active');
            
            // Toggle active tab content
            tabPanes.forEach(pane => {
                pane.classList.remove('active');
                if (pane.id === targetSection) {
                    pane.classList.add('active');
                }
            });
            
            // Trigger Plotly resize when switching to dashboard tab
            if (targetSection === 'dashboard-section') {
                const graph2d = document.getElementById('cluster-chart-2d');
                const graph3d = document.getElementById('cluster-chart-3d');
                const elbowChart = document.getElementById('elbow-chart');
                if (graph2d && graph2d.data) Plotly.Plots.resize(graph2d);
                if (graph3d && graph3d.data) Plotly.Plots.resize(graph3d);
                if (elbowChart && elbowChart.data) Plotly.Plots.resize(elbowChart);
            }
        });
    });

    // --- Visualization Tab Router ---
    vizTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const targetTab = tab.getAttribute('data-tab');
            
            vizTabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            
            vizPanes.forEach(pane => {
                pane.classList.remove('active');
                if (pane.id === targetTab) {
                    pane.classList.add('active');
                    // Force Plotly resize on tab display change
                    const chartId = targetTab === 'pca2d-tab' ? 'cluster-chart-2d' : 'cluster-chart-3d';
                    const chart = document.getElementById(chartId);
                    if (chart && chart.data) {
                        setTimeout(() => Plotly.Plots.resize(chart), 50);
                    }
                }
            });
        });
    });

    // --- Range Slider sync ---
    kSlider.addEventListener('input', (e) => {
        kValDisplay.textContent = e.target.value;
    });

    // --- API Interactions ---

    // 1. Load System Status and preview statistics
    async function loadStatus() {
        try {
            const response = await fetch('/api/status');
            const data = await response.json();
            
            originalData = data.preview;
            topStatSamples.textContent = data.shape[0];
            
            // Sum missing values to show imputed status
            const missingSum = Object.values(data.missing_values).reduce((a, b) => a + b, 0);
            topStatNulls.textContent = missingSum;
            
        } catch (error) {
            console.error("Error loading system status:", error);
        }
    }

    // 2. Fetch and Render Elbow Method Line Plot
    async function loadElbow() {
        const elbowContainer = document.getElementById('elbow-chart');
        try {
            const response = await fetch('/api/elbow');
            const data = await response.json();
            
            const trace = {
                x: data.k_range,
                y: data.inertias,
                type: 'scatter',
                mode: 'lines+markers',
                line: {
                    color: '#3b82f6',
                    width: 3,
                    shape: 'spline'
                },
                marker: {
                    size: 8,
                    color: '#60a5fa',
                    border: { width: 1, color: '#ffffff' }
                },
                name: 'Inertia'
            };
            
            // Highlight the recommended elbow point K=3 with a circle annotation
            const elbowK = 3;
            const elbowInertia = data.inertias[data.k_range.indexOf(elbowK)];

            const layout = {
                autosize: true,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                margin: { l: 50, r: 20, t: 20, b: 40 },
                xaxis: {
                    title: 'Number of Clusters (K)',
                    gridcolor: 'rgba(255,255,255,0.05)',
                    tickcolor: 'rgba(255,255,255,0.1)',
                    titlefont: { color: '#9ca3af', size: 12 },
                    tickfont: { color: '#6b7280' },
                    dtick: 1
                },
                yaxis: {
                    title: 'Inertia (Within-Cluster Sum of Squares)',
                    gridcolor: 'rgba(255,255,255,0.05)',
                    tickcolor: 'rgba(255,255,255,0.1)',
                    titlefont: { color: '#9ca3af', size: 12 },
                    tickfont: { color: '#6b7280' }
                },
                annotations: [{
                    x: elbowK,
                    y: elbowInertia,
                    xref: 'x',
                    yref: 'y',
                    text: 'Recommended Elbow (K=3)',
                    showarrow: true,
                    arrowhead: 2,
                    arrowsize: 1,
                    arrowwidth: 2,
                    arrowcolor: '#10b981',
                    ax: 50,
                    ay: -40,
                    font: {
                        color: '#10b981',
                        family: 'Inter, sans-serif',
                        size: 11,
                        weight: 'bold'
                    },
                    bgcolor: 'rgba(16, 185, 129, 0.1)',
                    bordercolor: '#10b981',
                    borderwidth: 1,
                    borderpad: 4
                }],
                hovermode: 'closest'
            };
            
            elbowContainer.innerHTML = '';
            Plotly.newPlot('elbow-chart', [trace], layout, {responsive: true, displayModeBar: false});
            
        } catch (error) {
            console.error("Error loading Elbow graph:", error);
            elbowContainer.innerHTML = `<div class="chart-error"><i class="fa-solid fa-triangle-exclamation"></i> Failed to compute elbow curve.</div>`;
        }
    }

    // 3. Run K-Means and update visualizations/segments
    async function runClustering(kValue) {
        currentK = kValue;
        topStatK.textContent = currentK;
        
        // Show loading animations
        document.getElementById('cluster-chart-2d').innerHTML = `<div class="chart-loader"><i class="fa-solid fa-spinner fa-spin"></i> Fitting K-Means (K=${kValue})...</div>`;
        document.getElementById('cluster-chart-3d').innerHTML = `<div class="chart-loader"><i class="fa-solid fa-spinner fa-spin"></i> Updating 3D projections...</div>`;
        document.getElementById('segment-profiles-grid').innerHTML = `<div class="card-loader"><i class="fa-solid fa-spinner fa-spin"></i> Executing Segment Profiling...</div>`;
        
        try {
            const response = await fetch('/api/cluster', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ k: kValue })
            });
            const data = await response.json();
            
            customerData = data.points;
            
            // Render Segment Profile Cards
            renderSegmentProfiles(data.segments);
            
            // Draw 2D Scatter Plot
            draw2DChart(data.points, data.segments);
            
            // Draw 3D Scatter Plot
            draw3DChart(data.points, data.segments);
            
            // Refresh customer table on first page
            tablePage = 1;
            renderCustomerTable();
            
        } catch (error) {
            console.error("Error running clustering:", error);
            const errMsg = `<div class="chart-error"><i class="fa-solid fa-triangle-exclamation"></i> Clustering failed. Ensure flask server is alive.</div>`;
            document.getElementById('cluster-chart-2d').innerHTML = errMsg;
            document.getElementById('cluster-chart-3d').innerHTML = errMsg;
            document.getElementById('segment-profiles-grid').innerHTML = errMsg;
        }
    }

    // --- Dynamic Component Renderers ---

    // Render segment cards in dashboard
    function renderSegmentProfiles(segments) {
        const grid = document.getElementById('segment-profiles-grid');
        grid.innerHTML = '';
        
        segments.forEach(segment => {
            const card = document.createElement('div');
            card.className = `segment-card ${segment.color}`;
            
            // Format currency
            const fmtSpend = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(segment.avg_spending);
            const fmtOrder = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(segment.avg_order_value);
            
            card.innerHTML = `
                <div class="segment-card-header">
                    <div>
                        <h4>${segment.label}</h4>
                        <span class="action-label">Recommended Action</span>
                    </div>
                    <span class="badge badge-${segment.color}">${segment.badge}</span>
                </div>
                
                <div class="action-box">
                    <i class="fa-solid fa-bullseye"></i> ${segment.action}
                </div>
                
                <p class="segment-desc">${segment.description}</p>
                
                <div class="divider" style="margin: 0.5rem 0;"></div>
                
                <div class="segment-stats-mini">
                    <div class="mini-stat">
                        <span>Avg Spending</span>
                        <strong>${fmtSpend}</strong>
                    </div>
                    <div class="mini-stat">
                        <span>Frequency</span>
                        <strong>${segment.avg_frequency} purch/yr</strong>
                    </div>
                    <div class="mini-stat">
                        <span>Avg Recency</span>
                        <strong>${segment.avg_recency} days</strong>
                    </div>
                    <div class="mini-stat">
                        <span>Segment Size</span>
                        <strong>${segment.size} (${segment.percentage}%)</strong>
                    </div>
                    <div class="mini-stat">
                        <span>Avg Order Val</span>
                        <strong>${fmtOrder}</strong>
                    </div>
                    <div class="mini-stat">
                        <span>Top Location</span>
                        <strong>${segment.top_location}</strong>
                    </div>
                </div>
            `;
            grid.appendChild(card);
        });
    }

    // Draw 2D Scatter Plot
    function draw2DChart(points, segments) {
        const traces = {};
        
        // Group points by cluster id
        points.forEach(pt => {
            if (!traces[pt.Cluster]) {
                const segInfo = segments.find(s => s.cluster_id === pt.Cluster);
                traces[pt.Cluster] = {
                    x: [],
                    y: [],
                    text: [],
                    type: 'scatter',
                    mode: 'markers',
                    name: segInfo ? segInfo.label : `Cluster ${pt.Cluster}`,
                    marker: {
                        size: 7,
                        color: colorMap[pt.color] || '#ffffff',
                        opacity: 0.75,
                        line: {
                            color: 'rgba(0,0,0,0.1)',
                            width: 0.5
                        }
                    }
                };
            }
            
            traces[pt.Cluster].x.push(pt.pca_x);
            traces[pt.Cluster].y.push(pt.pca_y);
            
            // Tooltip text
            const tooltip = `
                <b>${pt.CustomerID}</b> (${pt.Location})<br>
                Spending: ₹${pt.Spending.toLocaleString('en-IN', {maximumFractionDigits: 0})}/yr<br>
                Frequency: ${pt.Frequency} times/yr<br>
                Recency: ${pt.Recency} days<br>
                Age: ${pt.Age} yrs
            `;
            traces[pt.Cluster].text.push(tooltip);
        });
        
        const data = Object.values(traces);
        
        const layout = {
            autosize: true,
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            margin: { l: 40, r: 20, t: 20, b: 40 },
            hovermode: 'closest',
            xaxis: {
                title: 'Principal Component 1',
                gridcolor: 'rgba(255,255,255,0.05)',
                tickcolor: 'rgba(255,255,255,0.1)',
                titlefont: { color: '#9ca3af', size: 12 },
                tickfont: { color: '#6b7280' }
            },
            yaxis: {
                title: 'Principal Component 2',
                gridcolor: 'rgba(255,255,255,0.05)',
                tickcolor: 'rgba(255,255,255,0.1)',
                titlefont: { color: '#9ca3af', size: 12 },
                tickfont: { color: '#6b7280' }
            },
            legend: {
                font: { color: '#d1d5db', size: 11 },
                orientation: 'h',
                y: -0.2
            }
        };
        
        const config = {
            responsive: true,
            displaylogo: false,
            modeBarButtonsToRemove: ['select2d', 'lasso2d']
        };
        
        document.getElementById('cluster-chart-2d').innerHTML = '';
        Plotly.newPlot('cluster-chart-2d', data, layout, config);
    }

    // Draw 3D Scatter Plot
    function draw3DChart(points, segments) {
        const traces = {};
        
        points.forEach(pt => {
            if (!traces[pt.Cluster]) {
                const segInfo = segments.find(s => s.cluster_id === pt.Cluster);
                traces[pt.Cluster] = {
                    x: [],
                    y: [],
                    z: [],
                    text: [],
                    type: 'scatter3d',
                    mode: 'markers',
                    name: segInfo ? segInfo.badge : `Cluster ${pt.Cluster}`,
                    marker: {
                        size: 4,
                        color: colorMap[pt.color] || '#ffffff',
                        opacity: 0.8
                    }
                };
            }
            
            traces[pt.Cluster].x.push(pt.pca_x3);
            traces[pt.Cluster].y.push(pt.pca_y3);
            traces[pt.Cluster].z.push(pt.pca_z3);
            
            const tooltip = `
                <b>${pt.CustomerID}</b><br>
                Spending: ₹${pt.Spending.toLocaleString('en-IN', {maximumFractionDigits: 0})}<br>
                Frequency: ${pt.Frequency}<br>
                Recency: ${pt.Recency}d<br>
                Age: ${pt.Age}
            `;
            traces[pt.Cluster].text.push(tooltip);
        });
        
        const data = Object.values(traces);
        
        const layout = {
            autosize: true,
            paper_bgcolor: 'rgba(0,0,0,0)',
            margin: { l: 0, r: 0, t: 0, b: 0 },
            scene: {
                xaxis: {
                    title: 'PC 1',
                    backgroundcolor: 'rgba(0,0,0,0)',
                    gridcolor: 'rgba(255,255,255,0.05)',
                    titlefont: { color: '#9ca3af', size: 10 },
                    tickfont: { color: '#6b7280' }
                },
                yaxis: {
                    title: 'PC 2',
                    backgroundcolor: 'rgba(0,0,0,0)',
                    gridcolor: 'rgba(255,255,255,0.05)',
                    titlefont: { color: '#9ca3af', size: 10 },
                    tickfont: { color: '#6b7280' }
                },
                zaxis: {
                    title: 'PC 3',
                    backgroundcolor: 'rgba(0,0,0,0)',
                    gridcolor: 'rgba(255,255,255,0.05)',
                    titlefont: { color: '#9ca3af', size: 10 },
                    tickfont: { color: '#6b7280' }
                }
            },
            legend: {
                font: { color: '#d1d5db', size: 11 },
                orientation: 'h',
                y: 0.05,
                x: 0
            }
        };
        
        const config = {
            responsive: true,
            displaylogo: false
        };
        
        document.getElementById('cluster-chart-3d').innerHTML = '';
        Plotly.newPlot('cluster-chart-3d', data, layout, config);
    }

    // --- Customer Table Renderer ---
    function renderCustomerTable() {
        tableBody.innerHTML = '';
        
        // Filter customer data based on search bar
        let filtered = customerData;
        if (tableSearchQuery) {
            const query = tableSearchQuery.toLowerCase();
            filtered = customerData.filter(pt => 
                pt.CustomerID.toLowerCase().includes(query) || 
                pt.Location.toLowerCase().includes(query) ||
                `cluster ${pt.Cluster}`.includes(query) ||
                (pt.label && pt.label.toLowerCase().includes(query))
            );
        }
        
        const totalRecords = filtered.length;
        const totalPages = Math.ceil(totalRecords / tableLimit) || 1;
        
        // Boundaries
        if (tablePage > totalPages) tablePage = totalPages;
        if (tablePage < 1) tablePage = 1;
        
        const start = (tablePage - 1) * tableLimit;
        const end = Math.min(start + tableLimit, totalRecords);
        
        const pageRecords = filtered.slice(start, end);
        
        // Display info
        if (totalRecords === 0) {
            tableBody.innerHTML = `<tr><td colspan="8" style="text-align: center; color: var(--text-muted); padding: 2rem;">No matching records found.</td></tr>`;
            paginationText.textContent = `Showing 0 to 0 of 0 records`;
            prevPageBtn.disabled = true;
            nextPageBtn.disabled = true;
            return;
        }
        
        paginationText.textContent = `Showing ${start + 1} to ${end} of ${totalRecords} records`;
        prevPageBtn.disabled = tablePage === 1;
        nextPageBtn.disabled = tablePage === totalPages;
        
        pageRecords.forEach(pt => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><strong>${pt.CustomerID}</strong></td>
                <td>₹${pt.Spending.toLocaleString('en-IN', {maximumFractionDigits: 0})}</td>
                <td>${pt.Frequency}</td>
                <td>${pt.Recency} days</td>
                <td>₹${pt.AvgOrderValue.toLocaleString('en-IN', {maximumFractionDigits: 0})}</td>
                <td>${pt.Age}</td>
                <td>${pt.Location}</td>
                <td><span class="tag-cluster ${pt.color}">${pt.color.toUpperCase()} (ID: ${pt.Cluster})</span></td>
            `;
            tableBody.appendChild(tr);
        });
    }

    // Search input handler
    tableSearch.addEventListener('input', (e) => {
        tableSearchQuery = e.target.value;
        tablePage = 1;
        renderCustomerTable();
    });

    // Pagination Click handlers
    prevPageBtn.addEventListener('click', () => {
        if (tablePage > 1) {
            tablePage--;
            renderCustomerTable();
        }
    });

    nextPageBtn.addEventListener('click', () => {
        tablePage++;
        renderCustomerTable();
    });

    // Run clustering button action
    runClusterBtn.addEventListener('click', () => {
        const kValue = parseInt(kSlider.value);
        runClustering(kValue);
    });

    // Regenerate synthetic dataset action
    regenerateBtn.addEventListener('click', async () => {
        const size = parseInt(samplesInput.value);
        if (size < 100 || size > 2000) {
            alert("Please enter a size between 100 and 2000");
            return;
        }
        
        regenerateBtn.disabled = true;
        regenerateBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Generating...`;
        
        try {
            const response = await fetch('/api/generate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ num_samples: size })
            });
            const data = await response.json();
            
            if (data.success) {
                // Reload metadata stats
                await loadStatus();
                // Recompute elbow curves
                await loadElbow();
                // Rerun clustering with current slider value
                const kVal = parseInt(kSlider.value);
                await runClustering(kVal);
            }
        } catch (error) {
            console.error("Error regenerating dataset:", error);
            alert("Failed to regenerate data.");
        } finally {
            regenerateBtn.disabled = false;
            regenerateBtn.innerHTML = `<i class="fa-solid fa-arrows-rotate"></i> Regenerate`;
        }
    });

    // --- Live Classification Submit ---
    predictionForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const runBtn = predictionForm.querySelector('button[type="submit"]');
        runBtn.disabled = true;
        runBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Classifying...`;
        
        const payload = {
            Spending: parseFloat(document.getElementById('pred-spending').value),
            Frequency: parseFloat(document.getElementById('pred-frequency').value),
            Recency: parseFloat(document.getElementById('pred-recency').value),
            AvgOrderValue: parseFloat(document.getElementById('pred-order-value').value),
            Age: parseFloat(document.getElementById('pred-age').value),
            Location: document.getElementById('pred-location').value
        };

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await response.json();
            
            if (data.success) {
                // Populate result details
                predResultBadge.textContent = data.badge;
                predResultTitle.textContent = data.label;
                predResultAction.innerHTML = `<i class="fa-solid fa-bullseye"></i> ${data.action}`;
                predResultDesc.textContent = data.description;
                predResultId.textContent = data.cluster_id;
                
                // Estimate size percentage based on current models in javascript
                const activeSegment = customerData.filter(pt => pt.Cluster === data.cluster_id);
                const pctVal = ((activeSegment.length / customerData.length) * 100).toFixed(1);
                predResultPct.textContent = `${pctVal}%`;
                
                // Clear colors and set active theme color
                predResultCard.className = `dashboard-card prediction-result-card ${data.color}`;
                
                // Switch states with smooth transitions
                initialResultState.classList.add('hidden');
                activeResultState.classList.remove('hidden');
            } else {
                alert("Model prediction error: " + data.error);
            }
        } catch (error) {
            console.error("Error predicting cluster:", error);
            alert("Network error: Could not predict segment.");
        } finally {
            runBtn.disabled = false;
            runBtn.innerHTML = `<i class="fa-solid fa-magnifying-glass-chart"></i> Run Classifier`;
        }
    });

    // --- CSV Download Builder (Pure Client-side implementation) ---
    downloadCsvBtn.addEventListener('click', () => {
        if (!customerData || customerData.length === 0) return;
        
        // Build CSV string
        const headers = ["CustomerID", "Spending", "Frequency", "Recency", "AvgOrderValue", "Age", "Location", "ClusterID"];
        const rows = customerData.map(pt => [
            pt.CustomerID,
            pt.Spending.toFixed(2),
            pt.Frequency,
            pt.Recency,
            pt.AvgOrderValue.toFixed(2),
            pt.Age,
            pt.Location,
            pt.Cluster
        ]);
        
        const csvContent = [headers.join(","), ...rows.map(e => e.join(","))].join("\n");
        const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.setAttribute("href", url);
        link.setAttribute("download", `customer_segments_k${currentK}.csv`);
        document.body.appendChild(link); // Required for FF
        
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
    });

    // --- Initial Bootloader Sequence ---
    async function initializeEngine() {
        await loadStatus();     // Load basic data shape
        await loadElbow();      // Load inertia plots
        await runClustering(3); // Set cluster default as K=3
    }
    
    initializeEngine();
});
