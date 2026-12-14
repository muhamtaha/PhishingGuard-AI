(() => {
    "use strict";

    const MAX_CONCURRENT_REQUESTS = 3;
    const MAX_RESULTS = 15;

    const analyses = new Map();
    const queue = [];

    let activeRequests = 0;
    let scanScheduled = false;

    // Add styles to Google search page
    function addStyles() {
        if (document.getElementById("pg-search-styles")) return;

        const style = document.createElement("style");
        style.id = "pg-search-styles";

        style.textContent = `
            .pg-container {
                margin-top: 8px;
                font-family: Arial, sans-serif;
            }

            .pg-badge {
                border: 0;
                border-radius: 5px;
                padding: 6px 10px;
                font-size: 12px;
                font-weight: 600;
                cursor: pointer;
                text-align: left;
            }

            .pg-safe {
                background: #e6f4ea;
                color: #137333;
            }

            .pg-danger {
                background: #fce8e6;
                color: #c5221f;
            }

            .pg-loading {
                background: #f1f3f4;
                color: #5f6368;
                cursor: wait;
            }

            .pg-error {
                background: #fef7e0;
                color: #8a5a00;
            }

            .pg-details {
                margin-top: 8px;
                padding: 12px;
                border: 1px solid #dadce0;
                border-radius: 8px;
                background: #fff;
                color: #202124;
                font-size: 12px;
                line-height: 1.6;
                max-width: 520px;
            }

            .pg-details[hidden] {
                display: none;
            }

            .pg-details h4 {
                margin: 8px 0 5px;
                font-size: 13px;
            }

            .pg-details ul {
                margin: 4px 0 10px;
                padding-left: 20px;
            }

            .pg-feature-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 4px 12px;
                overflow-wrap: anywhere;
            }

            .pg-feature {
                padding: 3px 0;
                border-bottom: 1px solid #eee;
            }

            .pg-disclaimer {
                color: #5f6368;
                font-size: 11px;
                margin-top: 10px;
            }
        `;

        document.head.appendChild(style);
    }

    // Find Google search results
    function getSearchResults() {
        const containers = document.querySelectorAll("#search .MjjYud");
        const results = [];

        containers.forEach((container) => {
            if (container.closest("#tads, #tadsb, [data-text-ad]")) {
                return;
            }

            if (container.querySelector(".pg-container")) {
                return;
            }

            const heading = container.querySelector("h3");
            const link = heading?.closest("a");

            if (!link?.href) return;

            try {
                const url = new URL(link.href);

                if (!["http:", "https:"].includes(url.protocol)) {
                    return;
                }

                if (
                    url.hostname === "google.com" ||
                    url.hostname.endsWith(".google.com")
                ) {
                    return;
                }

                results.push({
                    container,
                    url: url.href
                });

            } catch {
                // Ignore invalid URLs.
            }
        });

        return results.slice(0, MAX_RESULTS);
    }

    // Create badge and details interface
    function createInterface(container) {
        const wrapper = document.createElement("div");
        wrapper.className = "pg-container";

        const badge = document.createElement("button");
        badge.type = "button";
        badge.className = "pg-badge pg-loading";
        badge.textContent = "PhishingGuard AI: Analyzing...";
        badge.setAttribute("aria-expanded", "false");

        const details = document.createElement("div");
        details.className = "pg-details";
        details.hidden = true;

        badge.addEventListener("click", () => {
            details.hidden = !details.hidden;

            badge.setAttribute(
                "aria-expanded",
                String(!details.hidden)
            );
        });

        wrapper.append(badge, details);
        container.appendChild(wrapper);

        return {
            badge,
            details
        };
    }

    // Generate warning signals from extracted features
    function addFeatureSignals(features) {
        const signals = [];

        if (features.has_ip_address === 1) {
            signals.push("Hostname is an IP address.");
        }

        if (features.scheme_http === 1) {
            signals.push("URL uses HTTP rather than HTTPS.");
        }

        if (features.scheme_missing === 1) {
            signals.push("URL scheme is missing.");
        }

        if (features.has_suspicious_keyword === 1) {
            signals.push(
                "A configured suspicious keyword was detected."
            );
        }

        if (features.has_executable_extension === 1) {
            signals.push(
                "A recognized executable file extension was detected."
            );
        }

        if (features.has_download_extension === 1) {
            signals.push(
                "A recognized download/file extension was detected."
            );
        }

        if (features.has_download_keyword === 1) {
            signals.push(
                "A download-related path keyword was detected."
            );
        }

        return signals;
    }

    // Render detailed analysis
    function renderDetails(details, data) {
        const probability = (
            data.phishing_probability * 100
        ).toFixed(2);

        const signals = addFeatureSignals(data.features);

        const title = document.createElement("h4");
        title.textContent = "Full Security Analysis";

        const prediction = document.createElement("p");

        prediction.textContent =
            `Prediction: ${
                data.prediction === 0
                    ? "Likely Phishing"
                    : "Likely Legitimate"
            }`;

        const risk = document.createElement("p");
        risk.textContent =
            `Phishing probability: ${probability}%`;

        const model = document.createElement("p");
        model.textContent = `Model: ${data.model}`;

        const signalHeading = document.createElement("h4");
        signalHeading.textContent = "Detected URL Signals";

        const signalList = document.createElement("ul");

        if (signals.length === 0) {
            const item = document.createElement("li");

            item.textContent =
                "No configured warning signals detected. This does not prove the URL is safe.";

            signalList.appendChild(item);

        } else {
            signals.forEach((signal) => {
                const item = document.createElement("li");
                item.textContent = signal;

                signalList.appendChild(item);
            });
        }

        const featureHeading = document.createElement("h4");
        featureHeading.textContent = "Technical Feature Values";

        const featureGrid = document.createElement("div");
        featureGrid.className = "pg-feature-grid";

        Object.entries(data.features).forEach(([key, value]) => {
            const item = document.createElement("div");

            item.className = "pg-feature";
            item.textContent = `${key}: ${value}`;

            featureGrid.appendChild(item);
        });

        const disclaimer = document.createElement("p");

        disclaimer.className = "pg-disclaimer";

        disclaimer.textContent =
            "This is an automated ML estimate, not a guarantee. HTTPS and a low risk score do not prove a website is safe. Signals are URL characteristics, not explanations of model causality.";

        details.replaceChildren(
            title,
            prediction,
            risk,
            model,
            signalHeading,
            signalList,
            featureHeading,
            featureGrid,
            disclaimer
        );
    }

    // Update result badge
    function updateBadge(elements, data) {
        const probability = (
            data.phishing_probability * 100
        ).toFixed(2);

        if (data.prediction === 0) {
            elements.badge.className = "pg-badge pg-danger";

            elements.badge.textContent =
                `⚠ Likely Phishing · ${probability}%`;

        } else {
            elements.badge.className = "pg-badge pg-safe";

            elements.badge.textContent =
                `✓ Likely Legitimate · ${probability}%`;
        }

        renderDetails(elements.details, data);
    }

    // Display analysis error
    function updateError(elements) {
        elements.badge.className = "pg-badge pg-error";

        elements.badge.textContent =
            "PhishingGuard AI: Analysis unavailable";
    }

    // Send analysis request to background service worker
    function requestAnalysis(url) {
        return new Promise((resolve, reject) => {
            chrome.runtime.sendMessage(
                {
                    action: "ANALYZE_SEARCH_RESULT",
                    url
                },
                (response) => {
                    if (chrome.runtime.lastError) {
                        reject(
                            new Error(
                                chrome.runtime.lastError.message
                            )
                        );

                        return;
                    }

                    if (!response?.success) {
                        reject(
                            new Error(
                                response?.error || "Analysis failed."
                            )
                        );

                        return;
                    }

                    resolve(response.data);
                }
            );
        });
    }

    // Validate API response
    function validateAnalysis(data) {
        if (
            !data ||
            typeof data.prediction !== "number" ||
            ![0, 1].includes(data.prediction) ||
            typeof data.phishing_probability !== "number" ||
            !Number.isFinite(data.phishing_probability) ||
            data.phishing_probability < 0 ||
            data.phishing_probability > 1 ||
            !data.features ||
            typeof data.features !== "object" ||
            Array.isArray(data.features)
        ) {
            throw new Error("Invalid analysis data received.");
        }

        return data;
    }

    // Process one URL
    async function processItem(item) {
        item.status = "processing";

        try {
            const data = validateAnalysis(
                await requestAnalysis(item.url)
            );

            item.data = data;
            item.status = "done";

            item.elements.forEach((elements) => {
                updateBadge(elements, data);
            });

        } catch (error) {
            console.error(
                "PhishingGuard AI:",
                error
            );

            item.status = "error";

            item.elements.forEach(updateError);
        }
    }

    // Process queued requests
    function processQueue() {
        while (
            activeRequests < MAX_CONCURRENT_REQUESTS &&
            queue.length > 0
        ) {
            const item = queue.shift();

            if (item.status !== "queued") {
                continue;
            }

            activeRequests++;

            processItem(item).finally(() => {
                activeRequests--;

                processQueue();
            });
        }
    }

    // Scan Google search results
    function scanSearchResults() {
        addStyles();

        const results = getSearchResults();

        results.forEach(({ container, url }) => {
            let item = analyses.get(url);

            if (!item) {
                item = {
                    url,
                    data: null,
                    elements: [],
                    status: "queued"
                };

                analyses.set(url, item);
            }

            const elements = createInterface(container);

            item.elements.push(elements);

            if (item.status === "done" && item.data) {
                updateBadge(elements, item.data);

                return;
            }

            if (item.status === "error") {
                updateError(elements);

                return;
            }

            if (item.status === "queued") {
                elements.badge.textContent =
                    "PhishingGuard AI: Analyzing...";

                if (!queue.includes(item)) {
                    queue.push(item);
                }
            }
        });

        processQueue();
    }

    // Schedule scanning after DOM changes
    function scheduleScan() {
        if (scanScheduled) return;

        scanScheduled = true;

        window.setTimeout(() => {
            scanScheduled = false;
            scanSearchResults();
        }, 400);
    }

    // Initial scan
    scanSearchResults();

    // Observe dynamically loaded Google results
    const observer = new MutationObserver((mutations) => {
        const relevantChange = mutations.some((mutation) =>
            [...mutation.addedNodes].some((node) => {
                if (node.nodeType !== Node.ELEMENT_NODE) {
                    return false;
                }

                return (
                    !node.closest?.(".pg-container") &&
                    !node.classList?.contains("pg-container")
                );
            })
        );

        if (relevantChange) {
            scheduleScan();
        }
    });

    observer.observe(document.body, {
        childList: true,
        subtree: true
    });

})();