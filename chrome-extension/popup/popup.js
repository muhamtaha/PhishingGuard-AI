
const API_URL = "http://127.0.0.1:8000/analyze-url";

// HTML elements
const urlInput = document.getElementById("urlInput");
const scanButton = document.getElementById("scanButton");
const buttonText = document.getElementById("buttonText");
const statusMessage = document.getElementById("statusMessage");

const resultSection = document.getElementById("resultSection");
const predictionCard = document.getElementById("predictionCard");
const predictionResult = document.getElementById("predictionResult");
const predictionDescription = document.getElementById("predictionDescription");

const probabilityValue = document.getElementById("probabilityValue");
const probabilityBar = document.getElementById("probabilityBar");

const modelName = document.getElementById("modelName");
const analyzedUrl = document.getElementById("analyzedUrl");
const featuresList = document.getElementById("featuresList");

let isAnalyzing = false;

// Analyze button
scanButton.addEventListener("click", analyzeURL);

// Enter key support
urlInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !isAnalyzing) {
        analyzeURL();
    }
});

async function analyzeURL() {
    if (isAnalyzing) return;

    const url = urlInput.value.trim();

    // Empty input check
    if (!url) {
        showError("Please enter a website URL.");
        return;
    }

    // Basic URL validation
    let parsedURL;

    try {
        const normalizedURL = /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(url)
            ? url
            : "https://" + url;

        parsedURL = new URL(normalizedURL);

        if (!["http:", "https:"].includes(parsedURL.protocol)) {
            throw new Error("Only HTTP and HTTPS URLs are supported.");
        }

        if (!parsedURL.hostname) {
            throw new Error("URL must contain a valid hostname.");
        }

    } catch (error) {
        showError(error.message || "Please enter a valid URL.");
        return;
    }

    isAnalyzing = true;
    scanButton.disabled = true;
    buttonText.textContent = "Analyzing...";
    statusMessage.textContent = "Analyzing URL with AI...";

    resultSection.classList.add("hidden");

    // Request timeout
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 15000);

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Accept": "application/json"
            },
            body: JSON.stringify({ url }),
            signal: controller.signal
        });

        let data;

        try {
            data = await response.json();
        } catch {
            throw new Error("Server returned an invalid response.");
        }

        if (!response.ok) {
            throw new Error(
                typeof data.detail === "string"
                    ? data.detail
                    : "URL analysis request failed."
            );
        }

        // Validate API response
        if (
            typeof data.prediction !== "number" ||
            typeof data.phishing_probability !== "number" ||
            !data.features ||
            typeof data.features !== "object"
        ) {
            throw new Error("Unexpected response from AI server.");
        }

        displayResults(data);
        statusMessage.textContent = "Analysis completed successfully.";

    } catch (error) {
        console.error("PhishingGuard AI Error:", error);

        if (error.name === "AbortError") {
            showError("Request timed out. Please try again.");
        } else if (
            error instanceof TypeError &&
            error.message.toLowerCase().includes("fetch")
        ) {
            showError("Cannot connect to AI server. Check that the backend is running.");
        } else {
            showError(error.message);
        }

    } finally {
        clearTimeout(timeoutId);

        isAnalyzing = false;
        scanButton.disabled = false;
        buttonText.textContent = "Analyze Website";
    }
}

// Display results
function displayResults(data) {
    const probability = data.phishing_probability;

    if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
        showError("Invalid phishing probability received from server.");
        return;
    }

    const percentage = probability * 100;
    const isPhishing = data.prediction === 0;

    // Prediction
    predictionResult.textContent = isPhishing
        ? "Likely Phishing"
        : "Likely Legitimate";

    predictionDescription.textContent = isPhishing
        ? "The AI model classified this URL as phishing."
        : "The AI model classified this URL as legitimate.";

    predictionCard.classList.toggle("danger", isPhishing);
    predictionCard.classList.toggle("safe", !isPhishing);

    // Probability
    probabilityValue.textContent = percentage.toFixed(2) + "%";
    probabilityBar.style.width = percentage + "%";

    probabilityBar.classList.toggle("danger-bar", percentage >= 50);
    probabilityBar.classList.toggle("safe-bar", percentage < 50);

    // Model name
    modelName.textContent = data.model || "Random Forest V2";

    // Analyzed URL
    analyzedUrl.textContent = data.url || urlInput.value.trim();

    // Feature list
    featuresList.replaceChildren();

    for (const [featureName, featureValue] of Object.entries(data.features)) {
        const item = document.createElement("div");
        item.className = "feature-item";

        const name = document.createElement("p");
        name.className = "feature-name";
        name.textContent = featureName.replaceAll("_", " ");

        const value = document.createElement("p");
        value.className = "feature-value";
        value.textContent = String(featureValue);

        item.append(name, value);
        featuresList.appendChild(item);
    }

    resultSection.classList.remove("hidden");
}

// Error handling
function showError(message) {
    statusMessage.textContent = "Error: " + message;
    resultSection.classList.add("hidden");
}
