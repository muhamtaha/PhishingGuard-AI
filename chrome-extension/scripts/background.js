"use strict";

const API_URL = "http://127.0.0.1:8000/analyze-url";
const REQUEST_TIMEOUT = 15000;

chrome.runtime.onMessage.addListener(
    (message, sender, sendResponse) => {

        if (message.action !== "ANALYZE_SEARCH_RESULT") {
            return;
        }

        analyzeSearchResult(message.url)
            .then((data) => {
                sendResponse({
                    success: true,
                    data
                });
            })
            .catch((error) => {
                sendResponse({
                    success: false,
                    error: error.message
                });
            });

        return true;
    }
);

async function analyzeSearchResult(url) {

    if (typeof url !== "string" || !url.trim()) {
        throw new Error("Invalid URL.");
    }

    let parsedURL;

    try {
        parsedURL = new URL(url);
    } catch {
        throw new Error("Please provide a valid URL.");
    }

    if (!["http:", "https:"].includes(parsedURL.protocol)) {
        throw new Error("Only HTTP and HTTPS URLs are supported.");
    }

    const controller = new AbortController();

    const timeoutId = setTimeout(() => {
        controller.abort();
    }, REQUEST_TIMEOUT);

    try {

        let response;

        try {
            response = await fetch(API_URL, {
                method: "POST",

                headers: {
                    "Content-Type": "application/json",
                    "Accept": "application/json"
                },

                body: JSON.stringify({
                    url: parsedURL.href
                }),

                signal: controller.signal
            });

        } catch (error) {

            if (error.name === "AbortError") {
                throw new Error("Analysis request timed out.");
            }

            throw new Error(
                "Cannot connect to AI server. Check whether the backend is running."
            );
        }

        let data;

        try {
            data = await response.json();
        } catch {
            throw new Error("Invalid response from AI server.");
        }

        if (!response.ok) {
            throw new Error(
                typeof data.detail === "string"
                    ? data.detail
                    : "URL analysis failed."
            );
        }

        validateResponse(data);

        return {
            url: data.url || parsedURL.href,
            prediction: data.prediction,
            result: data.result,
            phishing_probability: data.phishing_probability,
            features: data.features,
            model: data.model || "Random Forest V2"
        };

    } finally {
        clearTimeout(timeoutId);
    }
}

function validateResponse(data) {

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
        throw new Error("Incomplete or invalid analysis data received.");
    }
}