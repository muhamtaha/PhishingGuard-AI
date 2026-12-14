# PhishingGuard AI 🛡️

**An AI-powered phishing URL detection system with a Chrome browser extension.**

PhishingGuard AI analyzes website URLs using machine learning to identify potentially suspicious and legitimate websites. It combines a Random Forest V2 classification model, a FastAPI backend, and a Chrome Extension to provide URL security analysis.

## ✨ Features

- Machine-learning-based URL classification.
- Random Forest V2 model.
- FastAPI backend for URL analysis.
- Chrome Extension for analyzing URLs.
- Google Search integration with URL risk indicators.
- Extraction of 21 URL-based features.
- Input validation and error handling.
- Automated tests for URL feature extraction.

## 🧠 Machine Learning

The project uses a Random Forest V2 classifier.

**Classification labels:**
- `0` — Phishing
- `1` — Legitimate

The model analyzes 21 URL-based features, including:
- URL and hostname length.
- Number of dots, subdomains, and hyphens.
- Presence of suspicious keywords.
- IP address detection.
- URL scheme information.
- Path and query characteristics.
- Download-related indicators.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Backend | FastAPI |
| API Server | Uvicorn |
| Browser Extension | JavaScript, HTML, CSS |
| Browser Platform | Chrome Extension Manifest V3 |
| Model Storage | Joblib |
| Testing | Pytest |

## 📁 Project Structure

```text
PhishingGuard-AI/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   └── services/
│   │       ├── risk_engine.py
│   │       ├── url_features.py
│   │       └── url_features_v2.py
│   └── requirements.txt
│
├── chrome-extension/
│   ├── manifest.json
│   ├── popup/
│   └── scripts/
│
├── machine-learning/
│   ├── evaluation/
│   ├── models/
│   ├── preprocessing/
│   └── training/
│
├── tests/
│   └── test_url_features.py
│
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd PhishingGuard-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Start the Backend

```bash
python -m uvicorn backend.app.main:app --reload
```

Backend address:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## 🌐 Chrome Extension Setup

1. Start the FastAPI backend.
2. Open Chrome.
3. Navigate to `chrome://extensions/`.
4. Enable **Developer mode**.
5. Select **Load unpacked**.
6. Choose the project's `chrome-extension` folder.
7. Open the extension and analyze a URL.

The extension requires the backend to be running locally.

## 🧪 Running Tests

Run the following command from the project root:

```bash
python -m pytest -vv
```

## ⚠️ Limitations

- Predictions are based on URL features and are not a guarantee of website safety.
- A legitimate-looking URL may still lead to malicious content.
- The backend must be running for local extension analysis.
- Machine-learning predictions can produce false positives and false negatives.
- This project is intended as a defensive educational tool, not a replacement for browser security protections.

## 👨‍💻 Author

**Muhammad Taha**

AI Student | Machine Learning & Cybersecurity Enthusiast

[GitHub](https://github.com/muhammadtaha523712-collab)

[LinkedIn](https://www.linkedin.com/in/muhammad-taha-676840400/)

---

*PhishingGuard AI — Intelligent URL Security Analysis.*