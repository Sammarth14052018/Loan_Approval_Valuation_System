# 🏦 Loan Approval & Valuation System

An interactive, two-stage machine learning system that predicts **loan approval probability** and estimates **recommended loan terms** (approved amount/valuation) using advanced regression and classification models. Equipped with a sleek Streamlit web interface and a fallback CLI interface.

---

## 🚀 Key Features

* **Two-Stage Machine Learning Pipeline**:
    * **Stage 1 (Classification)**: Predicts the likelihood of the loan being approved (`Approved` vs `Rejected`).
    * **Stage 2 (Regression)**: If approved, estimates the recommended loan valuation/interest terms using asset and income analytics.
* **Modern Web Interface**: Interactive, responsive Streamlit dashboard featuring input validation and beautiful metrics visualization.
* **Command Line Interface (CLI)**: Lightweight command-line utility for quick, terminal-based predictions.
* **Configurable Setup**: Fully customizable via a centralized `config.yaml` file (model paths, UI input defaults, etc.).

---

## 📂 Project Structure

```bash
Loan_Approval_Valuation_System/
├── app/                        # Application core logic
│   ├── loader.py               # Model loading utility
│   ├── predict.py              # Two-stage prediction logic
│   ├── utils.py                # Input builder and DataFrame validators
│   └── __init__.py             # Module initialization
├── Models/                     # Trained serialized models
│   ├── stage_1_rf_classifier_pipeline.pkl
│   └── stage_2_rf_regression_pipeline.pkl
├── app.py                      # Streamlit Web Application entry point
├── main.py                     # CLI Application entry point
├── config.yaml                 # Configuration settings (Model paths & UI defaults)
├── requirements.txt            # Python dependencies
├── loan_approval_dataset.csv   # Dataset used for training/validation
└── analyze.ipynb               # Jupyter notebook for EDA and model training
```

---

## 🛠️ Installation & Setup

Ensure you have **Python 3.10+** installed. We recommend using `uv` (a fast Python package installer and resolver) or standard `pip`.

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Loan_Approval_Valuation_System.git
cd Loan_Approval_Valuation_System
```

### 2. Set Up a Virtual Environment & Install Dependencies

**Using `uv` (Recommended):**
```bash
uv venv
uv pip install -r requirements.txt
```

**Using standard `pip`:**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 💻 How to Run the Applications

### Option A: Interactive Streamlit Web Interface (Recommended)
Run the Streamlit application to access the beautiful web form and interactive prediction dashboard:

```bash
uv run streamlit run app.py
```
Or if using standard virtual environments:
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser to view the application.

### Option B: CLI Application
For a lightweight terminal-based input interface, run:

```bash
uv run python main.py
```
Or:
```bash
python main.py
```

---

## ⚙️ Configuration (`config.yaml`)

The project is driven by a centralized `config.yaml` configuration file. You can adjust the paths to your serialized pickle models and customize the default placeholder values for the Streamlit UI:

```yaml
models:
  classifier: "Models/stage_1_rf_classifier_pipeline.pkl"
  regressor: "Models/stage_2_rf_regression_pipeline.pkl"

ui:
  default_inputs:
    no_of_dependents: 0
    education: "Graduate"
    self_employed: "No"
    income_annum: 500000.0
    cibil_score: 700
    bank_asset_value: 100000.0
    residential_assets_value: 2000000.0
    commercial_assets_value: 500000.0
    luxury_assets_value: 0.0
    loan_amount: 100000.0
    loan_term: 10
```

---

## 📊 Feature Schema

The models evaluate applicant profiles based on the following input features:

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `no_of_dependents` | Integer | Number of dependents the applicant supports. |
| `education` | Categorical | Education level (`Graduate` / `Not Graduate`). |
| `self_employed` | Categorical | Employment status (`Yes` / `No`). |
| `income_annum` | Float | Annual income of the applicant. |
| `cibil_score` | Integer | Credit rating score (ranges from 300 to 900). |
| `bank_asset_value` | Float | Value of assets held in banks. |
| `residential_assets_value` | Float | Value of residential property assets. |
| `commercial_assets_value` | Float | Value of commercial property assets. |
| `luxury_assets_value` | Float | Value of luxury assets (vehicles, jewelry, etc.). |
| `loan_amount` | Float | Total amount requested for the loan. |
| `loan_term` | Integer | Duration of the loan in years. |

---

## 🎯 Model Architecture

* **Stage 1 (Classifier)**: A `RandomForestClassifier` trained with optimal hyperparameters (`max_depth=10`, `random_state=42`) using features scaled and imputed via a ColumnTransformer pipeline. Predicts class probabilities for loan approval.
* **Stage 2 (Regressor)**: A `RandomForestRegressor` (`max_depth=4`, `n_estimators=400`) trained to determine correct valuation limits and guidelines for approved applicants.
