# ProdGuard: AI-Powered Product Integrity Analysis and Review Credibility Framework

ProdGuard is a hybrid AI prototype for assessing potentially suspicious e-commerce listings. It combines consumer-review analysis and product/seller metadata to produce a risk score and a breakdown of the contributing signals.

**Project type:** Applied machine learning · NLP · Computer-assisted risk screening

**Live demo:** [Open ProdGuard on Streamlit Community Cloud](https://integrity-guard-demo-udaykiran.streamlit.app/) — deployed from the [`streamlit-demo`](https://github.com/udaykiran1402/ProdGuard-AI-Powered-Product-Integrity-Analysis-and-Review-Credibility-Framework/tree/streamlit-demo) branch using the original SHA-256-verified checkpoint. Cold starts can take time. The demo is an experimental risk-screening tool, not a validated product-authentication service.

## Problem

Product listings may contain misleading reviews, suspicious seller information, or inconsistent purchase and delivery patterns. ProdGuard explores how combining text and structured data can support risk screening rather than relying on a single signal.

## Architecture

```mermaid
flowchart LR
    A[Consumer reviews] --> B[DistilBERT classifier]
    C[Product and seller metadata] --> D[XGBoost classifier]
    B --> E[Weighted risk fusion]
    D --> E
    E --> F[Threshold-based risk verdict]
    F --> G[Streamlit dashboard]
```

- **Text model:** DistilBERT sequence classification, with review probabilities averaged across supplied reviews.
- **Metadata model:** XGBoost classification across 19 structured features, including seller rating, shipping time, warranty, payment and order-related flags.
- **Fusion:** 65% text risk and 35% metadata risk; the provided configuration uses a decision threshold of 0.32.
- **Interface:** Interactive Streamlit dashboard with a risk gauge, separate text and metadata scores, review-score variance and rule-based explanations.
- **Inference:** CPU-based local model inference. The interface loads an external icon.

## Product identification

Enter a required product name, then provide the listing and seller metadata and review text. The diagnostic report displays the entered name alongside the model risk score. Product names identify the assessed listing; they are not trained model features or proof of authenticity. Official manufacturer records, seller authorization and serial-number verification would be complementary checks.

## How the risk score is calculated

The text classifier returns a suspicious-review probability for each review. Their mean is combined with the metadata classifier's probability:

```text
risk = (0.65 × mean review risk) + (0.35 × metadata risk)
flag = risk > 0.32
```

The weights and threshold are loaded from [`prodguard_weights.json`](prodguard_weights.json). The dashboard also reports the standard deviation of review risks. These are model outputs and rule-based explanations, not calibrated guarantees or formal product authentication.

## Tech stack

Python, Streamlit, PyTorch, Hugging Face Transformers, XGBoost, scikit-learn, pandas, NumPy, joblib and Plotly.

## Repository structure

```text
app.py
requirements.txt
prodguard_encoders.pkl
prodguard_metadata_model.pkl
prodguard_weights.json
distilbert_specialist/
    config.json
    special_tokens_map.json
    tokenizer_config.json
    vocab.txt
    model.safetensors  # trained checkpoint stored via Git LFS
```

## Run locally

1. Install [Git LFS](https://git-lfs.com/) and clone the repository:

   ```bash
   git lfs install
   git clone https://github.com/udaykiran1402/ProdGuard-AI-Powered-Product-Integrity-Analysis-and-Review-Credibility-Framework.git
   cd ProdGuard-AI-Powered-Product-Integrity-Analysis-and-Review-Credibility-Framework
   git lfs pull
   ```
2. Create a Python virtual environment:

   ```bash
   python -m venv .venv
   ```

   Activate it on Windows PowerShell with `.\.venv\Scripts\Activate.ps1`, or on macOS/Linux with `source .venv/bin/activate`.
3. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Verify that `distilbert_specialist/model.safetensors` has been downloaded. The original trained checkpoint is stored in Git LFS (267,832,560 bytes, approximately 268 MB). Use `git lfs pull` in the cloned repository if needed.
5. Launch the dashboard:

   ```bash
   python -m streamlit run app.py
   ```

6. Enter product metadata and reviews separated by `||`, then select **Run Diagnostics**.

## Demo walkthrough

Use the dashboard's built-in inputs to try a fictional listing. For example, choose Electronics, enter an illustrative price, seller rating and shipping time, then enter a few fictional reviews separated by `||`:

```text
The package arrived damaged. || The item matches the description. || The seller did not respond to my message.
```

Select **Run Diagnostics** and inspect the combined risk gauge, metadata risk, text risk, review variance and system explanation. This is a demonstration input, not a labeled evaluation example; no particular verdict is assumed.

## Checkpoint integrity

The Git LFS SHA-256 object identifier for the original DistilBERT checkpoint is:

```text
edadecd729a856a9f89001740f0599a8d22021f691083b12a3eb752d6e97e622
```

After cloning, the file's SHA-256 can be checked with `Get-FileHash distilbert_specialist/model.safetensors` in PowerShell or `sha256sum distilbert_specialist/model.safetensors` on Linux. The identifier was matched against the original project archive.

## Evaluation and limitations

- This is a screening prototype, not proof of authenticity. A low risk score is not verification that a physical product is genuine.
- Some backend indicators are simulated or filled with fixed defaults when not supplied.
- The dashboard contains an approximately 91.7% accuracy label from the original project. The supplied archive does not include the training scripts, evaluation dataset, or reproducible benchmark needed to independently substantiate it.
- Model training, dataset provenance, and performance validation are not included in this release.
- Load pickle/joblib artifacts only from trusted sources.
- Before using the system for actual seller decisions, evaluate each model and the ensemble on an independent labeled test set; report precision, recall, F1, confusion matrix, latency and performance by category. A human reviewer should make the final decision.

## Author

Uday Kiran Anagalla
