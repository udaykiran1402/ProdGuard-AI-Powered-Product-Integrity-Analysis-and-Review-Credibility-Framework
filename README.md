# ProdGuard: AI-Powered Product Integrity Analysis and Review Credibility Framework

ProdGuard is a hybrid AI prototype for assessing potentially suspicious e-commerce listings. It combines consumer-review NLP and product/seller metadata for a trained listing-risk score, plus independent image comparison, packaging OCR and QR inspection for additional visual evidence.

**Project type:** Applied machine learning · NLP · Computer vision · Multimodal risk screening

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
    H[Product photo and optional reference] --> I[Visual fingerprint, ORB, OCR, QR]
    I --> J[Separate visual evidence]
    J --> G
```

- **Text model:** DistilBERT sequence classification, with review probabilities averaged across supplied reviews.
- **Metadata model:** XGBoost classification across 19 structured features, including seller rating, shipping time, warranty, payment and order-related flags.
- **Fusion:** 65% text risk and 35% metadata risk; the provided configuration uses a decision threshold of 0.32.
- **Interface:** Interactive Streamlit dashboard with a risk gauge, separate text and metadata scores, review-score variance and rule-based explanations.
- **Visual evidence:** Perceptual difference hash, RGB histogram overlap, ORB features with geometric consistency, English packaging OCR and QR decoding. Visual results are not fused into the trained score.
- **Inference:** CPU-based local model inference. The interface loads an external icon.

## Product identification

Enter a required product name, then provide the listing and seller metadata and review text. The diagnostic report displays the entered name alongside the model risk score. Product names identify the assessed listing; they are not trained model features or proof of authenticity. Brand and model fields can be checked against extracted packaging text. Official manufacturer records, seller authorization and serial-number verification remain complementary checks.

## Visual evidence workflow

1. Enter the product name and, if known, its brand and model/SKU.
2. Upload a JPEG, PNG or WebP photo (up to 10 MB and 20 megapixels). Optionally upload a trusted reference photo from the manufacturer showing the same view and record its source.
3. Run diagnostics to inspect packaging OCR, exact brand/model token matches, decoded QR content, image fingerprint distance, color overlap and local feature correspondences. Use a close-up of the logo, label or packaging for meaningful comparison.
4. Review the separate NLP and metadata score; visual metrics are descriptive comparisons, not counterfeit probabilities. A copied genuine photo may match perfectly.

The app also includes two synthetic demo modes, matching packaging and different packaging, for testing with no personal images. The expected demo label is EXAMPLEBRAND / X1.

Images are decoded and resized in memory; no external image-analysis service is used. Reference provenance is user-supplied and is not verified, QR URLs are not opened, and no serial number or manufacturer database is queried. A missing or unreadable code/text is not a finding of fraud. No counterfeit image classifier, trained logo detector or CLIP model is included.

## How the risk score is calculated

The text classifier returns a suspicious-review probability for each review. Their mean is combined with the metadata classifier's probability:

```text
risk = (0.65 × mean review risk) + (0.35 × metadata risk)
flag = risk > 0.32
```

The weights and threshold are loaded from [`prodguard_weights.json`](prodguard_weights.json). The dashboard also reports the standard deviation of review risks. These are model outputs and rule-based explanations, not calibrated guarantees or formal product authentication.

## Tech stack

Python, Streamlit, PyTorch, Hugging Face Transformers, XGBoost, scikit-learn, pandas, NumPy, joblib, Plotly, Pillow, OpenCV (headless), Tesseract OCR and qrcode.

## Repository structure

```text
app.py
visual_analysis.py
test_visual_analysis.py
packages.txt
.streamlit/config.toml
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

   For English OCR, install Tesseract OCR with English language data and make the `tesseract` command available on PATH. On Debian/Ubuntu use `sudo apt-get install tesseract-ocr tesseract-ocr-eng fonts-dejavu-core`; on Windows install Tesseract and add it to PATH. Streamlit Cloud installs these packages from `packages.txt`. If missing, OCR reports that it is unavailable instead of fabricating text.

4. Verify that `distilbert_specialist/model.safetensors` has been downloaded. The original trained checkpoint is stored in Git LFS (267,832,560 bytes, approximately 268 MB). Use `git lfs pull` in the cloned repository if needed.
5. Launch the dashboard:

   ```bash
   python -m streamlit run app.py
   ```

6. Enter product name, metadata and reviews separated by `||`; optionally add product/reference photos or choose a synthetic photo demo, then select **Run Diagnostics**.
7. Run visual module tests with `python -m unittest -v test_visual_analysis.py`. OCR and QR tests skip when their runtime dependencies are unavailable.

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
- The original project's accuracy claim is not independently reproducible because the supplied archive does not include the training scripts or evaluation dataset. No accuracy claim is displayed in the dashboard.
- Visual comparison is sensitive to angle, lighting, background and packaging revisions; it is not a trained authenticity classifier. OCR/QR decoding can fail with blurry or obstructed photos.
- Model training, dataset provenance, and performance validation are not included in this release.
- Load pickle/joblib artifacts only from trusted sources.
- Before using the system for actual seller decisions, evaluate each model and the ensemble on an independent labeled test set; report precision, recall, F1, confusion matrix, latency and performance by category. A human reviewer should make the final decision.

## Author

Uday Kiran Anagalla

## Streamlit deployment branch

The `streamlit-demo` branch preserves the original model from `main`. The LFS checkpoint is fetched once at runtime from the public GitHub repository, verified for its exact size (267,832,560 bytes) and SHA-256, then cached in an ephemeral directory. CPU-only dependencies are used for shared hosting. The main branch retains the original trained checkpoint alongside the updated application. A prediction is not shown if metadata model inference fails.
