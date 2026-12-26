from numpy import char
import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import torch
import joblib
import json
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import plotly.graph_objects as go
from visual_analysis import load_photo, assess_photo, sample_photos

from pathlib import Path
import hashlib
import shutil
import tempfile
from urllib.request import urlopen, Request

MODEL_SHA256 = "edadecd729a856a9f89001740f0599a8d22021f691083b12a3eb752d6e97e622"
MODEL_SIZE = 267832560
MODEL_URL = "https://media.githubusercontent.com/media/udaykiran1402/ProdGuard-AI-Powered-Product-Integrity-Analysis-and-Review-Credibility-Framework/main/distilbert_specialist/model.safetensors"


def verified_model_dir():
    """Use the exact original checkpoint, downloading only on cache miss."""
    source = Path(__file__).resolve().parent / "distilbert_specialist"
    target = Path(tempfile.gettempdir()) / ("prodguard-" + MODEL_SHA256[:12])
    target.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
        shutil.copyfile(source / name, target / name)
    weight = target / "model.safetensors"
    def sha256_file(path):
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    if weight.is_file() and weight.stat().st_size == MODEL_SIZE and sha256_file(weight) == MODEL_SHA256:
        return str(target)
    local = source / "model.safetensors"
    if local.is_file() and local.stat().st_size == MODEL_SIZE and sha256_file(local) == MODEL_SHA256:
        return str(source)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target, suffix=".part", delete=False) as fh:
            tmp = Path(fh.name)
            digest = hashlib.sha256()
            total = 0
            with urlopen(Request(MODEL_URL, headers={"User-Agent": "ProdGuard-model-loader"}), timeout=120) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    total += len(chunk)
                    if total > MODEL_SIZE:
                        raise RuntimeError("Checkpoint download is larger than expected.")
                    digest.update(chunk)
                    fh.write(chunk)
        if total != MODEL_SIZE or digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("Checkpoint failed size or SHA-256 verification.")
        tmp.replace(weight)
        return str(target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)



st.set_page_config(
    page_title="ProdGuard AI Analysis", 
    layout="wide", 
    page_icon="🛡️"
)
DEVICE = "cpu" # Force CPU for deployment stability
# Avoid oversubscribing shared CPU resources.
torch.set_num_threads(1)

# --- CUSTOM CSS FOR PROFESSIONAL LOOK ---
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Load Assets (Cached)
@st.cache_resource
def load_assets():
    # A. Load Encoders
    if not os.path.exists("prodguard_encoders.pkl"):
        st.error("Missing 'prodguard_encoders.pkl'. Run the Artifact Generation script.")
        st.stop()
    encoders = joblib.load("prodguard_encoders.pkl")
    
    # B. Load XGBoost (Metadata) - FIXED: Uses .pkl
    if not os.path.exists("prodguard_metadata_model.pkl"):
        st.error("Missing 'prodguard_metadata_model.pkl'.")
        st.stop()
    model_xgb = joblib.load("prodguard_metadata_model.pkl")
    
    # C. Load DistilBERT (Text)
    if not os.path.exists("./distilbert_specialist"):
        st.error("Missing './distilbert_specialist' folder.")
        st.stop()
    
    # Use AutoTokenizer/Model for better compatibility
    model_dir = verified_model_dir()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model_bert = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    
    model_bert.to(DEVICE) # type: ignore
    model_bert.eval()
    
    # D. Load Optimized Weights
    if os.path.exists("prodguard_weights.json"):
        with open("prodguard_weights.json", "r") as f:
            weights = json.load(f)
    else:
        # Fallback to the winning logic if file missing
        weights = {"text_weight": 0.65, "meta_weight": 0.35, "threshold": 0.34}
        
    return encoders, model_xgb, tokenizer, model_bert, weights

try:
    encoders, model_xgb, tokenizer, model_bert, weights = load_assets()
except Exception as e:
    st.error(f"System Load Failed: {e}")
    st.stop()


def get_meta_prob(data_dict):
    df = pd.DataFrame([data_dict])
    
    # Apply Encoders
    for col, le in encoders.items():
        if col in df.columns:
            # Handle unknown categories safely
            val = str(df[col].iloc[0])
            if val in le.classes_:
                df[col] = le.transform([val])
            else:
                # If unknown, assign to 0 (safe default)
                df[col] = 0 
    
    # --- CRITICAL: Force Column Order to match XGBoost Training ---
    expected_cols = [
        'category', 'price', 'seller_rating', 'seller_reviews', 'description_length', 
        'shipping_time_days', 'spelling_errors', 'domain_age_days', 'contact_info_complete', 
        'return_policy_clear', 'payment_methods_count', 'views', 'purchases', 'wishlist_adds', 
        'certification_badges', 'warranty_months', 'bulk_orders', 'unusual_payment_patterns', 
        'ip_location_mismatch'
    ]
    
    # Ensure all columns exist, fill missing with 0
    for c in expected_cols:
        if c not in df.columns:
            df[c] = 0
            
    # Reorder exactly
    df = df[expected_cols]
    
    probs = model_xgb.predict_proba(df)[:, 1]
    return probs[0]

def get_text_prob(reviews_list):
    # Mean Pooling
    inputs = tokenizer(reviews_list, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = model_bert(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[:, 1].numpy()
    
    # Calculate Variance for the UI "Reasoning" display
    variance = np.std(probs)
    return np.mean(probs), variance


c1, c2 = st.columns([1, 5])
with c1:
    st.image("https://cdn-icons-png.flaticon.com/512/2345/2345338.png", width=80) 
with c2:
    # --- THE CORRECT TITLE ---
    st.title("ProdGuard: AI-Powered Product Integrity Analysis and Review Credibility Framework")
    st.markdown(f"**Engine:** Multimodal evidence | **Listing-risk model:** Weighted fusion (Text {weights['text_weight']*100:.0f}% / Meta {weights['meta_weight']*100:.0f}%)")

st.caption("Experimental risk-screening demonstration, not proof of fraud or authenticity. Use fictional product information and reviews.")
st.divider()

col_input, col_res = st.columns([1, 1.2])

with col_input:
    st.subheader("🕵️ Product Forensics")
    
    # --- GROUP 1: BASIC INFO ---
    with st.expander("1. Basic Metadata", expanded=True):
        product_name = st.text_input(
            "Product name *",
            placeholder="e.g., ExampleBrand Wireless Earbuds X1",
            max_chars=150,
            help="Required. Identifies the listing being assessed; it is not an input feature of the trained models."
        )
        brand = st.text_input("Brand (optional)", max_chars=100, help="Compared with OCR text when a photo is supplied.")
        model_number = st.text_input("Model / SKU (optional)", max_chars=100, help="Compared with OCR text; not an official serial verification.")
        c1, c2 = st.columns(2)
        category = c1.selectbox("Category", ["Electronics", "Fashion", "Home", "Beauty"])
        price = c2.number_input("Price ($)", value=25.99)
        desc_len = st.slider("Description Length (Chars)", 0, 5000, 150)
        
    # --- GROUP 2: REPUTATION & SALES ---
    with st.expander("2. Reputation & Market Stats", expanded=False):
        c1, c2 = st.columns(2)
        rating = c1.slider("Avg Rating", 0.0, 5.0, 4.2)
        ship_days = c2.slider("Shipping Days", 1, 45, 12)
        
        purchases = c1.number_input("Total Purchases", value=150)
        views = c2.number_input("Total Views", value=1200)
        wishlist = c1.number_input("Wishlist Adds", value=45)
        warranty = c2.selectbox("Warranty (Months)", [0, 6, 12, 24], index=0)
        badges = c1.checkbox("Has Verified Badge?", value=False)
        
    # --- GROUP 3: RISK FLAGS ---
    with st.expander("3. Backend Risk Simulations", expanded=False):
        st.caption("Simulate internal system flags:")
        c1, c2 = st.columns(2)
        ip_flag = c1.toggle("IP Location Mismatch", value=False)
        pay_flag = c2.toggle("Unusual Payment Pattern", value=False)
        bulk_flag = c1.toggle("Bulk Order Anomaly", value=False)
        spelling = c2.number_input("Spelling Errors (Detected)", value=0)

    # --- GROUP 4: REVIEWS ---
    with st.expander("4. Consumer Sentiment", expanded=True):
        review_input = st.text_area("Paste 5-7 Reviews (Separated by '||')", 
                     height=150,
                     placeholder="Item never arrived... || Great product! || Fake!! || ...",
                     value="The item feels cheap and plastic. || Shipping took forever! || Seller is a scammer. || It broke after one use. || Do not buy this.")

    # --- VISUAL EVIDENCE ---
    with st.expander("5. Product photos & visual evidence", expanded=True):
        st.caption("Upload an item or listing photo, then optionally a manufacturer reference of the same view. Use close-up packaging or logo photos for better comparison.")
        photo_mode = st.radio(
            "Photo source",
            ["Upload photos", "Demo: matching packaging", "Demo: different packaging"],
            horizontal=False,
        )
        reference_source = ""
        photo_bytes = None
        reference_bytes = None
        evidence_brand = brand.strip()
        evidence_model = model_number.strip()
        if photo_mode == "Upload photos":
            user_photo = st.file_uploader("Product photo", type=["jpg", "jpeg", "png", "webp"], key="product_photo")
            ref_photo = st.file_uploader("Trusted reference photo (optional)", type=["jpg", "jpeg", "png", "webp"], key="reference_photo")
            reference_source = st.text_input(
                "Reference source (optional)",
                placeholder="Manufacturer page or catalogue URL",
                max_chars=300,
                help="Recorded as supplied, not fetched or independently verified.",
            )
            photo_bytes = user_photo.getvalue() if user_photo is not None else None
            reference_bytes = ref_photo.getvalue() if ref_photo is not None else None
        else:
            photo_bytes, reference_bytes = sample_photos(photo_mode == "Demo: different packaging")
            reference_source = "Synthetic demo — not a real manufacturer reference."
            evidence_brand = "EXAMPLEBRAND"
            evidence_model = "X1"
            st.caption("Synthetic example. Expected packaging: EXAMPLEBRAND / X1. Neither image represents a real product.")
        photo_image = reference_image = None
        photo_error = None
        try:
            if photo_bytes is not None:
                photo_image = load_photo(photo_bytes)
            if reference_bytes is not None:
                reference_image = load_photo(reference_bytes)
            if reference_image is not None and photo_image is None:
                photo_error = "Upload a product photo to compare with the reference."
        except ValueError as exc:
            photo_error = str(exc)
        if photo_error:
            st.warning(photo_error)
        else:
            pcol, rcol = st.columns(2)
            if photo_image is not None:
                pcol.image(photo_image, caption="Product photo", use_container_width=True)
            if reference_image is not None:
                rcol.image(reference_image, caption="Reference photo", use_container_width=True)
        st.caption("JPEG, PNG or WebP; up to 10 MB and 20 megapixels per photo. Images are processed in memory. No external image-analysis API is used.")

    # Include all inputs in the signature so the displayed result cannot become stale.
    input_signature = hashlib.sha256(repr((
        product_name.strip(), brand.strip(), model_number.strip(), category, price, desc_len,
        rating, ship_days, purchases, views, wishlist, warranty, badges,
        ip_flag, pay_flag, bulk_flag, spelling, review_input, photo_mode, reference_source,
        hashlib.sha256(photo_bytes).hexdigest() if photo_bytes is not None else None,
        hashlib.sha256(reference_bytes).hexdigest() if reference_bytes is not None else None,
    )).encode("utf-8")).hexdigest()

    if st.button("RUN DIAGNOSTICS", type="primary", use_container_width=True):
        st.session_state.pop("res", None)
        if not product_name.strip():
            st.warning("Enter a product name before running diagnostics.")
            st.stop()
        if photo_error:
            st.warning("Correct the photo input before running diagnostics.")
            st.stop()
        with st.spinner("Analyzing reviews, metadata and visual evidence..."):
            
            # 1. Metadata Inference (Using ALL inputs)
            meta_payload = {
                # UI Inputs
                'category': category, 
                'price': price, 
                'seller_rating': rating, 
                'shipping_time_days': ship_days,
                'description_length': desc_len,
                'views': views,
                'purchases': purchases,
                'wishlist_adds': wishlist,
                'warranty_months': warranty,
                'certification_badges': 1 if badges else 0,
                'ip_location_mismatch': 1 if ip_flag else 0,
                'unusual_payment_patterns': 1 if pay_flag else 0,
                'bulk_orders': 1 if bulk_flag else 0,
                'spelling_errors': spelling,
                
                # Logical Defaults for Hidden Features
                'seller_reviews': 50,           
                'domain_age_days': 365,         
                'contact_info_complete': 1,     
                'return_policy_clear': 1,       
                'payment_methods_count': 2      
            }
            
            try:
                prob_meta = get_meta_prob(meta_payload)
            except Exception as e:
                st.error(f"Metadata Error: {e}")
                st.stop() # Do not display a synthetic result if an actual model fails.
            
            # 2. Text Inference
            reviews = [r.strip() for r in review_input.split("||") if r.strip()]
            if not reviews:
                st.warning("Enter at least one fictional review before running diagnostics.")
                st.stop()
            if len(reviews) > 20 or len(review_input) > 20000:
                st.warning("Use at most 20 reviews and 20,000 characters per test.")
                st.stop()
            prob_text, text_var = get_text_prob(reviews)
            
            # 3. Weighted Fusion
            final_prob = (weights['text_weight'] * prob_text) + (weights['meta_weight'] * prob_meta)
            
            # 4. Independent visual evidence (not blended into the trained score)
            visual = assess_photo(photo_image, reference_image, evidence_brand, evidence_model) if photo_image is not None else None

            # 5. Save to State
            st.session_state['res'] = {
                'product_name': product_name.strip(),
                'brand': brand.strip(),
                'model_number': model_number.strip(),
                'input_signature': input_signature,
                'visual': visual,
                'photo_mode': photo_mode,
                'reference_source': reference_source,
                'meta': prob_meta,
                'text': prob_text,
                'final': final_prob,
                'var': text_var,
                'reviews_count': len(reviews)
            }

# --- RESULTS DISPLAY ---
with col_res:
    if 'res' in st.session_state and st.session_state['res'].get('input_signature') == input_signature:
        r = st.session_state['res']
        st.subheader("Product assessed")
        st.text(r['product_name'])
        if r.get("brand") or r.get("model_number"):
            st.text(" / ".join(v for v in (r.get("brand"), r.get("model_number")) if v))
        st.subheader("Visual evidence")
        visual = r.get("visual")
        if visual is None:
            st.info("No product photo provided. Visual authenticity evidence has not been assessed.")
        else:
            if r.get("photo_mode") != "Upload photos":
                st.caption("Synthetic demonstration; expected brand EXAMPLEBRAND, model X1.")
            st.caption("Photo checks are separate from the trained listing-risk score. Neither matching images nor a readable QR proves authenticity.")
            oc = visual["ocr"]
            st.markdown("**Packaging and label OCR**")
            st.caption("OCR: " + oc["status"] + " · " + " × ".join(str(x) for x in visual["dimensions"]) + " processed pixels")
            st.write("Brand — " + visual["brand_match"])
            st.write("Model — " + visual["model_match"])
            if oc["text"]:
                with st.expander("Extracted packaging text"):
                    st.text(oc["text"])
            st.markdown("**QR code inspection**")
            st.write(visual["qr"]["status"])
            if visual["qr"]["payload"]:
                st.text(visual["qr"]["payload"])
                st.caption("Decoded content only; no URL was opened and no manufacturer record was queried.")
            comparison = visual["comparison"]
            st.markdown("**Reference photo comparison**")
            if comparison is None:
                st.info("Add a trusted reference photo for visual comparison.")
            else:
                if r.get("reference_source"):
                    st.caption("Supplied reference source (unverified)")
                    st.text(r["reference_source"])
                if comparison["pixel_identical"]:
                    st.info("The processed images are pixel-identical. This can also happen when a seller copies a genuine photo.")
                elif comparison["hash_distance"] == 0:
                    st.info("The visual fingerprints match, but the pixels differ. Inspect both photos.")
                else:
                    st.info("The images differ. Lighting, camera angle, packaging revisions or a different item can cause differences.")
                hcol, ccol = st.columns(2)
                hcol.metric("Visual hash distance", f"{comparison['hash_distance']}/64", help="Difference hash: lower means more similar image structure.")
                ccol.metric("Color overlap", f"{comparison['color_overlap']:.1%}", help="Shared RGB histogram content; not an authenticity score.")
                if comparison["feature_matches"] is not None:
                    matches = comparison["feature_matches"]
                    inliers = comparison["feature_inliers"]
                    st.write(f"ORB feature matches: {matches}; geometrically consistent: {inliers if inliers is not None else 'not established'}.")
                else:
                    st.caption("Local feature matching: " + comparison["feature_status"])
                st.caption("Compare the same angle and packaging version. Reference provenance is supplied by the user, not verified.")
        st.divider()
        st.subheader("Listing risk — reviews and metadata")
        st.caption("Risk is estimated only from reviews and metadata. Visual evidence is reported separately; this is not an official authenticity check.")
        
        # Verdict Logic
        threshold = weights['threshold']
        is_fake = r['final'] > threshold
        
        # Dynamic UI Colors
        main_color = "#ff4b4b" if is_fake else "#21c354"
        verdict_text = "ELEVATED ESTIMATED RISK" if is_fake else "LOWER ESTIMATED RISK"
        icon = "⛔" if is_fake else "✅"
        
        # 1. Big Verdict Banner
        st.markdown(f"""
        <div style="background-color: {main_color}; color: white; padding: 20px; border-radius: 10px; text-align: center; margin-bottom: 20px;">
            <h2 style="margin:0;">{icon} {verdict_text}</h2>
            <p style="margin:0;">Estimated ProdGuard Risk Score: <b>{r['final']*100:.1f}%</b> (Threshold: {threshold})</p>
        </div>
        """, unsafe_allow_html=True)
        
        # 2. Explainability Gauge
        st.subheader("🔍 Threat Analysis")
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = r['final'] * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Estimated Listing Risk"},
            delta = {'reference': threshold * 100, 'increasing': {'color': "red"}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': main_color},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, threshold * 100], 'color': "rgba(0, 255, 0, 0.1)"},
                    {'range': [threshold * 100, 100], 'color': "rgba(255, 0, 0, 0.1)"}],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': threshold * 100}}))
        fig.update_layout(height=250, margin=dict(l=20,r=20,t=0,b=0))
        st.plotly_chart(fig, use_container_width=True)
        
        # 3. Evidence Breakdown
        st.markdown("### 📊 Evidence Breakdown")
        c1, c2, c3 = st.columns(3)
        c1.metric("Seller Meta Risk", f"{r['meta']*100:.0f}%", help="Risk from Price/Rating/Shipping")
        c2.metric("Linguistic Risk", f"{r['text']*100:.0f}%", help="Risk from Review NLP")
        c3.metric("Review Variance", f"{r['var']:.3f}", help="High variance = Mixed Signal")
        
        # 4. System Logic
        st.markdown("### 🤖 System Logic")
        reasons = []
        if r['final'] > threshold:
            reasons.append(f"Risk score ({r['final']:.2f}) exceeds safety threshold ({threshold}).")
            if r['text'] > 0.7:
                reasons.append("• **Critical:** High-density adversarial patterns in reviews.")
            if r['meta'] > 0.7:
                reasons.append("• **Critical:** The metadata model estimated elevated listing risk.")
            if r['text'] > 0.6 and r['meta'] < 0.4:
                reasons.append("• **Camouflage Detected:** Metadata looks safe, but NLP flagged the reviews.")
        else:
            reasons.append("The combined model score is below the configured threshold. This does not establish authenticity.")
            
        for reason in reasons:
            st.info(reason)

    else:
        st.info("👈 Enter product details, optionally add photos, then click 'Run Diagnostics'.")

