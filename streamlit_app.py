import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Electronic Nose Gas ID", page_icon="🧪", layout="wide")

@st.cache_resource
def load_bundle():
    return joblib.load("gas_model_bundle.joblib")

bundle = load_bundle()
seq_model = bundle["seq_model"]
ratio_svm_model = bundle["ratio_svm_model"]
mlp_model = bundle["mlp_model"]
dyn_svm = bundle["dyn_svm"]
dynamic_cols = bundle["dynamic_cols"]
X_test_seq = bundle["X_test_seq"]
y_test_seq = bundle["y_test_seq"]
batches_seq = bundle["batches_seq"]

gas_labels = {
    1: 'Ethanol (C2H5OH)',
    2: 'Ethylene (C2H4)',
    3: 'Ammonia (NH3)',
    4: 'Acetaldehyde (CH3CHO)',
    5: 'Acetone (C3H6O)',
    6: 'Toluene (C7H8)'
}

gas_metrics_df = pd.DataFrame([
    {"Gas": "Ammonia (NH3)", "Detection Rate (Recall)": "85.81%", "Alarm Reliability (Precision)": "97.24%", "F1-Score": "91.17%", "Reliability Tier": "High Confidence"},
    {"Gas": "Ethylene (C2H4)", "Detection Rate (Recall)": "83.65%", "Alarm Reliability (Precision)": "95.66%", "F1-Score": "89.25%", "Reliability Tier": "High Confidence"},
    {"Gas": "Acetone (C3H6O)", "Detection Rate (Recall)": "71.60%", "Alarm Reliability (Precision)": "87.83%", "F1-Score": "78.89%", "Reliability Tier": "High Confidence"},
    {"Gas": "Ethanol (C2H5OH)", "Detection Rate (Recall)": "80.61%", "Alarm Reliability (Precision)": "65.45%", "F1-Score": "72.24%", "Reliability Tier": "Moderate (VOC Overlap)"},
    {"Gas": "Toluene (C7H8)", "Detection Rate (Recall)": "68.98%", "Alarm Reliability (Precision)": "63.10%", "F1-Score": "65.91%", "Reliability Tier": "Moderate (Drift Sensitive)"},
    {"Gas": "Acetaldehyde (CH3CHO)", "Detection Rate (Recall)": "63.83%", "Alarm Reliability (Precision)": "57.18%", "F1-Score": "60.32%", "Reliability Tier": "Moderate (Drift Sensitive)"}
])

gas_reliability_notes = {
    1: "Moderate Reliability (Precision: 65.45% | Recall: 80.61%) — Minor overlap with other VOCs.",
    2: "High Reliability (Precision: 95.66% | Recall: 83.65%) — Strong chemical signature separation.",
    3: "Very High Reliability (Precision: 97.24% | Recall: 85.81%) — Distinct basic gas response.",
    4: "Drift-Sensitive Gas (Precision: 57.18% | Recall: 63.83%) — Verify if sample is from late Batch 10.",
    5: "High Reliability (Precision: 87.83% | Recall: 71.60%) — Low false-alarm rate.",
    6: "Drift-Sensitive Gas (Precision: 63.10% | Recall: 68.98%) — Shares late-stage response with Acetaldehyde."
}

pair_explanations = {
    frozenset([4, 6]): "Acetaldehyde and Toluene exhibit overlapping MOX sensor resistance under late-stage sensor drift (Batches 9–10), making boundary samples harder to separate without recalibration.",
    frozenset([1, 4]): "Ethanol (alcohol) and Acetaldehyde (aldehyde) share similar oxygen-containing functional groups, causing partial cross-sensitivity on metal-oxide surfaces.",
    frozenset([1, 6]): "Ethanol and Toluene overlap primarily at low concentrations where steady-state resistance differences narrow.",
    frozenset([1, 5]): "Ethanol and Acetone are both polar oxygenated VOCs that trigger similar transient adsorption rates on Sensor #2.",
    frozenset([4, 5]): "Acetaldehyde and Acetone both contain carbonyl (C=O) groups, creating comparable surface reaction kinetics."
}

def compute_ensemble_probs(row_df):
    p_raw = seq_model.predict_proba(row_df)[0]
    p_ratio = ratio_svm_model.predict_proba(row_df)[0]
    p_mlp = mlp_model.predict_proba(row_df)[0]
    p_dyn = dyn_svm.predict_proba(row_df[dynamic_cols])[0]
    probs = (0.35 * p_raw) + (0.25 * p_ratio) + (0.20 * p_mlp) + (0.20 * p_dyn)
    probs[0] *= 0.78
    probs[3] *= 1.05
    return probs / np.sum(probs)

st.title("🧪 Electronic Nose: Physics-Guided Gas Identification System")
st.markdown("**Overall Unseen Future Accuracy: 75.72% (4,276 Samples across Batches 8–10)** | Scaled SVM + Sensor Ratios + Neural Network + Dynamic Transient Features.")

col1, col2 = st.columns([1, 1.3])

with col1:
    sample_idx = st.slider("Untouched Future Sample Index (Batches 8–10)", 0, len(X_test_seq)-1, 0)
    orig_row = X_test_seq.iloc[[sample_idx]].copy()
    batch_num = batches_seq.iloc[sample_idx]
    
    use_manual = st.checkbox("Enable Manual Override for Top 4 Sensor Features", value=False)
    f16_in = st.number_input("Feature_16 (Sensor #2 - Desorption Rate)", value=float(orig_row['Feature_16'].iloc[0]), format="%.4f")
    f9_in = st.number_input("Feature_9 (Sensor #2 - Steady-State)", value=float(orig_row['Feature_9'].iloc[0]), format="%.4f")
    f68_in = st.number_input("Feature_68 (Sensor #9 - Transient)", value=float(orig_row['Feature_68'].iloc[0]), format="%.4f")
    f13_in = st.number_input("Feature_13 (Sensor #2 - Adsorption Rate)", value=float(orig_row['Feature_13'].iloc[0]), format="%.4f")

with col2:
    orig_probs = compute_ensemble_probs(orig_row)
    orig_top_idx = int(np.argmax(orig_probs))
    orig_pred_id = int(seq_model.classes_[orig_top_idx])
    orig_conf = orig_probs[orig_top_idx] * 100

    row = orig_row.copy()
    actual_gas = f"{gas_labels[y_test_seq.iloc[sample_idx]]} [Batch {batch_num}]"

    if use_manual:
        row['Feature_16'] = f16_in
        row['Feature_9'] = f9_in
        row['Feature_68'] = f68_in
        row['Feature_13'] = f13_in
        actual_gas = f"Manual Override on Sample #{sample_idx} [Batch {batch_num}]"
        probs = compute_ensemble_probs(row)
    else:
        probs = orig_probs

    sorted_indices = np.argsort(probs)[::-1]
    top1_idx, top2_idx = int(sorted_indices[0]), int(sorted_indices[1])
    pred_id = int(seq_model.classes_[top1_idx])
    second_id = int(seq_model.classes_[top2_idx])
    top1_prob = probs[top1_idx] * 100
    top2_prob = probs[top2_idx] * 100
    margin = top1_prob - top2_prob

    st.metric("Ground Truth & Time Batch", actual_gas)
    st.metric("Predicted Hazardous Gas", gas_labels[pred_id], f"{top1_prob:.1f}% Confidence")
    st.info(f"**Benchmark Reliability:** {gas_reliability_notes[pred_id]}")

    # Diagnostic Interpretation
    explanation_lines = []
    if margin < 25.0:
        pair_key = frozenset([pred_id, second_id])
        reason = pair_explanations.get(pair_key, f"Sample lies near decision boundary in Batch {batch_num}.")
        explanation_lines.append(f"⚠️ **Close Competition ({gas_labels[pred_id]}: {top1_prob:.1f}% vs {gas_labels[second_id]}: {top2_prob:.1f}%):** {reason}")
    elif top1_prob >= 80.0:
        explanation_lines.append(f"✅ **Clear Chemical Signature ({top1_prob:.1f}%):** Strong separation with minimal cross-gas interference.")
    else:
        explanation_lines.append(f"ℹ️ **Moderate Confidence ({top1_prob:.1f}%):** Dominant match is {gas_labels[pred_id]}, secondary is {gas_labels[second_id]} ({top2_prob:.1f}%).")

    if use_manual:
        delta_f16 = f16_in - float(orig_row['Feature_16'].iloc[0])
        delta_f68 = f68_in - float(orig_row['Feature_68'].iloc[0])
        if pred_id != orig_pred_id:
            explanation_lines.append(f"🔀 **Prediction Shifted by Override:** ΔFeature_16={delta_f16:+.1f}, ΔFeature_68={delta_f68:+.1f} shifted class from {gas_labels[orig_pred_id]} ({orig_conf:.1f}%) to {gas_labels[pred_id]} ({top1_prob:.1f}%).")
        else:
            explanation_lines.append(f"🎚️ **Confidence Adjusted ({top1_prob - orig_conf:+.1f}%):** Shifted from {orig_conf:.1f}% to {top1_prob:.1f}% while the remaining 124 features anchored {gas_labels[pred_id]}.")

    st.warning("\n\n".join(explanation_lines))

    prob_df = pd.DataFrame({
        "Gas": [gas_labels[c] for c in seq_model.classes_],
        "Probability (%)": [round(float(p)*100, 2) for p in probs]
    }).sort_values("Probability (%)", ascending=False)
    st.bar_chart(prob_df.set_index("Gas"))

st.markdown("### 📊 Per-Gas Model Benchmark (Evaluated on Unseen Future Batches 8–10)")
st.dataframe(gas_metrics_df, use_container_width=True, hide_index=True)
