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

from html import escape

def html(markup):
    st.markdown(markup, unsafe_allow_html=True)

theme_col, size_col = st.columns(2)
theme = theme_col.radio("Appearance", ["☀ White", "☾ Black"], horizontal=True)
size = size_col.radio("Text size", ["Large", "Extra large"], horizontal=True)
dark = theme.endswith("Black")
palette = (
    "--page:#050607;--panel:#14191e;--ink:#f5f8fc;--muted:#c1d1dc;--edge:#45515d;--accent:#72e3cc;--soft:#103832;--field:#202932;--rail:#364350;color-scheme:dark"
    if dark else
    "--page:#fff;--panel:#f6f9fc;--ink:#10273b;--muted:#40566b;--edge:#bdcdda;--accent:#00685e;--soft:#def6ef;--field:#fff;--rail:#dbe6ee;color-scheme:light"
)
html("<style>.stApp{" + palette + ";--text:" + ("25px" if size=="Extra large" else "21px") + "}</style>")
html("""
<style>
.stApp {background:#f2f7f8;color:#173549}
.stMainBlockContainer,.block-container {max-width:1200px;padding:4.6rem 3% 3rem}
[data-testid=stVerticalBlockBorderWrapper], [data-testid=stVerticalBlock][style*="border: 1px"] {background:white;border-radius:20px!important}
.stApp [data-testid=stWidgetLabel] p,.stApp h3,.stApp .stTabs button p {color:#18374c;font-weight:600}
.stApp [data-testid=stCaptionContainer] p {color:#486377}
.stApp h3{font-size:1.22rem;padding:0}
.stApp button {transition:transform .18s}
.stApp button:hover {transform:translateY(-2px)}
.hero,.result,.scoreline,.bench{font-family:Inter,system-ui,sans-serif}
.hero,.result,.line,.scoreline{display:flex;align-items:center;justify-content:space-between;gap:12px}
.hero {background:linear-gradient(110deg,#12334b,#105b64);border-radius:23px;padding:28px 34px;color:white;position:relative;overflow:hidden}
.hero h1 {color:white;font-size:clamp(28px,4vw,40px);letter-spacing:-1px;padding:4px 0}
.hero small,.tag{font-size:12px;letter-spacing:1.6px;font-weight:700;color:#93e5d5}
.hero span{color:#daeeef;font-size:16px}
.wave{display:flex;align-items:center;gap:5px;height:100px}
.wave i{display:block;width:4px;border-radius:4px;background:#8ee8d7;animation:pulse 3.6s ease-in-out infinite alternate}
@keyframes pulse{to{transform:scaleY(.42);opacity:.55}}
.tag{color:#126d68}
.result{background:#e2f5f0;border-radius:18px;padding:22px;flex-wrap:wrap;color:#123d43}
.gas{font-size:clamp(24px,3vw,34px);font-weight:700;letter-spacing:-.8px}
.ring{width:112px;height:112px;border-radius:50%;display:grid;place-items:center;background:conic-gradient(#108378 var(--p),#c1e4dd 0);animation:appear .5s ease-out}
.ring div{border-radius:50%;width:94px;height:94px;background:#f7fffc;display:grid;place-content:center;text-align:center;font-size:13px}
.ring b{font-size:23px}
.scoreline{font-size:16px;margin:10px 0 5px;color:#173549}
.track{background:#e7eef3;border-radius:6px;overflow:hidden}
.track i{height:9px;display:block;transform-origin:left;border-radius:6px;animation:grow .65s ease-out}
@keyframes grow{from{transform:scaleX(0)}}
@keyframes appear{from{opacity:.4;transform:scale(.93)}}
.bench{padding:18px;background:white;border-radius:16px;color:#173549}
@media(max-width:760px){.hero{padding:22px}.wave{display:none}.result{padding:16px}.ring{zoom:.85}}
@media(prefers-reduced-motion:reduce){.stApp *{animation:none!important;transition:none!important;transform:none!important}}
.stApp,.stApp [data-testid=stHeader],.stApp .stMain{background:var(--page)!important;color:var(--ink)!important}
.stApp .block-container{max-width:1450px}
.stApp :is([data-testid=stVerticalBlockBorderWrapper],[data-testid=stVerticalBlock][style*="border: 1px"],[data-testid=stExpander] details,.bench,.stAlert>div){background:var(--panel)!important;border-color:var(--edge)!important;color:var(--ink)!important}
.stApp .stMain :is(p,label,button,input,summary,th,td),.stApp .scoreline,.stApp .bench,.stApp .result,.stApp .hero span{font-size:var(--text)!important;line-height:1.46;color:var(--ink)!important}
.stApp .hero span{color:#edfffc!important}
.stApp .hero h1{font-size:clamp(36px,5vw,58px)!important}
.stApp .hero small,.stApp .tag{font-size:calc(var(--text) - 2px);letter-spacing:1px}
.stApp .stMain h3{font-size:calc(var(--text) + 8px)!important;color:var(--ink)!important}
.stApp .stMain [data-testid=stCaptionContainer] p{color:var(--muted)!important}
.stApp .stMain :is([data-baseweb=input],[data-baseweb=base-input],input,button:not([role=tab])){background:var(--field)!important;border-color:var(--edge)!important}
.stApp .stMain input{min-height:50px;-webkit-text-fill-color:var(--ink)}
.stApp .stMain button{min-height:48px;height:auto}
.stApp .stMain button:disabled{opacity:.55}
.stApp .stMain :is(button,[data-baseweb=input]):focus-within{outline:3px solid var(--accent)}
.stApp .stMain [role=tablist]{overflow-x:auto;gap:22px}
.stApp .stMain [role=tab][aria-selected=true] p,.stApp .tag{color:var(--accent)!important}
.stApp .stMain [data-baseweb=tab-highlight]{background:var(--accent)}
.stApp .result{background:var(--soft)}
.stApp .gas{font-size:clamp(32px,3vw,46px);overflow-wrap:anywhere}
.stApp .ring{width:166px;height:166px;zoom:1;background:conic-gradient(var(--accent) var(--p),var(--rail) 0)}
.stApp .ring div{width:144px;height:144px;background:var(--field);font-size:20px}
.stApp .ring b{font-size:32px}
.stApp .scoreline{flex-wrap:wrap;gap:4px 12px}
.stApp .scoreline b{margin-left:auto;font-variant-numeric:tabular-nums}
.stApp .track{background:var(--rail)}
.stApp .track i{height:13px}
.stApp .matrix{overflow:auto}
.stApp .matrix table{width:100%;background:var(--field)}
.stApp .matrix :is(td,th){padding:12px;border-color:var(--edge);text-align:left}
.stApp .matrix th{background:var(--soft)}
@media(max-width:980px){.stApp .stMain [data-testid=stHorizontalBlock]:has(> [data-testid=stColumn] .result){flex-direction:column}.stApp .stMain [data-testid=stHorizontalBlock]:has(> [data-testid=stColumn] .result)>[data-testid=stColumn]{width:100%;flex:auto}}
</style>
""")
wave = ''.join(f'<i style="height:{h}%;animation-delay:-{j*.12}s"></i>'
               for j,h in enumerate([7,12,20,32,25,13,9,17,45,70,96,72,46,25,12,7,14,29,54,85,67,40,22,14,8,15,27,44,34,19,10,6]))
html(f'<div class="hero"><div><small>GAS ANALYSIS &nbsp; / &nbsp; RESEARCH LAB</small><h1>Electronic Nose</h1><span>Physics-guided gas identification</span></div><div class="wave" aria-hidden="true">{wave}</div></div>')

def bars(items):
    out = ''
    for i,(title,value) in enumerate(items):
        color = '#0a8379' if i==0 else '#7595bd'
        out += (f'<div class="scoreline"><span>{escape(title)}</span><b>{value:.2f}%</b></div>'
                f'<div class="track"><i style="width:{value}%;background:{color}"></i></div>')
    html(out)

analysis, benchmark, about = st.tabs(["Sample analysis", "Performance", "About"])
state = st.session_state
state.setdefault("sample",0)
last = len(X_test_seq)-1

def step(delta):
    state.sample = max(0,min(last,state.sample+delta))

features = {16:"Sensor 2 · Desorption rate",9:"Sensor 2 · Steady state",
            68:"Sensor 9 · Transient",13:"Sensor 2 · Adsorption rate"}

def reset():
    for n in features:
        state.pop(f"reading{n}",None)

with analysis:
    left,right = st.columns([.85,1.35],gap="medium")
    with left, st.container(border=True):
        st.subheader("Test sample")
        idx = st.number_input(f"Sample index · 0 to {last:,}",0,last,key="sample",step=1)
        a,b = st.columns(2)
        a.button("← Previous",on_click=step,args=(-1,),disabled=idx==0,width="stretch")
        b.button("Next →",on_click=step,args=(1,),disabled=idx==last,width="stretch")
        if state.get("previous") != idx:
            reset()
            state.previous = idx
        original = X_test_seq.iloc[[idx]].copy()
        row = original.copy()
        batch = batches_seq.iloc[idx]
        st.divider()
        st.subheader("Sensor features")
        manual = st.toggle("Edit readings",on_change=reset)
        if manual:
            st.caption("Press Enter to update. Changing samples clears edits.")
        for n,title in features.items():
            col = f"Feature_{n}"
            v = float(original[col].iloc[0])
            if manual:
                row[col] = st.number_input(title,value=v,format="%.4f",key=f"reading{n}")
            else:
                html(f'<div class="scoreline"><span>{title}</span><b>{v:,.4f}</b></div>')
        if manual:
            st.button("Reset readings",on_click=reset)
        st.caption("4 of 128 features shown · Batches 8–10")

    with right, st.container(border=True):
        base = compute_ensemble_probs(original)
        probs = compute_ensemble_probs(row) if manual else base
        order = np.argsort(probs)[::-1]
        ids = seq_model.classes_
        first,second = order[:2]
        pred,runner = int(ids[first]),int(ids[second])
        score = float(probs[first])*100
        truth = int(y_test_seq.iloc[idx])
        name,formula = gas_labels[pred].split(' (')
        formula = formula[:-1].translate(str.maketrans('0123456789','₀₁₂₃₄₅₆₇₈₉'))
        mode = "Simulation" if manual else "Test prediction"
        html(f'<div class="result"><div><div class="tag">{mode.upper()} · BATCH {batch}</div><div class="gas">{name}</div>{formula} &nbsp; · &nbsp; Sample #{idx}</div><div class="ring" style="--p:{score}%"><div><b>{score:.1f}%</b>Confidence</div></div></div>')
        if manual:
            old = int(np.argmax(base))
            st.write(f"Original prediction · **{gas_labels[ids[old]]}** ({base[old]:.1%})")
            st.caption(f"Score change for {name}  {score-100*base[first]:+.2f} percentage points")
        else:
            status = "Match" if pred==truth else "Mismatch"
            st.write(f"**{status}**  ·  Reference gas  **{gas_labels[truth]}**")
        st.subheader("Gas probabilities")
        bars([(gas_labels[ids[i]],float(probs[i])*100) for i in order])
        gap = score-100*probs[second]
        if gap < 25:
            st.warning(f"Close result · {gap:.1f} points separate the top two gases. " +
                       pair_explanations.get(frozenset([pred,runner]),"Review the sensor readings."))
        else:
            st.caption(f"{'Strong' if score>=80 else 'Moderate'} model confidence · {gap:.1f} points ahead of {gas_labels[runner]}.")
        with st.expander("Performance for this gas"):
            st.write(gas_reliability_notes[pred])
        st.download_button("Download results ↓",pd.DataFrame({
            "Sample":idx,"Batch":batch,"Mode":mode,"Gas":[gas_labels[ids[i]] for i in order],
            "Probability (%)":[round(probs[i]*100,5) for i in order],
            **{k:[row[k].iloc[0]]*len(ids) for k in row.columns if k in [f"Feature_{n}" for n in features]}
        }).to_csv(index=False),f"sample_{idx}.csv","text/csv")

with benchmark:
    html('<div class="bench"><div class="tag">HELD-OUT TEST SET</div><div class="gas">75.72% accuracy</div>4,276 samples · Batches 8–10 · 6 gases</div>')
    with st.container(border=True):
        metric = st.radio("Compare gases by",["F1-Score","Precision","Recall"],horizontal=True)
        column = next(c for c in gas_metrics_df if metric in c)
        bars(sorted([(g,float(s.rstrip("%"))) for g,s in zip(gas_metrics_df.Gas,gas_metrics_df[column])], key=lambda x:-x[1]))
        html('<div class="matrix" tabindex="0">' + gas_metrics_df.to_html(index=False,border=0).replace("\n","") + "</div>")
        st.download_button("Download benchmark ↓",gas_metrics_df.to_csv(index=False),"benchmark.csv","text/csv")
    st.caption("Reported evaluation results are fixed. Editing a sample does not retrain the model or change these metrics.")
with about:
    st.subheader("Explore the electronic nose")
    st.write("Choose a recorded sample to compare the prediction with its reference label. Turn on Edit readings to simulate changes in four sensor features.")
    st.write("The model combines a scaled SVM (35%), sensor ratios (25%), a neural network (20%) and dynamic features (20%). Ethanol and acetaldehyde scores are adjusted before normalization.")
    st.write("Confidence describes the model’s score for one sample. Accuracy measures correct predictions across the test set. This research demo uses stored data and cannot monitor live gas exposure.")
