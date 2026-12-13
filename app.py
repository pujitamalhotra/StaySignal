import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import explain as X, insights as I, pipeline as P

st.set_page_config(page_title="StaySignal", layout="wide")

INK, TEAL, MIST = "#1D2B3A", "#0E7C7B", "#D9E1E6"
BAND_COLOR = {"Low": "#6BA292", "Medium": "#E9A23B", "High": "#C8463D"}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=Public+Sans:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, .stDataFrame, label, button { font-family: 'Public Sans', system-ui, sans-serif; }
.block-container { max-width: 1120px; padding-top: 4.6rem; padding-bottom: 4rem; }
header[data-testid="stHeader"] { background: rgba(251, 252, 252, 0.92); }
.stApp::before { content: ""; position: fixed; top: 0; left: 0; right: 0; height: 4px; z-index: 1000000;
                 background: linear-gradient(90deg, #0E7C7B 0%, #6BA292 55%, #E9A23B 80%, #C8463D 100%); }
.brandrow { display: flex; align-items: center; gap: 0.8rem; }
.brandname { font-family: 'Newsreader', Georgia, serif; font-size: 1.7rem; font-weight: 600; line-height: 1.1; color: #1D2B3A; }
.brandname span { color: #0E7C7B; }
.brandtag { color: #4A5B6C; font-size: 0.86rem; margin-top: 0.1rem; }
.stats { display: flex; flex-wrap: wrap; gap: 0.4rem 0; margin: 0.4rem 0 1.1rem; }
.stats > div { padding: 0.1rem 2rem 0.1rem 1.1rem; border-left: 2px solid #D9E1E6; }
.stats > div:first-child { padding-left: 0; border-left: 0; }
.stats .num { display: block; font-family: 'Newsreader', Georgia, serif; font-size: 2.3rem; font-weight: 500; line-height: 1.05; color: #0E7C7B; }
.stats .lab { display: block; color: #4A5B6C; font-size: 0.85rem; margin-top: 0.15rem; }
@media (max-width: 640px) {
  .stats { display: grid; grid-template-columns: 1fr 1fr; gap: 0.9rem 0; }
  .stats > div { border-left: 0; padding: 0 1rem 0 0; }
}
.foot { color: #4A5B6C; font-size: 0.85rem; max-width: 56em; }
.stMarkdown p.brand { font-family: 'Newsreader', Georgia, serif; font-size: 1.35rem; font-weight: 600; color: #0E7C7B; margin: 0; }
.stMarkdown p.hero { font-family: 'Newsreader', Georgia, serif; font-size: clamp(1.9rem, 3.6vw, 2.9rem); line-height: 1.18;
        font-weight: 500; color: #1D2B3A; max-width: 24em; margin: 1.2rem 0 0.9rem; }
.stMarkdown p.facts { color: #4A5B6C; font-size: 0.95rem; line-height: 1.55; max-width: 62em; margin: 0; }
.stMarkdown p.lede { color: #4A5B6C; line-height: 1.6; max-width: 44em; margin: 0 0 0.8rem; }
.stMarkdown h2 { font-family: 'Newsreader', Georgia, serif; font-weight: 600; font-size: 1.7rem; letter-spacing: -0.01em; color: #1D2B3A; }
hr.rule { border: 0; border-top: 1px solid #D9E1E6; margin: 2.4rem 0 1.6rem; }
.stMarkdown p.driver { margin: 0 0 0.9rem; line-height: 1.5; }
.driver b { color: #1D2B3A; }
.driver span { color: #4A5B6C; }
.stMarkdown p.demo { border-left: 4px solid #E9A23B; background: #FFF6E5; padding: 0.7rem 1rem; margin: 1.1rem 0 0.4rem; color: #1D2B3A; font-size: 0.92rem; max-width: 62em; }
.note { color: #4A5B6C; font-size: 0.88rem; max-width: 50em; }
</style>
""", unsafe_allow_html=True)


def style(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=34, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Public Sans, system-ui, sans-serif", color=INK, size=13), showlegend=False)
    fig.update_xaxes(gridcolor=MIST, zeroline=False)
    fig.update_yaxes(gridcolor=MIST, zeroline=False)
    return fig


def rule():
    st.markdown('<hr class="rule">', unsafe_allow_html=True)


# ---------- header and settings ----------
left, right = st.columns([5, 1], vertical_alignment="center")
LOGO = ('<svg width="40" height="40" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="StaySignal logo">'
        '<rect x="3" y="24" width="9" height="12" rx="2" fill="#6BA292"/>'
        '<rect x="15.5" y="15" width="9" height="21" rx="2" fill="#E9A23B"/>'
        '<rect x="28" y="4" width="9" height="32" rx="2" fill="#C8463D"/></svg>')
left.markdown(f'<div class="brandrow">{LOGO}<div><div class="brandname">Stay<span>Signal</span></div>'
              f'<div class="brandtag">Explainable attrition risk workbench</div></div></div>', unsafe_allow_html=True)
with right.popover("Data and settings"):
    up = st.file_uploader("Upload an employee CSV with an Attrition column (Yes/No)", type="csv")
    excl = st.checkbox("Keep gender, marital status and age out of the model", value=True,
                       help="Group checks further down still use these columns.")
    st.caption("Without an upload, StaySignal uses the file in data/raw/.")

path = P.find_dataset()
demo = False
if up is not None:
    df, source = pd.read_csv(up), "your uploaded file"
elif path is not None:
    df, source = pd.read_csv(path), path.name
else:
    from modules.demo_data import make_demo
    df, source, demo = make_demo(), "synthetic demo data", True


@st.cache_resource(show_spinner="Training and comparing three models. This takes about 20 seconds.")
def get_run(frame, exclude_protected):
    r = P.run_pipeline(frame, exclude_protected=exclude_protected)
    r["sv"] = X.shap_by_column(r)
    return r


try:
    run = get_run(df, excl)
except Exception as e:
    st.error(f"This file could not be processed: {e}. Check that it has an Attrition column with Yes/No values.")
    st.stop()

X_all, y_all = P.split_xy(df)
X_all = I.add_bands(X_all)
Xte = I.add_bands(run["Xte"])
p, yte, thr = run["p_te"], run["yte"], run["threshold"]
base = run["base_rate"]
sel = run["table"].set_index("Model").loc[run["selected"]]
DIMS = [c for c in ["Department", "JobRole", "OverTime", "TenureBand", "PromotionGap", "CommuteBand", "BusinessTravel",
                    "JobSatisfaction", "WorkLifeBalance", "EnvironmentSatisfaction", "EducationField"] if c in X_all.columns]
hot = I.hotspots(X_all, y_all, DIMS)

# ---------- opening ----------
if demo:
    st.markdown('<div class="demo"><b>Demo data.</b> This page is showing a synthetic employee file whose patterns were planted to show how '
                'StaySignal works. They say nothing about real employees. Use Data and settings to upload your own CSV, or add the IBM file to data/raw/.</div>',
                unsafe_allow_html=True)
if len(hot):
    h = hot.iloc[0]
    headline = f"{base:.0%} of employees left overall, but among {I.phrase(h.dimension, h.group)} it was {h.rate:.0%}."
else:
    headline = f"{base:.0%} of employees left, with no group standing clearly above the rest."
st.markdown(f'<p class="hero">{headline}</p>', unsafe_allow_html=True)
st.markdown(
    f'<div class="stats">'
    f'<div><span class="num">{len(df):,}</span><span class="lab">employees analysed</span></div>'
    f'<div><span class="num">{base:.1%}</span><span class="lab">left overall</span></div>'
    f'<div><span class="num">{sel["Test ROC-AUC"]:.2f}</span><span class="lab">test ROC-AUC (95% interval {run["roc_ci"][0]:.2f} to {run["roc_ci"][1]:.2f})</span></div>'
    f'<div><span class="num">3</span><span class="lab">models compared</span></div></div>', unsafe_allow_html=True)
st.markdown(
    f'<p class="facts">This briefing covers {len(df):,} employees from {source}. The model that held up best in cross-validation is '
    f'{run["selected"]}. On {len(yte)} held-out employees it scored a ROC-AUC of {sel["Test ROC-AUC"]:.2f} '
    f'(95% interval {run["roc_ci"][0]:.2f} to {run["roc_ci"][1]:.2f}), where 0.50 means no skill. '
    f'Everything here describes patterns in historical data. It does not predict any individual and should not be used to make decisions about individuals.</p>',
    unsafe_allow_html=True)
rule()

# ---------- where it concentrates + staircase ----------
a, b = st.columns([6, 5], gap="large")
with a:
    st.markdown("## Where attrition is concentrated")
    st.markdown('<p class="lede">Groups that left more often than the overall rate. They are ranked by the low end of their '
                'confidence interval, so a small group with a lucky high rate does not jump the queue.</p>', unsafe_allow_html=True)
    if len(hot):
        d = hot.iloc[::-1]
        names = [f"{I.label(r.dimension, r.group)} (n={r.n})" for r in d.itertuples()]
        fig = go.Figure(go.Bar(x=d.rate, y=names, orientation="h", marker_color=TEAL,
                               error_x=dict(type="data", symmetric=False, array=(d.ci_high - d.rate), arrayminus=(d.rate - d.ci_low), color="#7A8B99"),
                               hovertemplate="%{y}<br>left: %{x:.1%}<extra></extra>"))
        fig.add_vline(x=base, line_dash="dot", line_color=INK, annotation_text=f"overall {base:.1%}", annotation_position="top")
        fig.update_xaxes(tickformat=".0%", rangemode="tozero")
        st.plotly_chart(style(fig, 330), width="stretch")
    else:
        st.write("No group is clearly above the overall rate.")
with b:
    st.markdown("## How far to trust the risk bands")
    bs = I.band_stats(yte, p)
    fig = go.Figure(go.Bar(x=bs.band, y=bs.rate.fillna(0), marker_color=[BAND_COLOR[x] for x in bs.band],
                           text=[f"{r:.0%}<br>{int(l)} of {int(n)}" if n > 0 else "no employees" for r, l, n in zip(bs.rate.fillna(0), bs.leavers, bs.n)],
                           textposition="outside", cliponaxis=False))
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", range=[0, max(0.3, float(bs.rate.fillna(0).max()) * 1.35)])
    st.plotly_chart(style(fig, 300), width="stretch")
    hi, lo = bs.set_index("band").rate.get("High"), bs.set_index("band").rate.get("Low")
    if pd.notna(hi) and pd.notna(lo):
        st.markdown(f'<p class="note">The model puts held-out employees into three steps. Those in High left at {hi:.0%} and those in Low at {lo:.0%}, '
                    f'so the steps do climb. The cut points (0.20 and 0.40) are illustrative, and only {run["n_test_pos"]} held-out employees left, '
                    f'so each rate has a wide margin.</p>', unsafe_allow_html=True)
rule()

# ---------- drivers ----------
st.markdown("## What the model leans on")
st.markdown('<p class="lede">These factors moved the model’s estimates most. They show what it relies on, not what causes people to leave, '
            'so treat each one as a question to investigate.</p>', unsafe_allow_html=True)
imp = X.global_importance(run["sv"]).head(8)
c1, c2 = st.columns([5, 6], gap="large")
with c1:
    fig = go.Figure(go.Bar(x=imp.values[::-1], y=imp.index[::-1], orientation="h", marker_color=INK))
    fig.update_xaxes(title="average influence on the estimate (SHAP)")
    st.plotly_chart(style(fig, 340), width="stretch")
with c2:
    for f in imp.index[:6]:
        st.markdown(f'<p class="driver"><b>{f}</b><br><span>{I.prompt_for(f)}</span></p>', unsafe_allow_html=True)
rule()

# ---------- catches and misses ----------
st.markdown("## Who it catches and who it misses")
tn, fp, fn, tp = run["confusion"].ravel()
st.markdown(f'<p class="lede">At the chosen cut-off ({thr:.2f}) the model flagged {tp + fp} of {len(yte)} held-out employees. '
            f'It caught {tp} of the {tp + fn} who left and missed {fn}. Of the {tp + fp} it flagged, {fp} stayed. '
            f'A lower cut-off catches more leavers but raises false alarms, and where to set it is a judgement for HR, not for the model.</p>',
            unsafe_allow_html=True)
groups = [c for c in ["Gender", "AgeBand", "MaritalStatus", "Department"] if c in Xte.columns]
g = st.selectbox("Check performance by group", groups)
ft = I.fairness_table(Xte, yte, p, thr, g).round(3)
st.dataframe(ft, hide_index=True, width="stretch")
st.markdown('<p class="note">Groups are small and no significance tests were run, so differences are leads to look into, not findings. '
            'Keeping a column out of the model does not stop other columns from acting as stand-ins for it.</p>', unsafe_allow_html=True)
rule()

# ---------- explore ----------
st.markdown("## Explore any breakdown")
dim = st.selectbox("Break attrition down by", DIMS)
t = I.rate_table(X_all, y_all, dim)
fig = go.Figure(go.Bar(x=t.group, y=t.rate, marker_color=TEAL,
                       error_y=dict(type="data", symmetric=False, array=(t.ci_high - t.rate), arrayminus=(t.rate - t.ci_low), color="#7A8B99"),
                       customdata=np.stack([t.n, t.leavers], axis=-1),
                       hovertemplate="%{x}<br>left: %{y:.1%} (%{customdata[1]} of %{customdata[0]})<extra></extra>"))
fig.add_hline(y=base, line_dash="dot", line_color=INK, annotation_text=f"overall {base:.1%}", annotation_position="top left")
fig.update_yaxes(tickformat=".0%", rangemode="tozero")
st.plotly_chart(style(fig, 320), width="stretch")
with st.expander("See the table and download it"):
    st.dataframe(t.round(3), hide_index=True, width="stretch")
    st.download_button("Download as CSV", t.to_csv(index=False), f"attrition_by_{dim}.csv")
rule()

# ---------- model comparison ----------
st.markdown("## How the three models compare")
st.markdown(f'<p class="lede">All three were tested the same way: five-fold cross-validation on the training split, then one pass over the held-out set. '
            f'A model with no skill would score a PR-AUC near {base:.2f}. Differences between the models are small next to the margin of error.</p>',
            unsafe_allow_html=True)
st.dataframe(run["table"].round(3), hide_index=True, width="stretch")
rule()

# ---------- one profile ----------
st.markdown("## Look inside one profile")
st.markdown('<p class="lede">This shows how an explanation is built, using an anonymous held-out row. '
            'It is for understanding the method. Do not use individual scores to make employment decisions.</p>', unsafe_allow_html=True)
i = st.number_input("Held-out row", 0, len(yte) - 1, 0)
risk = float(p[i])
st.markdown(f"**Estimated risk {risk:.0%}, band {P.band_of(risk)}.** In the data this person {'left' if yte[i] == 1 else 'stayed'}. "
            "The estimate reflects how similar they look to past leavers, not a forecast about them.")
contrib = run["sv"].iloc[i].sort_values(key=abs, ascending=False).head(8)
vals = [f"{k} = {Xte.loc[i, k]}" if k in Xte.columns else k for k in contrib.index]
fig = go.Figure(go.Bar(x=contrib.values[::-1], y=vals[::-1], orientation="h",
                       marker_color=[BAND_COLOR["High"] if v > 0 else TEAL for v in contrib.values[::-1]]))
fig.update_xaxes(title="effect on the estimate (red raises it, teal lowers it)")
st.plotly_chart(style(fig, 340), width="stretch")
rule()
st.markdown('<p class="foot">StaySignal is decision support for group-level questions. It learns from historical data, it does not know who will resign, '
            'and it should not be used to make decisions about individual employees.</p>', unsafe_allow_html=True)
