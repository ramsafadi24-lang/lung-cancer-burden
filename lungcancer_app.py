import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from lifelines import KaplanMeierFitter

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Lung Cancer Burden Dashboard",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# STYLING — tight, no-scroll layout
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* remove all default padding so we own every pixel */
    .block-container {
        padding-top: 0.6rem !important;
        padding-bottom: 0.4rem !important;
        padding-left: 1.2rem !important;
        padding-right: 1.2rem !important;
        max-width: 100% !important;
    }

    /* kill gap between plotly charts */
    div[data-testid="stVerticalBlock"] > div { gap: 0rem !important; }
    div[data-testid="column"] { padding: 0 4px !important; }

    .dash-title {
        font-size: 17px; font-weight: 600; color: #1a1a1a;
        letter-spacing: -0.02em; margin: 0; padding: 0;
    }
    .dash-sub {
        font-size: 10px; color: #aaa; margin: 0 0 4px 0;
    }
    .row-label {
        font-size: 9px; font-weight: 700; color: #bbb;
        text-transform: uppercase; letter-spacing: 0.1em;
        border-bottom: 1px solid #f0f0f0;
        margin-bottom: 2px; padding-bottom: 2px;
    }
    .insight {
        font-size: 10px; color: #666; line-height: 1.5;
        padding: 4px 8px; border-left: 2px solid #2C6FBF;
        background: #f7f9fc; border-radius: 0 4px 4px 0;
        margin-top: 2px;
    }
    /* hide streamlit menu & footer */
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# COLOURS
# ─────────────────────────────────────────────
C_BLUE  = "#2C6FBF"
C_PINK  = "#C2587A"
C_TEAL  = "#1A9E7A"
C_AMBER = "#D68A00"
C_RED   = "#C84040"
C_SLATE = "#8A96A3"
C_LIGHT = "#DDE8F5"
SEQ     = ["#DDE8F5","#AECAE8","#7AADD8","#4A8DC6","#2C6FBF","#1A4F8A","#0F3060"]

PB = dict(plot_bgcolor="white", paper_bgcolor="white",
          font=dict(family="Inter,sans-serif", size=10, color="#444"))

def ax(title="", grid=True, fmt=None):
    d = dict(
        title=dict(text=title, font=dict(size=9, color="#aaa")),
        showgrid=grid, gridcolor="#f4f4f4", gridwidth=1,
        zeroline=False, showline=False,
        tickfont=dict(size=9, color="#888"),
    )
    if fmt: d["tickformat"] = fmt
    return d

def m(t=30, b=22, l=18, r=18):
    return dict(t=t, b=b, l=l, r=r)

# ─────────────────────────────────────────────
# FILE PATHS
# ─────────────────────────────────────────────
PATH_LCFS     = "LC_FS.csv"
PATH_CLINICAL = "Stats_Clinical.xlsx"
PATH_SURVIVAL = "Survival.csv"
M_COL         = "Ｍ-Stage"

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    lc = pd.read_csv(PATH_LCFS)
    for c in ["SMOKING","YELLOW_FINGERS","ANXIETY","PEER_PRESSURE","CHRONIC_DISEASE",
              "FATIGUE","ALLERGY","WHEEZING","ALCOHOL_CONSUMING","COUGHING",
              "SHORTNESS_OF_BREATH","SWALLOWING_DIFFICULTY","CHEST_PAIN"]:
        lc[c + "_bool"] = lc[c] == 2
    lc["diagnosed"] = lc["LUNG_CANCER"] == "YES"

    cl = pd.read_excel(PATH_CLINICAL)
    cl["metastatic"]  = cl[M_COL].astype(str).str.strip() != "0"
    cl["smoke_label"] = cl["Smoking History"].map({1:"Smoker", 0:"Non-smoker"})

    sv = pd.read_csv(PATH_SURVIVAL)
    sv["sex_label"] = sv["sex"].map({1:"Male", 2:"Female"})
    sv["event"]     = sv["status"].map({2:1, 1:0})
    sv = sv.dropna(subset=["ph.ecog"])
    sv["ecog_int"]   = sv["ph.ecog"].astype(int)
    sv["ecog_label"] = sv["ecog_int"].map({0:"ECOG 0",1:"ECOG 1",2:"ECOG 2",3:"ECOG 3"})
    return lc, cl, sv

try:
    df_lc, df_cl, df_sv = load_data()
except FileNotFoundError as e:
    st.error(f"Could not load data: {e}")
    st.stop()

# ─────────────────────────────────────────────
# SIDEBAR FILTERS  (collapsed by default)
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Filters")
    st.markdown("**Q1 & Q2**")
    gender_sel = st.multiselect("Sex", ["M","F"], default=["M","F"],
                                format_func=lambda x: "Male" if x=="M" else "Female")
    age_sel    = st.slider("Age range", 30, 80, (30, 80))
    diag_sel   = st.radio("Diagnosis", ["All patients","Diagnosed only","Not diagnosed"])

    st.divider()
    st.markdown("**Q3**")
    sex_cl_sel = st.multiselect("Sex", ["M","F"], default=["M","F"],
                                format_func=lambda x: "Male" if x=="M" else "Female",
                                key="sex_cl")
    smoke_sel  = st.radio("Smoking", ["All","Smoker","Non-smoker"])

    st.divider()
    st.markdown("**Q4**")
    ecog_all = sorted(df_sv["ecog_int"].unique())
    ecog_sel = st.multiselect("ECOG scores", ecog_all, default=ecog_all,
                              format_func=lambda x: f"ECOG {x}")
    km_group = st.radio("KM stratify by", ["Sex","ECOG score"])
    st.divider()
    st.caption("MSBA382 · Healthcare Analytics")

# ─────────────────────────────────────────────
# APPLY FILTERS
# ─────────────────────────────────────────────
dfl = df_lc[df_lc["GENDER"].isin(gender_sel) & df_lc["AGE"].between(*age_sel)].copy()
if   diag_sel == "Diagnosed only":  dfl = dfl[dfl["diagnosed"]]
elif diag_sel == "Not diagnosed":   dfl = dfl[~dfl["diagnosed"]]

dcl = df_cl[df_cl["Sex"].isin(sex_cl_sel)].copy()
if   smoke_sel == "Smoker":      dcl = dcl[dcl["Smoking History"]==1]
elif smoke_sel == "Non-smoker":  dcl = dcl[dcl["Smoking History"]==0]

dsv = df_sv[df_sv["ecog_int"].isin(ecog_sel)].copy()

H = 240   # uniform chart height

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<p class="dash-title">🫁 Lung Cancer Burden Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="dash-sub">Understanding the Burden of Lung Cancer</p>', unsafe_allow_html=True)

st.divider()

# ══════════════════════════════════════════════════════════════
# ROW 1  —  Q1 (2 charts)  +  Q2 (2 charts)   → 4 columns
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="row-label">Q1 — Who presents?&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Q2 — What drives diagnosis?</div>', unsafe_allow_html=True)

r1c1, r1c2, r1c3, r1c4 = st.columns([1.15, 0.7, 1.15, 0.7])

# ── R1C1: Age × sex grouped bar ───────────────
with r1c1:
    bins   = [29,39,49,59,69,80]
    blabels = ["30–39","40–49","50–59","60–69","70–80"]
    dfl2 = dfl.copy()
    dfl2["age_bin"] = pd.cut(dfl2["AGE"], bins=bins, labels=blabels)
    age_sex = dfl2.groupby(["age_bin","GENDER"], observed=True).size().unstack(fill_value=0)

    fig1 = go.Figure()
    for g, col, nm in [("M", C_BLUE, "Male"), ("F", C_PINK, "Female")]:
        if g in age_sex.columns:
            fig1.add_trace(go.Bar(
                name=nm, x=age_sex.index.astype(str), y=age_sex[g],
                marker_color=col, marker_cornerradius=3,
                hovertemplate="%{x}: <b>%{y}</b><extra>"+nm+"</extra>",
            ))
    fig1.update_layout(
        **PB, title="Age distribution by sex",
        barmode="group", height=H, margin=m(30,36,30,10),
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=9),
                    bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(**ax("Age group", grid=False)),
        yaxis=dict(**ax("Patients")),
        bargap=0.2,
    )
    st.plotly_chart(fig1, use_container_width=True, config={"displayModeBar":False})

# ── R1C2: Sex donut ───────────────────────────
with r1c2:
    diag_sex  = dfl[dfl["diagnosed"]]["GENDER"].value_counts()
    sex_names = ["Male" if g=="M" else "Female" for g in diag_sex.index]

    fig2 = go.Figure(go.Pie(
        labels=sex_names, values=diag_sex.values,
        hole=0.68, marker_colors=[C_BLUE, C_PINK],
        marker_line=dict(color="white", width=2),
        textinfo="none",
        hovertemplate="%{label}: <b>%{value}</b> (%{percent})<extra></extra>",
    ))
    fig2.update_layout(
        **PB, title="Sex split<br><sup>Diagnosed</sup>",
        height=H, margin=m(30,30,10,10),
        showlegend=True,
        legend=dict(orientation="h", x=0.5, y=-0.08, xanchor="center",
                    font=dict(size=9), bgcolor="rgba(0,0,0,0)"),
        annotations=[dict(text=f"<b>{diag_sex.sum()}</b><br><span style='font-size:8px'>cases</span>",
                          x=0.5, y=0.5, showarrow=False,
                          font=dict(size=12, color="#444"))],
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── R1C3: Symptom prevalence overlay bar ──────
with r1c3:
    smap = {
        "COUGHING_bool":"Coughing",
        "CHEST_PAIN_bool":"Chest pain",
        "SHORTNESS_OF_BREATH_bool":"Shortness of breath",
        "FATIGUE_bool":"Fatigue",
        "WHEEZING_bool":"Wheezing",
        "ANXIETY_bool":"Anxiety",
        "CHRONIC_DISEASE_bool":"Chronic disease",
        "ALCOHOL_CONSUMING_bool":"Alcohol use",
        "SMOKING_bool":"Smoking",
    }
    yg = dfl[dfl["diagnosed"]]
    ng = dfl[~dfl["diagnosed"]]
    rows = []
    for cb, lb in smap.items():
        if cb in dfl.columns:
            rows.append({"s": lb,
                         "Y": round(yg[cb].mean()*100,1) if len(yg) else 0,
                         "N": round(ng[cb].mean()*100,1) if len(ng) else 0})
    sd = pd.DataFrame(rows).sort_values("Y", ascending=True)

    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        name="Not diagnosed", y=sd["s"], x=sd["N"],
        orientation="h", marker_color="#B0BEC5", marker_cornerradius=3,
        hovertemplate="%{y}: <b>%{x:.1f}%</b><extra>Not diagnosed</extra>",
    ))
    fig3.add_trace(go.Bar(
        name="Diagnosed", y=sd["s"], x=sd["Y"],
        orientation="h", marker_color=C_BLUE, marker_cornerradius=3,
        hovertemplate="%{y}: <b>%{x:.1f}%</b><extra>Diagnosed</extra>",
    ))
    fig3.update_layout(
        **PB, title="Symptom prevalence by diagnosis",
        barmode="overlay", height=H, margin=m(30,24,36,10),
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=9),
                    bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(**ax("% of patients"), range=[38,60]),
        yaxis=dict(**ax(grid=False)),
    )
    st.plotly_chart(fig3, use_container_width=True)

# ── R1C4: Smoking by cohort stacked ───────────
with r1c4:
    smk = {
        "Source":     ["Screening", "Clinical"],
        "Smoker":     [round((df_lc["SMOKING"]==2).mean()*100,1),
                       round((df_cl["Smoking History"]==1).mean()*100,1)],
        "Non-smoker": [round((df_lc["SMOKING"]==1).mean()*100,1),
                       round((df_cl["Smoking History"]==0).mean()*100,1)],
    }
    fig4 = go.Figure()
    fig4.add_trace(go.Bar(
        name="Smoker", x=smk["Source"], y=smk["Smoker"],
        marker_color=C_BLUE, marker_cornerradius=3,
        text=[f"{v}%" for v in smk["Smoker"]],
        textposition="inside", textfont=dict(color="white", size=10),
        hovertemplate="%{x}<br>Smoker: <b>%{y:.1f}%</b><extra></extra>",
    ))
    fig4.add_trace(go.Bar(
        name="Non-smoker", x=smk["Source"], y=smk["Non-smoker"],
        marker_color=C_LIGHT, marker_cornerradius=3,
        text=[f"{v}%" for v in smk["Non-smoker"]],
        textposition="inside", textfont=dict(color="#555", size=10),
        hovertemplate="%{x}<br>Non-smoker: <b>%{y:.1f}%</b><extra></extra>",
    ))
    fig4.update_layout(
        **PB, title="Smoking status<br><sup>By data source</sup>",
        barmode="stack", height=H, margin=m(30,36,10,10),
        legend=dict(orientation="v", x=1.02, y=0.95, font=dict(size=9),
                    bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(**ax(grid=False)),
        yaxis=dict(**ax("% patients"), range=[0,108]),
    )
    st.plotly_chart(fig4, use_container_width=True)

# Row 1 insight strip
st.markdown(
    '<div class="insight">'
    '<b>Q1:</b> Peak presentation age 60–80 yrs; sex split nearly equal among diagnosed (F 50.3% / M 49.7%). &nbsp;|&nbsp; '
    '<b>Q2:</b> Coughing and chest pain show the clearest diagnostic separation. Smoking prevalence consistent across cohorts (~44–49%).'
    '</div>', unsafe_allow_html=True
)

st.divider()

# ══════════════════════════════════════════════════════════════
# ROW 2  —  Q3 (3 charts)  +  Q4 (2 charts)   → 5 columns
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="row-label">Q3 — How advanced at presentation?&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Q4 — How do patients fare?</div>', unsafe_allow_html=True)

r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns([0.8, 0.65, 0.85, 1.1, 0.85])

# ── R2C1: T-stage horizontal bar ──────────────
with r2c1:
    t_raw = dcl["T-Stage"].value_counts().sort_values(ascending=True)
    tl    = ["T-"+str(s) for s in t_raw.index]
    nt    = len(tl)
    tc    = SEQ[-nt:] if nt <= len(SEQ) else [C_BLUE]*nt

    fig5 = go.Figure(go.Bar(
        y=tl, x=t_raw.values, orientation="h",
        marker_color=tc, marker_cornerradius=3,
        text=t_raw.values, textposition="outside",
        textfont=dict(size=9, color="#555"),
        hovertemplate="%{y}: <b>%{x}</b> patients<extra></extra>",
    ))
    fig5.update_layout(
        **PB, title="T-stage:Tumour size",
        height=H, margin=m(30,24,46,36), showlegend=False,
        xaxis=dict(**ax("Patients")),
        yaxis=dict(**ax(grid=False)),
    )
    st.plotly_chart(fig5, use_container_width=True)

# ── R2C2: N-stage horizontal bar ──────────────
with r2c2:
    n_raw = dcl["N-Stage"].value_counts().sort_index(ascending=False)
    nl    = ["N"+str(s) for s in n_raw.index]
    nc_map = {"N0":C_TEAL,"N1":C_BLUE,"N2":C_AMBER,"N3":C_RED}
    nc    = [nc_map.get(l, C_SLATE) for l in nl]

    fig6 = go.Figure(go.Bar(
        y=nl, x=n_raw.values, orientation="h",
        marker_color=nc, marker_cornerradius=3,
        text=n_raw.values, textposition="outside",
        textfont=dict(size=9, color="#555"),
        hovertemplate="%{y}: <b>%{x}</b> patients<extra></extra>",
    ))
    fig6.update_layout(
        **PB, title="N-stage:Lymph nodes",
        height=H, margin=m(30,24,30,34), showlegend=False,
        xaxis=dict(**ax("Patients")),
        yaxis=dict(**ax(grid=False)),
    )
    st.plotly_chart(fig6, use_container_width=True)

# ── R2C3: Metastasis × smoking grouped bar ────
with r2c3:
    if len(dcl) > 0:
        cross = dcl.groupby(["smoke_label","metastatic"]).size().unstack(fill_value=0)
        if True in cross.columns and False in cross.columns:
            fig7 = go.Figure()
            fig7.add_trace(go.Bar(
                name="Non-metastatic", x=cross.index, y=cross[False],
                marker_color=C_BLUE, marker_cornerradius=3,
                text=cross[False], textposition="outside",
                textfont=dict(size=9),
                hovertemplate="%{x}<br>Non-metastatic: <b>%{y}</b><extra></extra>",
            ))
            fig7.add_trace(go.Bar(
                name="Metastatic", x=cross.index, y=cross[True],
                marker_color=C_RED, marker_cornerradius=3,
                text=cross[True], textposition="outside",
                textfont=dict(size=9),
                hovertemplate="%{x}<br>Metastatic: <b>%{y}</b><extra></extra>",
            ))
            fig7.update_layout(
                **PB, title="Metastasis by smoking",
                barmode="group", height=H, margin=m(30,36,10,10),
                legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=9),
                            bgcolor="rgba(0,0,0,0)"),
                xaxis=dict(**ax(grid=False)),
                yaxis=dict(**ax("Patients")),
            )
            st.plotly_chart(fig7, use_container_width=True)
        else:
            st.info("Adjust filter.")

# ── R2C4: Kaplan-Meier curves ─────────────────
with r2c4:
    kmf  = KaplanMeierFitter()
    fig8 = go.Figure()

    if km_group == "Sex":
        groups  = ["Male","Female"]
        palette = {"Male":C_BLUE,"Female":C_PINK}
        col_key = "sex_label"
        km_title = "Kaplan-Meier by sex"
    else:
        groups  = sorted(dsv["ecog_int"].unique())
        palette = {0:C_TEAL,1:C_BLUE,2:C_AMBER,3:C_RED}
        col_key = "ecog_int"
        km_title = "Kaplan-Meier by ECOG"

    for grp in groups:
        sub = dsv[dsv[col_key]==grp]
        if len(sub) < 3: continue
        color = palette.get(grp, C_SLATE)
        lbl   = f"{grp} (n={len(sub)})" if km_group=="Sex" else f"ECOG {grp} (n={len(sub)})"
        kmf.fit(sub["time"], event_observed=sub["event"], label=lbl)
        t    = kmf.survival_function_.index.values
        s    = kmf.survival_function_[lbl].values
        ci_lo = kmf.confidence_interval_.iloc[:,0].values
        ci_hi = kmf.confidence_interval_.iloc[:,1].values
        med   = kmf.median_survival_time_
        med_s = f"{int(med)}d" if not np.isnan(med) else "N/R"

        fig8.add_trace(go.Scatter(
            x=np.concatenate([t, t[::-1]]),
            y=np.concatenate([ci_hi, ci_lo[::-1]]),
            fill="toself", fillcolor=color, opacity=0.08,
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        ))
        fig8.add_trace(go.Scatter(
            x=t, y=s, name=f"{lbl} · {med_s}",
            line=dict(color=color, width=2), mode="lines",
            hovertemplate="Day %{x}: %{y:.1%}<extra>"+lbl+"</extra>",
        ))

    fig8.add_hline(y=0.5, line_dash="dot", line_color="#ccc", line_width=1,
                   annotation_text="50%", annotation_font_size=8,
                   annotation_position="right")
    fig8.update_layout(
        **PB, title=km_title, height=H, margin=m(30,36,10,10),
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=8),
                    bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(**ax("Days"), range=[0,1030]),
        yaxis=dict(**ax("Survival prob.", grid=True), tickformat=".0%", range=[0,1.05]),
    )
    st.plotly_chart(fig8, use_container_width=True)

# ── R2C5: ECOG median survival bar ────────────
with r2c5:
    ecog_med = (
        dsv.groupby(["ecog_int","ecog_label"])["time"]
        .agg(median="median", count="count")
        .reset_index().sort_values("ecog_int")
    )
    bc = [{0:C_TEAL,1:C_BLUE,2:C_AMBER,3:C_RED}.get(i,C_SLATE)
          for i in ecog_med["ecog_int"]]

    ECOG_DESC = {
        0: "ECOG 0<br><sup style='color:#aaa'>Fully active</sup>",
        1: "ECOG 1<br><sup style='color:#aaa'>Restricted activity</sup>",
        2: "ECOG 2<br><sup style='color:#aaa'>Self-care only</sup>",
        3: "ECOG 3<br><sup style='color:#aaa'>Limited self-care</sup>",
    }
    y_labels = [ECOG_DESC.get(i, f"ECOG {i}") for i in ecog_med["ecog_int"]]

    fig9 = go.Figure(go.Bar(
        y=y_labels, x=ecog_med["median"],
        orientation="h", marker_color=bc, marker_cornerradius=3,
        text=[f"{int(v)}d"+(" ⚠" if n==1 else "")
              for v,n in zip(ecog_med["median"], ecog_med["count"])],
        textposition="outside", textfont=dict(size=9, color="#555"),
        customdata=[
            f"{row['ecog_label']}<br>Median: {int(row['median'])}d · n={int(row['count'])}"
            + ("<br><i>n=1 — caution</i>" if row["count"]==1 else "")
            for _,row in ecog_med.iterrows()
        ],
        hovertemplate="%{customdata}<extra></extra>",
    ))
    fig9.update_layout(
        **PB, title="Median survival by ECOG",
        height=H, margin=m(30,24,10,120), showlegend=False,
        xaxis=dict(**ax("Median days"), range=[0,370]),
        yaxis=dict(**ax(grid=False)),
    )
    st.plotly_chart(fig9, use_container_width=True)

# Row 2 insight strip
st.markdown(
    '<div class="insight">'
    '<b>Q3:</b> Most patients present T1c (localised) yet 22% show N3 lymph node spread — suggesting delayed referral. &nbsp;|&nbsp; '
    '<b>Q4:</b> Females survive a median 293 days vs 224 for males. ECOG 0 patients survive 303 days vs 182 at ECOG 2. '
    '<span style="color:#b08000"> ⚠ ECOG 3 n=1.</span>'
    '</div>', unsafe_allow_html=True
)

st.divider()

# ── Stakeholder Questions Answered ────────────────────────────────────────
st.markdown("""
<style>
.qa-section-title {
    font-size: 11px; font-weight: 700; color: #888;
    text-transform: uppercase; letter-spacing: 0.12em;
    margin: 6px 0 10px 0;
}
.qa-grid {
    display: flex; flex-wrap: wrap; gap: 8px;
}
.qa-card {
    flex: 1 1 calc(20% - 8px);
    background: #f7f9fc;
    border-radius: 8px;
    border-left: 3px solid #2C6FBF;
    padding: 8px 10px;
    min-width: 160px;
}
.qa-q {
    font-size: 9px; font-weight: 700; color: #2C6FBF;
    text-transform: uppercase; letter-spacing: 0.08em;
    margin-bottom: 3px;
}
.qa-a {
    font-size: 10px; color: #444; line-height: 1.45;
}
</style>
<div class="qa-section-title">Questions Answered</div>
<div class="qa-grid">
  <div class="qa-card">
    <div class="qa-q">Who is affected?</div>
    <div class="qa-a">Peak presentation 60–80 yrs; near-equal sex split (F 50.3% / M 49.7%) among diagnosed cases.</div>
  </div>
  <div class="qa-card">
    <div class="qa-q">What drives diagnosis?</div>
    <div class="qa-a">Coughing and chest pain show the clearest separation between diagnosed and non-diagnosed patients.</div>
  </div>
  <div class="qa-card">
    <div class="qa-q">How advanced at presentation?</div>
    <div class="qa-a">Most present at T1c (localised), yet 22% have N3 lymph node spread — indicating delayed referral.</div>
  </div>
  <div class="qa-card">
    <div class="qa-q">How do patients fare?</div>
    <div class="qa-a">Females survive a median 293 vs 224 days for males. ECOG 0 patients fare best at 303 days median.</div>
  </div>
  <div class="qa-card">
    <div class="qa-q">Where should interventions focus?</div>
    <div class="qa-a">Earlier referral for symptomatic patients, and functional status support to improve ECOG scores.</div>
  </div>
</div>
""", unsafe_allow_html=True)
