import streamlit as st
import pandas as pd
import numpy as np
import string
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import io
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Faculty Feedback Opinion Mining",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #f8fafc; }

    .hero-box {
        background: linear-gradient(135deg, #1e3a5f 0%, #2E74B5 60%, #3a9bd5 100%);
        border-radius: 16px;
        padding: 2.2rem 2.5rem;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(46,116,181,0.18);
    }
    .hero-box h1 { font-size: 2.2rem; font-weight: 700; margin: 0 0 0.3rem 0; }
    .hero-box p  { font-size: 1.05rem; opacity: 0.88; margin: 0; }

    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        border-left: 4px solid #2E74B5;
        margin-bottom: 0.5rem;
    }
    .metric-card .val { font-size: 2rem; font-weight: 700; color: #1e3a5f; }
    .metric-card .lbl { font-size: 0.82rem; color: #6b7280; font-weight: 500; letter-spacing: 0.5px; text-transform: uppercase; }

    .pos-card  { border-left-color: #10b981 !important; }
    .neg-card  { border-left-color: #ef4444 !important; }
    .neu-card  { border-left-color: #f59e0b !important; }
    .acc-card  { border-left-color: #8b5cf6 !important; }

    .section-header {
        font-size: 1.25rem; font-weight: 700; color: #1e3a5f;
        border-bottom: 3px solid #2E74B5;
        padding-bottom: 0.4rem; margin: 1.5rem 0 1rem 0;
    }

    .predict-box {
        background: white; border-radius: 14px;
        padding: 1.5rem; box-shadow: 0 2px 16px rgba(0,0,0,0.08);
        border: 1px solid #e5e7eb; margin-bottom: 1rem;
    }

    .sentiment-badge-pos { background:#d1fae5; color:#065f46; padding:0.35rem 1rem; border-radius:99px; font-weight:700; font-size:1.1rem; }
    .sentiment-badge-neg { background:#fee2e2; color:#991b1b; padding:0.35rem 1rem; border-radius:99px; font-weight:700; font-size:1.1rem; }
    .sentiment-badge-neu { background:#fef3c7; color:#92400e; padding:0.35rem 1rem; border-radius:99px; font-weight:700; font-size:1.1rem; }

    .report-box {
        background: white; border-radius: 14px;
        padding: 1.6rem 1.8rem; box-shadow: 0 2px 16px rgba(0,0,0,0.07);
        border: 1px solid #e5e7eb;
    }
    .strength-item { background:#d1fae5; border-radius:8px; padding:0.55rem 0.9rem; margin:0.3rem 0; color:#065f46; font-weight:500; }
    .weakness-item { background:#fee2e2; border-radius:8px; padding:0.55rem 0.9rem; margin:0.3rem 0; color:#991b1b; font-weight:500; }
    .improve-item  { background:#eff6ff; border-radius:8px; padding:0.55rem 0.9rem; margin:0.3rem 0; color:#1e40af; font-weight:500; }

    .stDataFrame { border-radius: 10px; overflow: hidden; }
    div[data-testid="stExpander"] { border-radius: 10px; border: 1px solid #e5e7eb; }

    .sidebar-info { background:#eff6ff; border-radius:10px; padding:1rem; margin-top:1rem; font-size:0.85rem; color:#1e40af; }
</style>
""", unsafe_allow_html=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────
IMPROVEMENTS = {
    "teaching":        "💡 Incorporate more real-world examples and interactive activities.",
    "communication":   "💡 Send weekly updates and improve clarity in assignment instructions.",
    "assessment":      "💡 Provide detailed rubrics and timely feedback on all submissions.",
    "availability":    "💡 Expand office hours and respond to emails within 24 hours.",
    "behavior":        "💡 Foster an inclusive classroom environment and encourage questions.",
    "motivation":      "💡 Share career relevance of topics and celebrate student achievements.",
    "professionalism": "💡 Maintain punctuality and follow the course plan consistently.",
}

def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

@st.cache_resource
def train_model(df):
    df = df.copy()
    df['cleaned'] = df['feedback_text'].apply(clean_text)
    vectorizer = TfidfVectorizer(max_features=500)
    X = vectorizer.fit_transform(df['cleaned'])
    y = df['sentiment']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = MultinomialNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = round(accuracy_score(y_test, y_pred) * 100, 2)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=['positive', 'neutral', 'negative'])
    return vectorizer, model, acc, report, cm

def predict_single(text, vectorizer, model):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    return pred, dict(zip(model.classes_, proba))

def sentiment_color(s):
    if s == 'positive': return 'background-color: #d1fae5; color: #065f46'
    if s == 'negative': return 'background-color: #fee2e2; color: #991b1b'
    return 'background-color: #fef3c7; color: #92400e'

def faculty_report(fdf):
    pos = fdf[fdf['sentiment']=='positive']['feedback_category'].value_counts().head(3)
    neg = fdf[fdf['sentiment']=='negative']['feedback_category'].value_counts().head(3)
    return pos, neg

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/graduation-cap.png", width=64)
    st.markdown("## 🎓 Faculty Feedback\n### Opinion Mining")
    st.markdown("---")
    mode = st.radio("**Select Input Mode**", ["📝 Text Input", "📂 Upload CSV Dataset"], index=0)
    st.markdown("---")
    st.markdown("""
    <div class='sidebar-info'>
    <b>How it works:</b><br>
    1. Enter text OR upload CSV<br>
    2. ML model predicts sentiment<br>
    3. Select faculty to view report<br>
    4. See charts + strengths/weaknesses
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Built with Scikit-learn + Streamlit")

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero-box'>
  <h1>🎓 Faculty Feedback Opinion Mining</h1>
  <p>NLP-powered sentiment analysis — identify faculty strengths, weaknesses & improvements from student feedback</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# MODE 1 — TEXT INPUT
# ══════════════════════════════════════════════════════════════════════════════
if mode == "📝 Text Input":
    st.markdown("<div class='section-header'>✍️ Single Feedback Predictor</div>", unsafe_allow_html=True)

    col_input, col_result = st.columns([1.2, 1])

    with col_input:
        st.markdown("<div class='predict-box'>", unsafe_allow_html=True)
        text_input = st.text_area("Enter faculty feedback below:", height=140,
            placeholder="e.g. The professor explains concepts very clearly and is always available for help...")

        sample_feedbacks = [
            "The professor explains concepts very clearly and is always helpful",
            "Very rude to students and never responds to emails",
            "Teaching is okay, nothing special",
            "Highly inspiring mentor who motivates students to excel",
            "Grading is very unfair and feedback on assignments is never provided",
        ]
        st.caption("Or try a sample:")
        sample = st.selectbox("", ["— pick a sample —"] + sample_feedbacks, label_visibility="collapsed")
        if sample != "— pick a sample —":
            text_input = sample

        predict_btn = st.button("🔍 Analyse Sentiment", use_container_width=True, type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_result:
        if predict_btn and text_input.strip():
            # Use a tiny built-in training set so text mode works without CSV
            mini_data = {
                'feedback_text': [
                    "explains clearly helpful available","excellent teaching motivating inspiring",
                    "good communication supportive encouraging","well prepared punctual professional",
                    "boring rude dismissive unhelpful","worst teaching late cancels classes",
                    "unfair grading poor feedback biased","never responds ignores students",
                    "average okay decent moderate satisfactory","nothing special ordinary standard",
                ],
                'sentiment': ['positive','positive','positive','positive',
                              'negative','negative','negative','negative',
                              'neutral','neutral']
            }
            mini_df = pd.DataFrame(mini_data)
            mini_df['cleaned'] = mini_df['feedback_text'].apply(clean_text)
            vect = TfidfVectorizer(max_features=200)
            Xm = vect.fit_transform(mini_df['cleaned'])
            mdl = MultinomialNB()
            mdl.fit(Xm, mini_df['sentiment'])
            pred, proba = predict_single(text_input, vect, mdl)

            emoji = {'positive':'😊','negative':'😡','neutral':'😐'}
            badge_cls = {'positive':'pos','negative':'neg','neutral':'neu'}
            colors_map = {'positive':'#10b981','negative':'#ef4444','neutral':'#f59e0b'}

            st.markdown("<div class='predict-box'>", unsafe_allow_html=True)
            st.markdown("**Result:**")
            st.markdown(f"<span class='sentiment-badge-{badge_cls[pred]}'>{emoji[pred]} {pred.upper()}</span>", unsafe_allow_html=True)
            st.markdown(f"<br><small style='color:#6b7280'>Input: <i>{text_input[:80]}{'...' if len(text_input)>80 else ''}</i></small>", unsafe_allow_html=True)

            st.markdown("<br>**Confidence Scores:**", unsafe_allow_html=True)
            fig_conf = go.Figure(go.Bar(
                x=list(proba.values()), y=list(proba.keys()),
                orientation='h',
                marker_color=[colors_map.get(k,'#ccc') for k in proba.keys()],
                text=[f"{v*100:.1f}%" for v in proba.values()],
                textposition='outside'
            ))
            fig_conf.update_layout(height=180, margin=dict(l=10,r=40,t=10,b=10),
                                   xaxis=dict(range=[0,1.15], showticklabels=False),
                                   plot_bgcolor='white', paper_bgcolor='white')
            st.plotly_chart(fig_conf, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        elif predict_btn:
            st.warning("Please enter some feedback text first.")

    st.info("💡 **Tip:** Upload a CSV dataset using '📂 Upload CSV Dataset' in the sidebar for full faculty analysis with charts and reports.")

# ══════════════════════════════════════════════════════════════════════════════
# MODE 2 — CSV UPLOAD
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown("<div class='section-header'>📂 Upload Faculty Feedback Dataset</div>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload your CSV file", type=["csv"],
        help="Must contain: feedback_text, sentiment, faculty_name (and optionally: feedback_category, rating, department)")

    if uploaded:
        df = pd.read_csv(uploaded)

        # ── Column validation & mapping ────────────────────────────────────
        df.columns = [c.strip().lower().replace(' ','_') for c in df.columns]

        required = {'feedback_text', 'sentiment', 'faculty_name'}
        missing  = required - set(df.columns)
        if missing:
            st.error(f"❌ Missing required columns: {missing}. Your CSV has: {list(df.columns)}")
            st.stop()

        # Optional columns fallback
        if 'feedback_category' not in df.columns:
            df['feedback_category'] = 'general'
        if 'rating' not in df.columns:
            df['rating'] = df['sentiment'].map({'positive':4.5,'neutral':3.0,'negative':1.5})
        if 'department' not in df.columns:
            df['department'] = 'N/A'

        df['sentiment'] = df['sentiment'].str.lower().str.strip()
        df = df[df['sentiment'].isin(['positive','negative','neutral'])].reset_index(drop=True)
        df['cleaned'] = df['feedback_text'].apply(clean_text)

        # ── Train model ────────────────────────────────────────────────────
        with st.spinner("🤖 Training ML model on your dataset..."):
            vectorizer, model, acc, report, cm = train_model(df)
            df['predicted_sentiment'] = model.predict(vectorizer.transform(df['cleaned']))

        st.success(f"✅ Model trained! Accuracy: **{acc}%** | Dataset: **{len(df)} rows** | Faculty: **{df['faculty_name'].nunique()}**")

        # ══════════════════════════════════════════════════════════════════
        # TABS
        # ══════════════════════════════════════════════════════════════════
        tab1, tab2, tab3 = st.tabs([
            "📊 Dataset Overview",
            "👨‍🏫 Faculty Analysis",
            "🤖 Model Performance",
        ])

        # ──────────────────────────────────────────────────────────────────
        # TAB 1 — DATASET OVERVIEW
        # ──────────────────────────────────────────────────────────────────
        with tab1:
            st.markdown("<div class='section-header'>📊 Dataset Overview</div>", unsafe_allow_html=True)

            # Top metrics
            pos_c = (df['sentiment']=='positive').sum()
            neg_c = (df['sentiment']=='negative').sum()
            neu_c = (df['sentiment']=='neutral').sum()

            c1,c2,c3,c4 = st.columns(4)
            with c1:
                st.markdown(f"<div class='metric-card pos-card'><div class='val'>{pos_c}</div><div class='lbl'>😊 Positive</div></div>", unsafe_allow_html=True)
            with c2:
                st.markdown(f"<div class='metric-card neg-card'><div class='val'>{neg_c}</div><div class='lbl'>😡 Negative</div></div>", unsafe_allow_html=True)
            with c3:
                st.markdown(f"<div class='metric-card neu-card'><div class='val'>{neu_c}</div><div class='lbl'>😐 Neutral</div></div>", unsafe_allow_html=True)
            with c4:
                st.markdown(f"<div class='metric-card acc-card'><div class='val'>{acc}%</div><div class='lbl'>🎯 Model Accuracy</div></div>", unsafe_allow_html=True)

            st.markdown("---")
            col_chart1, col_chart2 = st.columns(2)

            with col_chart1:
                st.markdown("**Overall Sentiment Distribution**")
                sent_counts = df['sentiment'].value_counts().reset_index()
                sent_counts.columns = ['sentiment','count']
                fig_pie = px.pie(sent_counts, names='sentiment', values='count',
                    color='sentiment',
                    color_discrete_map={'positive':'#10b981','negative':'#ef4444','neutral':'#f59e0b'},
                    hole=0.42)
                fig_pie.update_traces(textposition='outside', textinfo='label+percent')
                fig_pie.update_layout(height=320, margin=dict(l=10,r=10,t=10,b=10), showlegend=False)
                st.plotly_chart(fig_pie, use_container_width=True)

            with col_chart2:
                st.markdown("**Sentiment by Category**")
                cross = pd.crosstab(df['feedback_category'], df['sentiment'])
                for col in ['positive','neutral','negative']:
                    if col not in cross.columns: cross[col] = 0
                cross = cross[['positive','neutral','negative']].reset_index()
                cross_melt = cross.melt(id_vars='feedback_category', var_name='sentiment', value_name='count')
                fig_cat = px.bar(cross_melt, x='feedback_category', y='count', color='sentiment',
                    barmode='group',
                    color_discrete_map={'positive':'#10b981','negative':'#ef4444','neutral':'#f59e0b'})
                fig_cat.update_layout(height=320, margin=dict(l=10,r=10,t=10,b=10),
                    xaxis_tickangle=-30, legend_title="Sentiment")
                st.plotly_chart(fig_cat, use_container_width=True)

            # Formatted data table
            st.markdown("**📋 Dataset Preview** (color-coded by sentiment)")
            display_cols = ['faculty_name','department','feedback_category','feedback_text','sentiment','rating']
            display_cols = [c for c in display_cols if c in df.columns]
            show_df = df[display_cols].head(50).copy()

            def color_sentiment_row(row):
                if row['sentiment'] == 'positive': color = '#d1fae5'
                elif row['sentiment'] == 'negative': color = '#fee2e2'
                else: color = '#fef3c7'
                return [f'background-color: {color}'] * len(row)

            styled = show_df.style.apply(color_sentiment_row, axis=1)
            st.dataframe(styled, use_container_width=True, height=380)

        # ──────────────────────────────────────────────────────────────────
        # TAB 2 — FACULTY ANALYSIS
        # ──────────────────────────────────────────────────────────────────
        with tab2:
            st.markdown("<div class='section-header'>👨‍🏫 Faculty-wise Analysis & Report</div>", unsafe_allow_html=True)

            faculty_list = sorted(df['faculty_name'].unique())
            selected_faculty = st.selectbox("🔎 Select Faculty Member:", faculty_list)

            fdf = df[df['faculty_name'] == selected_faculty].reset_index(drop=True)

            # Faculty header info
            dept = fdf['department'].iloc[0] if 'department' in fdf.columns else "N/A"
            avg_rating = round(fdf['rating'].mean(), 2) if 'rating' in fdf.columns else "N/A"
            total_fb   = len(fdf)
            pos_pct    = round((fdf['sentiment']=='positive').sum() / total_fb * 100, 1)

            st.markdown(f"""
            <div style='background:white;border-radius:12px;padding:1.2rem 1.5rem;
                        box-shadow:0 2px 12px rgba(0,0,0,0.07);margin-bottom:1rem;
                        border-left:5px solid #2E74B5;'>
                <span style='font-size:1.4rem;font-weight:700;color:#1e3a5f;'>{selected_faculty}</span>
                &nbsp;&nbsp;<span style='color:#6b7280;font-size:0.95rem;'>{dept}</span><br>
                <span style='font-size:0.9rem;color:#6b7280;'>
                  📋 {total_fb} feedbacks &nbsp;|&nbsp;
                  ⭐ Avg Rating: {avg_rating} &nbsp;|&nbsp;
                  😊 {pos_pct}% Positive
                </span>
            </div>
            """, unsafe_allow_html=True)

            # Metric cards
            fp = (fdf['sentiment']=='positive').sum()
            fn = (fdf['sentiment']=='negative').sum()
            fne= (fdf['sentiment']=='neutral').sum()

            mc1,mc2,mc3,mc4 = st.columns(4)
            with mc1: st.markdown(f"<div class='metric-card pos-card'><div class='val'>{fp}</div><div class='lbl'>😊 Positive</div></div>", unsafe_allow_html=True)
            with mc2: st.markdown(f"<div class='metric-card neg-card'><div class='val'>{fn}</div><div class='lbl'>😡 Negative</div></div>", unsafe_allow_html=True)
            with mc3: st.markdown(f"<div class='metric-card neu-card'><div class='val'>{fne}</div><div class='lbl'>😐 Neutral</div></div>", unsafe_allow_html=True)
            with mc4: st.markdown(f"<div class='metric-card acc-card'><div class='val'>{avg_rating}⭐</div><div class='lbl'>Avg Rating</div></div>", unsafe_allow_html=True)

            st.markdown("---")

            # ── Charts ────────────────────────────────────────────────────
            ch1, ch2, ch3 = st.columns(3)

            with ch1:
                st.markdown("**Sentiment Breakdown**")
                sent_data = fdf['sentiment'].value_counts().reset_index()
                sent_data.columns = ['sentiment','count']
                fig1 = px.pie(sent_data, names='sentiment', values='count', hole=0.45,
                    color='sentiment',
                    color_discrete_map={'positive':'#10b981','negative':'#ef4444','neutral':'#f59e0b'})
                fig1.update_traces(textinfo='label+percent', textposition='outside')
                fig1.update_layout(height=290, margin=dict(l=5,r=5,t=5,b=5), showlegend=False)
                st.plotly_chart(fig1, use_container_width=True)

            with ch2:
                st.markdown("**Sentiment by Category**")
                f_cross = pd.crosstab(fdf['feedback_category'], fdf['sentiment'])
                for col in ['positive','neutral','negative']:
                    if col not in f_cross.columns: f_cross[col] = 0
                f_cross = f_cross[['positive','neutral','negative']].reset_index()
                f_melt  = f_cross.melt(id_vars='feedback_category', var_name='sentiment', value_name='count')
                fig2 = px.bar(f_melt, x='feedback_category', y='count', color='sentiment',
                    barmode='group',
                    color_discrete_map={'positive':'#10b981','negative':'#ef4444','neutral':'#f59e0b'})
                fig2.update_layout(height=290, margin=dict(l=5,r=5,t=5,b=10),
                    xaxis_tickangle=-30, showlegend=False)
                st.plotly_chart(fig2, use_container_width=True)

            with ch3:
                st.markdown("**Strength Score by Category**")
                f_cross2 = pd.crosstab(fdf['feedback_category'], fdf['sentiment'])
                for c in ['positive','neutral','negative']:
                    if c not in f_cross2.columns: f_cross2[c] = 0
                f_cross2['score'] = ((f_cross2.get('positive',0) - f_cross2.get('negative',0))
                                    / f_cross2.sum(axis=1))
                f_cross2 = f_cross2.sort_values('score')
                bar_colors = ['#ef4444' if s<0 else '#10b981' for s in f_cross2['score']]
                fig3 = go.Figure(go.Bar(
                    x=f_cross2['score'], y=f_cross2.index,
                    orientation='h', marker_color=bar_colors,
                    text=[f"{v:+.2f}" for v in f_cross2['score']],
                    textposition='outside'
                ))
                fig3.add_vline(x=0, line_dash="dash", line_color="grey")
                fig3.update_layout(height=290, margin=dict(l=5,r=50,t=5,b=5),
                    xaxis=dict(range=[-1.3,1.3]), plot_bgcolor='white', paper_bgcolor='white')
                st.plotly_chart(fig3, use_container_width=True)

            # ── Faculty Data Table ─────────────────────────────────────────
            with st.expander(f"📋 View All Feedback for {selected_faculty} ({total_fb} entries)"):
                show_cols = ['feedback_category','feedback_text','sentiment','rating']
                show_cols = [c for c in show_cols if c in fdf.columns]
                fshow = fdf[show_cols].copy()
                fshow_styled = fshow.style.apply(color_sentiment_row, axis=1)
                st.dataframe(fshow_styled, use_container_width=True, height=300)

            # ── Report ────────────────────────────────────────────────────
            st.markdown("<div class='section-header'>📋 Faculty Performance Report</div>", unsafe_allow_html=True)

            strengths, weaknesses = faculty_report(fdf)

            rep1, rep2, rep3 = st.columns(3)

            with rep1:
                st.markdown(f"""
                <div class='report-box'>
                  <div style='font-size:1.1rem;font-weight:700;color:#065f46;margin-bottom:0.7rem;'>✅ Strengths</div>
                """, unsafe_allow_html=True)
                if len(strengths):
                    for cat, cnt in strengths.items():
                        st.markdown(f"<div class='strength-item'>🟢 <b>{cat.title()}</b> — {cnt} positive reviews</div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='strength-item'>No strong positives found.</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with rep2:
                st.markdown(f"""
                <div class='report-box'>
                  <div style='font-size:1.1rem;font-weight:700;color:#991b1b;margin-bottom:0.7rem;'>❌ Weaknesses</div>
                """, unsafe_allow_html=True)
                if len(weaknesses):
                    for cat, cnt in weaknesses.items():
                        st.markdown(f"<div class='weakness-item'>🔴 <b>{cat.title()}</b> — {cnt} negative reviews</div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='weakness-item'>No major weaknesses found.</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with rep3:
                st.markdown(f"""
                <div class='report-box'>
                  <div style='font-size:1.1rem;font-weight:700;color:#1e40af;margin-bottom:0.7rem;'>💡 Improvements</div>
                """, unsafe_allow_html=True)
                shown = set()
                for cat in list(weaknesses.index) + list(strengths.index):
                    if cat in IMPROVEMENTS and cat not in shown:
                        st.markdown(f"<div class='improve-item'>{IMPROVEMENTS[cat]}</div>", unsafe_allow_html=True)
                        shown.add(cat)
                if not shown:
                    st.markdown("<div class='improve-item'>💡 Keep up the good work!</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            # Overall score bar
            st.markdown("---")
            overall_score = round((fp / total_fb) * 5, 2)
            stars = "⭐" * int(round(overall_score))
            col_score, col_note = st.columns([1,2])
            with col_score:
                st.markdown(f"""
                <div style='text-align:center;background:white;border-radius:12px;
                            padding:1.2rem;box-shadow:0 2px 12px rgba(0,0,0,0.07);'>
                  <div style='font-size:2.6rem;font-weight:800;color:#1e3a5f;'>{overall_score}/5</div>
                  <div style='font-size:1.3rem;'>{stars}</div>
                  <div style='font-size:0.82rem;color:#6b7280;margin-top:0.3rem;'>Overall Performance Score</div>
                </div>
                """, unsafe_allow_html=True)
            with col_note:
                if overall_score >= 4.0:
                    note, color = "🏆 Excellent performer! Student feedback is overwhelmingly positive.", "#065f46"
                    bg = "#d1fae5"
                elif overall_score >= 3.0:
                    note, color = "📈 Good performer with room for improvement in some areas.", "#92400e"
                    bg = "#fef3c7"
                else:
                    note, color = "⚠️ Needs attention. Several areas require significant improvement.", "#991b1b"
                    bg = "#fee2e2"
                st.markdown(f"""
                <div style='background:{bg};border-radius:12px;padding:1.4rem;
                            color:{color};font-size:1.05rem;font-weight:500;height:100%;
                            display:flex;align-items:center;'>
                  {note}
                </div>""", unsafe_allow_html=True)

        # ──────────────────────────────────────────────────────────────────
        # TAB 3 — MODEL PERFORMANCE
        # ──────────────────────────────────────────────────────────────────
        with tab3:
            st.markdown("<div class='section-header'>🤖 Model Performance (Jupyter Notebook Steps)</div>", unsafe_allow_html=True)

            # Accuracy cards
            a1,a2,a3,a4 = st.columns(4)
            with a1: st.markdown(f"<div class='metric-card acc-card'><div class='val'>{acc}%</div><div class='lbl'>Overall Accuracy</div></div>", unsafe_allow_html=True)
            with a2: st.markdown(f"<div class='metric-card pos-card'><div class='val'>{round(report.get('positive',{}).get('f1-score',0)*100,1)}%</div><div class='lbl'>Positive F1-Score</div></div>", unsafe_allow_html=True)
            with a3: st.markdown(f"<div class='metric-card neg-card'><div class='val'>{round(report.get('negative',{}).get('f1-score',0)*100,1)}%</div><div class='lbl'>Negative F1-Score</div></div>", unsafe_allow_html=True)
            with a4: st.markdown(f"<div class='metric-card neu-card'><div class='val'>{round(report.get('neutral',{}).get('f1-score',0)*100,1)}%</div><div class='lbl'>Neutral F1-Score</div></div>", unsafe_allow_html=True)

            st.markdown("---")
            cm_col, rep_col = st.columns([1,1])

            with cm_col:
                st.markdown("**Confusion Matrix (Step 8)**")
                fig_cm, ax_cm = plt.subplots(figsize=(5,4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['positive','neutral','negative'],
                    yticklabels=['positive','neutral','negative'], ax=ax_cm)
                ax_cm.set_xlabel("Predicted"); ax_cm.set_ylabel("Actual")
                ax_cm.set_title("Confusion Matrix")
                plt.tight_layout()
                st.pyplot(fig_cm)

            with rep_col:
                st.markdown("**Classification Report (Step 7)**")
                report_df = pd.DataFrame(report).transpose().round(3)
                report_df = report_df[report_df.index.isin(['positive','neutral','negative','accuracy','macro avg','weighted avg'])]
                st.dataframe(report_df.style.background_gradient(cmap='Blues', subset=['precision','recall','f1-score']),
                    use_container_width=True, height=260)

            # Notebook code steps
            st.markdown("---")
            st.markdown("<div class='section-header'>📓 Notebook Steps Reference</div>", unsafe_allow_html=True)

            steps = [
                ("Step 1: Import Libraries", """import pandas as pd
import string
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

print("Libraries imported successfully!")"""),
                ("Step 2: Load Dataset", """df = pd.read_csv("faculty_feedback_dataset.csv")
print("Shape:", df.shape)
df.head()"""),
                ("Step 3: Basic Info", """print("Sentiment Counts:")
print(df['sentiment'].value_counts())
print("\\nCategory Counts:")
print(df['feedback_category'].value_counts())"""),
                ("Step 4: Clean Text", """def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

df['cleaned'] = df['feedback_text'].apply(clean_text)
print("Before:", df['feedback_text'][0])
print("After :", df['cleaned'][0])"""),
                ("Step 5: TF-IDF + Train/Test Split", """vectorizer = TfidfVectorizer(max_features=500)
X = vectorizer.fit_transform(df['cleaned'])
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train size:", X_train.shape[0])
print("Test size :", X_test.shape[0])"""),
                ("Step 6: Train Model", """model = MultinomialNB()
model.fit(X_train, y_train)
print("Model trained!")"""),
                ("Step 7: Evaluate Model", """y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print()
print(classification_report(y_test, y_pred))"""),
                ("Step 8: Confusion Matrix", """cm = confusion_matrix(y_test, y_pred, labels=['positive', 'neutral', 'negative'])
disp = ConfusionMatrixDisplay(cm, display_labels=['positive', 'neutral', 'negative'])
disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.show()"""),
                ("Step 9: Predict New Feedback", """def predict(text):
    cleaned = clean_text(text)
    vector  = vectorizer.transform([cleaned])
    result  = model.predict(vector)[0]
    emoji   = {'positive': '😊', 'negative': '😡', 'neutral': '😐'}
    print(f"Feedback  : {text}")
    print(f"Sentiment : {result.upper()} {emoji[result]}")
    print()

predict("The professor explains very clearly and is always helpful")
predict("Very rude to students and never responds to emails")
predict("Teaching is okay, nothing special")"""),
                ("Step 10: Sentiment Distribution Chart", """colors = ['#2ecc71', '#e74c3c', '#f39c12']
df['sentiment'].value_counts().plot(kind='bar', color=colors, edgecolor='white')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()"""),
                ("Step 11: Sentiment by Category Chart", """cross = pd.crosstab(df['feedback_category'], df['sentiment'])
cross.plot(kind='bar', color=['#e74c3c', '#f39c12', '#2ecc71'], figsize=(10, 5))
plt.title("Sentiment by Feedback Category")
plt.xlabel("Category")
plt.ylabel("Count")
plt.xticks(rotation=30, ha='right')
plt.legend(title='Sentiment')
plt.tight_layout()
plt.show()"""),
                ("Step 12: Strengths & Weaknesses Report", """print("=" * 50)
print("   FACULTY FEEDBACK REPORT")
print("=" * 50)

print("\\n✅ TOP STRENGTHS:")
strengths = df[df['sentiment'] == 'positive']['feedback_category'].value_counts().head(3)
for cat, count in strengths.items():
    print(f"   {cat.upper()} - {count} positive feedbacks")

print("\\n❌ TOP WEAKNESSES:")
weaknesses = df[df['sentiment'] == 'negative']['feedback_category'].value_counts().head(3)
for cat, count in weaknesses.items():
    print(f"   {cat.upper()} - {count} negative feedbacks")

print("\\n" + "=" * 50)"""),
            ]

            for title, code in steps:
                with st.expander(f"📌 {title}"):
                    st.code(code, language='python')

    else:
        # ── Upload placeholder ─────────────────────────────────────────────
        st.markdown("""
        <div style='background:white;border-radius:14px;padding:3rem;text-align:center;
                    box-shadow:0 2px 16px rgba(0,0,0,0.07);border:2px dashed #2E74B5;'>
          <div style='font-size:3rem;'>📂</div>
          <div style='font-size:1.2rem;font-weight:600;color:#1e3a5f;margin:0.5rem 0;'>Upload your CSV dataset</div>
          <div style='color:#6b7280;font-size:0.95rem;'>Required columns: <code>faculty_name</code>, <code>feedback_text</code>, <code>sentiment</code></div>
          <div style='color:#6b7280;font-size:0.9rem;margin-top:0.5rem;'>Optional: <code>feedback_category</code>, <code>rating</code>, <code>department</code></div>
          <br>
          <div style='color:#2E74B5;font-size:0.9rem;'>Use the <b>faculty_feedback_dataset.csv</b> generated earlier for best results</div>
        </div>
        """, unsafe_allow_html=True)