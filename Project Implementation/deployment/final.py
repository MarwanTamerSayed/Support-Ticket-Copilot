import sys
import os
import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from huggingface_hub import hf_hub_download


RAG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "RAG"))
sys.path.append(RAG_DIR)
os.chdir(RAG_DIR)

from response import get_response
from LLM import get_llm


def get_agentic_answer(question, llm):
    try:
        return get_response(question, llm)
    except Exception as e:
        return f"⚠️ Could not generate a response: {e}"


def normalize_label(label):
    return str(label).strip().lower().replace("_", " ").replace("-", " ")


def is_general_inquiry(label):
    return normalize_label(label) == "general inquiry"


NO_MATCH_RESOLUTION_MSG = (
    "No relevant past resolution was found for this ticket. "
    "It doesn't match any known issue pattern in the knowledge base — "
    "please review manually or escalate to a human agent."
)


# -------------------------------
# LOAD MODELS (cached once)
# -------------------------------
@st.cache_resource
def load_classifier_components():
    repo_id = "mohamedelkady0/support-ticket-classifier"
    tokenizer = DistilBertTokenizer.from_pretrained(repo_id)
    model = DistilBertForSequenceClassification.from_pretrained(repo_id)
    classes_file_path = hf_hub_download(repo_id=repo_id, filename="label_classes.npy")
    classes = np.load(classes_file_path, allow_pickle=True)
    return tokenizer, model, classes


@st.cache_resource
def load_llm():
    return get_llm()


# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Agent Copilot",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------
# GLOBAL STYLES
# -------------------------------
st.markdown("""
<style>
  /* ── Reset & base ── */
  * { box-sizing: border-box; }

  html, body, [class*="css"] {
    font-size: 17px;
  }

  .stApp {
    background: radial-gradient(circle at 15% 0%, #10132a 0%, #0b0d14 45%, #0a0b12 100%);
  }

  /* ── Hide default streamlit chrome ── */
  #MainMenu, footer, header { visibility: hidden; }

  /* ── Top bar replacement ── */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1rem 1.75rem;
    background: linear-gradient(180deg, #12152a 0%, #0e1120 100%);
    border-bottom: 0.5px solid #232849;
    margin: -1rem -1rem 1.75rem -1rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.25);
  }
  .topbar-brand { display: flex; align-items: center; gap: 12px; }
  .topbar-icon {
    width: 40px; height: 40px;
    border-radius: 11px;
    background: linear-gradient(135deg, #6366f1, #4338ca);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.25rem; color: #fff;
    box-shadow: 0 4px 14px rgba(79,70,229,0.35);
  }
  .topbar-name { font-size: 1.15rem; font-weight: 600; color: #eef0fb; margin: 0; letter-spacing: 0.01em; }
  .topbar-sub  { font-size: 0.85rem; color: #6b7099; margin: 2px 0 0; }
  .status-pill {
    display: inline-flex; align-items: center; gap: 7px;
    background: rgba(34,197,94,0.1);
    border: 0.5px solid rgba(34,197,94,0.25);
    color: #4ade80;
    padding: 0.32rem 0.85rem;
    border-radius: 999px;
    font-size: 0.82rem; font-weight: 500;
  }
  .status-dot { width: 7px; height: 7px; border-radius: 50%; background: #4ade80; box-shadow: 0 0 8px #4ade80; }

  /* ── Hero card ── */
  .hero-card {
    background: linear-gradient(135deg, #12152b 0%, #14172e 100%);
    border: 0.5px solid #232849;
    border-radius: 20px;
    padding: 1.9rem 2.1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 30px rgba(0,0,0,0.22);
  }
  .hero-tag {
    display: inline-flex; align-items: center; gap: 7px;
    background: rgba(99,102,241,0.12);
    border: 0.5px solid rgba(99,102,241,0.28);
    color: #a5b0fb;
    padding: 0.25rem 0.85rem;
    border-radius: 999px;
    font-size: 0.78rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.06em;
    margin-bottom: 0.6rem;
  }
  .hero-title {
    font-size: 1.7rem; font-weight: 600;
    color: #f1f2fc; margin: 0 0 0.4rem;
    letter-spacing: -0.01em;
  }
  .hero-sub {
    font-size: 0.98rem; color: #5c6389;
    line-height: 1.65; margin: 0; max-width: 540px;
  }
  .stat-cluster { display: flex; gap: 1rem; }
  .stat-chip {
    background: #0c0e1c;
    border: 0.5px solid #232849;
    border-radius: 14px;
    padding: 0.75rem 1.3rem;
    text-align: center;
    min-width: 84px;
  }
  .stat-chip .val { font-size: 1.4rem; font-weight: 700; color: #b3bdfd; }
  .stat-chip .lbl { font-size: 0.7rem; color: #4a5080; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 3px; }

  /* ── Ticket input area ── */
  .ticket-wrap {
    background: #111425;
    border: 0.5px solid #232849;
    border-radius: 20px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 6px 24px rgba(0,0,0,0.18);
  }
  .section-label {
    font-size: 0.8rem; font-weight: 600;
    color: #4a5080;
    text-transform: uppercase; letter-spacing: 0.08em;
    margin-bottom: 0.65rem;
  }

  /* ── Main section cards ── */
  .result-card {
    background: #111425;
    border: 0.5px solid #232849;
    border-radius: 20px;
    padding: 1.5rem 1.6rem;
    height: 100%;
    box-shadow: 0 6px 22px rgba(0,0,0,0.18);
    transition: border-color 0.2s ease;
  }
  .result-card:hover {
    border-color: #30366a;
  }
  .card-head {
    display: flex; align-items: center; gap: 10px;
    padding-bottom: 0.9rem;
    border-bottom: 0.5px solid #1e2138;
    margin-bottom: 1.1rem;
  }
  .card-icon {
    width: 34px; height: 34px; border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-size: 17px;
  }
  .icon-purple { background: rgba(99,102,241,0.14); color: #9aa3fb; }
  .icon-teal   { background: rgba(29,158,117,0.14); color: #3fe0ab; }
  .icon-red    { background: rgba(239,68,68,0.12);  color: #fb8a8a; }
  .icon-amber  { background: rgba(234,179,8,0.13);  color: #fcd34d; }
  .card-head-title { font-size: 0.95rem; font-weight: 600; color: #838ab5; }

  /* ── Prediction block ── */
  .pred-issue { font-size: 1.25rem; font-weight: 600; color: #ecedfc; margin: 0 0 10px; }
  .conf-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 0.28rem 0.8rem;
    border-radius: 999px;
    font-size: 0.83rem; font-weight: 600;
  }
  .conf-high { background: rgba(34,197,94,0.1);  color: #4ade80; border: 0.5px solid rgba(34,197,94,0.25); }
  .conf-med  { background: rgba(234,179,8,0.1);   color: #facc15; border: 0.5px solid rgba(234,179,8,0.25); }
  .conf-low  { background: rgba(239,68,68,0.1);   color: #f87171; border: 0.5px solid rgba(239,68,68,0.25); }

  .prog-bg { background: #0d0f1c; border-radius: 999px; height: 7px; overflow: hidden; margin-top: 12px; }
  .prog-fill-high { height: 100%; border-radius: 999px; background: linear-gradient(90deg,#22c55e,#4ade80); }
  .prog-fill-med  { height: 100%; border-radius: 999px; background: linear-gradient(90deg,#eab308,#facc15); }
  .prog-fill-low  { height: 100%; border-radius: 999px; background: linear-gradient(90deg,#ef4444,#f87171); }

  .alts-header {
    font-size: 0.76rem; color: #3d4270;
    text-transform: uppercase; letter-spacing: 0.07em;
    margin: 1.1rem 0 0.5rem;
    font-weight: 600;
  }
  .alt-row {
    display: flex; align-items: center;
    padding: 0.45rem 0;
    border-bottom: 0.5px solid #171a30;
    gap: 10px;
  }
  .alt-row:last-child { border-bottom: none; }
  .alt-name { font-size: 0.9rem; color: #5c6389; flex: 1; }
  .alt-bar-bg { width: 70px; background: #0d0f1c; border-radius: 999px; height: 4px; overflow: hidden; }
  .alt-bar-fill { height: 100%; border-radius: 999px; background: #6366f1; opacity: 0.55; }
  .alt-pct { font-size: 0.85rem; color: #3d4270; min-width: 40px; text-align: right; }

  /* ── Resolution box ── */
  .res-body {
    border-left: 3px solid #6366f1;
    padding-left: 1.1rem;
    display: flex; flex-direction: column; gap: 0.9rem;
  }
  .res-block-title {
    font-size: 0.8rem; font-weight: 600;
    color: #9aa3fb;
    text-transform: uppercase; letter-spacing: 0.05em;
    margin-bottom: 0.3rem;
  }
  .res-block-body { font-size: 0.95rem; color: #ecedfc; line-height: 1.75; white-space: pre-wrap; }
  .esc-badge {
    display: inline-flex; align-items: center; gap: 6px;
    margin-top: 0.6rem;
    background: rgba(34,197,94,0.08);
    border: 0.5px solid rgba(34,197,94,0.25);
    color: #4ade80;
    padding: 0.28rem 0.8rem;
    border-radius: 999px;
    font-size: 0.83rem;
  }

  /* ── No-match / unrelated box ── */
  .no-match-wrap {
    border-left: 3px solid rgba(239,68,68,0.5);
    padding-left: 1.1rem;
  }
  .no-match-title { font-size: 1.05rem; font-weight: 600; color: #fb8a8a; margin-bottom: 0.4rem; }
  .no-match-body  { font-size: 0.93rem; color: #8a7080; line-height: 1.7; }

  /* ── Unrelated / general inquiry box (distinct amber styling) ── */
  .unrelated-wrap {
    border-left: 3px solid rgba(234,179,8,0.55);
    padding-left: 1.1rem;
  }
  .unrelated-title { font-size: 1.05rem; font-weight: 600; color: #fcd34d; margin-bottom: 0.4rem; }
  .unrelated-body  { font-size: 0.93rem; color: #8a8060; line-height: 1.7; }

  /* ── Step stepper ── */
  .step-row { display: flex; gap: 10px; align-items: flex-start; margin-bottom: 8px; }
  .step-num {
    min-width: 20px; height: 20px;
    border-radius: 50%;
    background: rgba(99,102,241,0.18);
    color: #9aa3fb;
    font-size: 0.7rem; font-weight: 600;
    display: flex; align-items: center; justify-content: center;
    margin-top: 2px; flex-shrink: 0;
  }
  .step-text { font-size: 0.9rem; color: #5c6389; line-height: 1.6; }

  /* ── Streamlit widget overrides ── */
  div.stButton > button {
    background: linear-gradient(135deg, #6366f1, #4f46e5) !important;
    color: #f2f2ff !important;
    border: none !important;
    border-radius: 11px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 1.3rem !important;
    box-shadow: 0 4px 16px rgba(79,70,229,0.3) !important;
    transition: all 0.15s ease !important;
  }
  div.stButton > button:hover {
    opacity: 0.92 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(79,70,229,0.4) !important;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #0e1120 !important;
    border-right: 0.5px solid #232849 !important;
  }
  section[data-testid="stSidebar"] .stMarkdown p,
  section[data-testid="stSidebar"] .stMarkdown li {
    color: #5c6389 !important;
    font-size: 0.93rem !important;
    line-height: 1.8 !important;
  }
  section[data-testid="stSidebar"] h1,
  section[data-testid="stSidebar"] h2,
  section[data-testid="stSidebar"] h3 {
    color: #838ab5 !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
  }
  section[data-testid="stSidebar"] [data-testid="stToggle"] label {
    color: #6b7099 !important;
    font-size: 0.92rem !important;
  }

  /* Text area */
  .stTextArea textarea {
    background: #0b0d14 !important;
    border: 0.5px solid #2c3050 !important;
    border-radius: 12px !important;
    color: #b3bad8 !important;
    font-size: 0.98rem !important;
    line-height: 1.7 !important;
    padding: 0.9rem !important;
  }
  .stTextArea textarea:focus {
    border-color: rgba(99,102,241,0.5) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.12) !important;
  }
  .stTextArea label { color: #4a5080 !important; font-size: 0.85rem !important; }

  /* st.success / warning / info banners */
  .stAlert {
    border-radius: 12px !important;
    border: 0.5px solid !important;
    font-size: 0.93rem !important;
    padding: 0.9rem 1.1rem !important;
  }

  /* st.subheader / section headings */
  .stMarkdown h2, h2 {
    color: #4a5080 !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
    margin-bottom: 0.6rem !important;
  }

  /* Expander */
  .streamlit-expanderHeader {
    background: #0e1020 !important;
    border: 0.5px solid #232849 !important;
    border-radius: 11px !important;
    color: #5c6389 !important;
    font-size: 0.9rem !important;
  }
  .streamlit-expanderContent {
    background: #0b0d14 !important;
    border: 0.5px solid #232849 !important;
    border-radius: 0 0 11px 11px !important;
  }

  /* Bar chart */
  .stBarChart { border-radius: 12px; overflow: hidden; }

  /* Caption */
  .stCaption { color: #3d4270 !important; font-size: 0.82rem !important; }

  /* Divider */
  hr { border-color: #232849 !important; }

  /* Spinner */
  .stSpinner > div { color: #9aa3fb !important; font-size: 0.95rem !important; }
</style>
""", unsafe_allow_html=True)


# -------------------------------
# TOP BAR
# -------------------------------
st.markdown("""
<div class="topbar">
  <div class="topbar-brand">
    <div class="topbar-icon">🎯</div>
    <div>
      <p class="topbar-name">Support Agent Copilot</p>
      <p class="topbar-sub">AI-assisted ticket triage</p>
    </div>
  </div>
  <span class="status-pill">
    <span class="status-dot"></span> Systems online
  </span>
</div>
""", unsafe_allow_html=True)


# -------------------------------
# SIDEBAR
# -------------------------------
with st.sidebar:
    st.header("Agent Tools")
    show_debug = st.toggle("Show debug info", value=True)
    st.divider()
    st.header("How it works")
    st.markdown(
        "1. RAG searches past resolved tickets\n"
        "2. No match → pipeline stops, no guess\n"
        "3. Match → classify + draft resolution\n"
        "4. General inquiry → flagged as unrelated\n"
    )
    st.divider()
    st.caption("Built for triage speed, not agent replacement. Always review before sending.")


# -------------------------------
# LOAD MODELS
# -------------------------------
with st.spinner("Loading AI systems..."):
    tokenizer, model, classes = load_classifier_components()
    llm = load_llm()


# -------------------------------
# HERO CARD
# -------------------------------
st.markdown("""
<div class="hero-card">
  <div>
    <span class="hero-tag">⚡ AI triage</span>
    <p class="hero-title">Analyze incoming tickets</p>
    <p class="hero-sub">Paste a customer ticket — the system retrieves past resolutions first, then classifies only when a confident match is found.</p>
  </div>
  <div class="stat-cluster">
    <div class="stat-chip"><div class="val">91%</div><div class="lbl">Accuracy</div></div>
    <div class="stat-chip"><div class="val">~2s</div><div class="lbl">Avg time</div></div>
  </div>
</div>
""", unsafe_allow_html=True)


# -------------------------------
# TICKET INPUT AREA
# -------------------------------
st.markdown('<div class="ticket-wrap">', unsafe_allow_html=True)
st.markdown('<p class="section-label">📥 Incoming Ticket</p>', unsafe_allow_html=True)

user_ticket = st.text_area(
    "ticket_input",
    height=170,
    placeholder='e.g. "Hi, I was charged twice for my subscription this month and I\'d like a refund for the duplicate charge..."',
    label_visibility="collapsed",
)

col1, col2, col3 = st.columns([1, 3, 3])
run = col1.button("🔍 Analyze", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)


# -------------------------------
# MAIN FLOW
# -------------------------------
if run:
    if not user_ticket.strip():
        st.warning("Please enter a ticket before analyzing.")
        st.stop()

    # ── STEP 1: RAG ──
    with st.spinner("Searching past resolutions..."):
        rag_input = f"""
        Ticket: {user_ticket}

        Provide:
        - Root cause analysis
        - Suggested resolution steps
        - Any escalation needed
        """
        rag_answer = get_agentic_answer(rag_input, llm)

    is_no_match = rag_answer.strip().startswith("[NO_MATCH]")
    st.write("")

    if is_no_match:
        # ── NO MATCH (RAG found nothing) ──
        st.warning("No closely matching past ticket was found.")

        colA, colB = st.columns([1, 1.4], gap="medium")

        with colA:
            st.markdown("""
            <div class="result-card">
              <div class="card-head">
                <div class="card-icon icon-red">🧠</div>
                <span class="card-head-title">AI Classification</span>
              </div>
              <div class="no-match-wrap">
                <p class="no-match-title">No match found</p>
                <p class="no-match-body">Classification skipped — no relevant past ticket found to support a reliable prediction.</p>
              </div>
            </div>
            """, unsafe_allow_html=True)

        with colB:
            st.markdown(f"""
            <div class="result-card">
              <div class="card-head">
                <div class="card-icon icon-teal">🤖</div>
                <span class="card-head-title">Suggested Resolution</span>
              </div>
              <div class="res-body">
                <div class="res-block-body">{NO_MATCH_RESOLUTION_MSG}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

       

    else:
        # ── STEP 2: CLASSIFICATION ──
        with st.spinner("Classifying ticket..."):
            model.eval()
            inputs = tokenizer(user_ticket, return_tensors="pt", truncation=True, padding=True, max_length=128)
            with torch.no_grad():
                outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=1)
            top_probs, top_idx = torch.topk(probs, k=3)
            top_issue = classes[top_idx[0][0].item()]
            confidence = top_probs[0][0].item() * 100

        # ── STEP 3: GENERAL INQUIRY CHECK ──
        # If the classifier's top prediction is "general_inquiry", treat the ticket
        # exactly like a RAG [NO_MATCH] — same messaging, same layout — since a
        # general inquiry isn't a specific, actionable support issue either.
        if is_general_inquiry(top_issue):
            st.warning("No closely matching past ticket was found.")

            colA, colB = st.columns([1, 1.4], gap="medium")

            with colA:
                st.markdown("""
                <div class="result-card">
                  <div class="card-head">
                    <div class="card-icon icon-red">🧠</div>
                    <span class="card-head-title">AI Classification</span>
                  </div>
                  <div class="no-match-wrap">
                    <p class="no-match-title">No match found</p>
                    <p class="no-match-body">Classification skipped — no relevant past ticket found to support a reliable prediction.</p>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            with colB:
                st.markdown(f"""
                <div class="result-card">
                  <div class="card-head">
                    <div class="card-icon icon-teal">🤖</div>
                    <span class="card-head-title">Suggested Resolution</span>
                  </div>
                  <div class="res-body">
                    <div class="res-block-body">{NO_MATCH_RESOLUTION_MSG}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            

        else:
            if confidence >= 75:
                conf_class, conf_label, prog_class = "conf-high", "High confidence", "prog-fill-high"
            elif confidence >= 45:
                conf_class, conf_label, prog_class = "conf-med",  "Medium confidence", "prog-fill-med"
            else:
                conf_class, conf_label, prog_class = "conf-low",  "Low confidence", "prog-fill-low"

            st.success("Ticket analyzed successfully.")

            colA, colB = st.columns([1, 1.4], gap="medium")

            # ── LEFT: CLASSIFICATION ──
            with colA:
                alt1_issue = classes[top_idx[0][1].item()]
                alt1_conf  = top_probs[0][1].item() * 100
                alt2_issue = classes[top_idx[0][2].item()]
                alt2_conf  = top_probs[0][2].item() * 100

                st.markdown(f"""
                <div class="result-card">
                  <div class="card-head">
                    <div class="card-icon icon-purple">🧠</div>
                    <span class="card-head-title">AI Classification</span>
                  </div>
                  <p class="pred-issue">{top_issue}</p>
                  <span class="conf-pill {conf_class}">{conf_label} · {confidence:.1f}%</span>
                  <div class="prog-bg">
                    <div class="{prog_class}" style="width:{confidence:.1f}%"></div>
                  </div>
                  <p class="alts-header">Top alternatives</p>
                  <div class="alt-row">
                    <span class="alt-name">{alt1_issue}</span>
                    <div class="alt-bar-bg"><div class="alt-bar-fill" style="width:{min(alt1_conf*10,100):.0f}%"></div></div>
                    <span class="alt-pct">{alt1_conf:.1f}%</span>
                  </div>
                  <div class="alt-row">
                    <span class="alt-name">{alt2_issue}</span>
                    <div class="alt-bar-bg"><div class="alt-bar-fill" style="width:{min(alt2_conf*10,100):.0f}%"></div></div>
                    <span class="alt-pct">{alt2_conf:.1f}%</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                if show_debug:
                    st.write("")
                    st.caption("Full probability distribution")
                    st.bar_chart(probs.numpy()[0])

            # ── RIGHT: RAG RESPONSE ──
            with colB:
                st.markdown(f"""
                <div class="result-card">
                  <div class="card-head">
                    <div class="card-icon icon-teal">🤖</div>
                    <span class="card-head-title">Suggested Resolution</span>
                  </div>
                  <div class="res-body">
                    <div class="res-block-body">{rag_answer}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            

else:
    st.info("Paste a ticket above and click **Analyze** to get started.")