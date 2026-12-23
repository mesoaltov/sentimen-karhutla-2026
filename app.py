import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sentiment_utils import (
    apply_context_guard,
    build_benchmark_dataframe,
    build_corpus_summary,
    build_per_class_dataframe,
    filter_corpus_by_query,
    filter_error_predictions,
    get_mbert_id2label,
    summarize_corpus_topics,
)

# ==============================================================================
# KONFIGURASI HALAMAN DAN TEMA
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Sentimen Karhutla Multibahasa",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Kustomisasi CSS Minimalis & Adaptif (Mendukung Light Mode & Dark Mode Otomatis)
st.markdown(
    """
<style>
    [data-testid="stAppDeployButton"] {
        display: none;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    .block-container {
        padding-top: 3.4rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1180px;
    }

    /* Sembunyikan tombol navigasi khusus mobile saat dibuka di desktop/laptop */
    @media (min-width: 769px) {
        [class*="st-key-mob_"] {
            display: none !important;
        }
    }

    /* Sidebar adaptif Light/Dark */
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.2);
    }
    .sb-app-title {
        font-size: 1.18rem;
        font-weight: 700;
        color: var(--text-color);
        line-height: 1.3;
        margin-bottom: 0.2rem;
    }
    .sb-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-color);
        opacity: 0.65;
        margin: 0.3rem 0 0.45rem 0;
    }
    .sb-box {
        background: var(--background-color);
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 8px;
        padding: 0.85rem 0.95rem;
        font-size: 0.85rem;
        color: var(--text-color);
    }
    .sb-row {
        padding: 0.38rem 0;
        border-bottom: 1px solid rgba(128, 128, 128, 0.14);
    }
    .sb-row:first-child {
        padding-top: 0;
    }
    .sb-row:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }
    .sb-k {
        font-size: 0.73rem;
        color: var(--text-color);
        opacity: 0.65;
        font-weight: 600;
    }
    .sb-v {
        font-size: 0.86rem;
        color: var(--text-color);
        font-weight: 500;
    }

    /* Header halaman polos & rapi */
    .page-head {
        padding-bottom: 0.85rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid rgba(128, 128, 128, 0.22);
    }
    .main-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: var(--text-color);
        margin: 0;
        line-height: 1.3;
    }
    .sub-title {
        font-size: 0.94rem;
        color: var(--text-color);
        opacity: 0.72;
        margin-top: 0.3rem;
        margin-bottom: 0;
    }

    /* Kartu metrik datar & adaptif */
    .metric-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 8px;
        padding: 1rem 1.1rem;
    }
    .metric-lbl {
        font-size: 0.76rem;
        color: var(--text-color);
        opacity: 0.7;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .metric-val {
        font-size: 1.6rem;
        font-weight: 700;
        color: var(--text-color);
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.88rem;
        font-weight: 500;
        color: var(--text-color);
        opacity: 0.7;
        margin-left: 4px;
    }

    /* Tombol primary solid kalem */
    button[kind="primary"] {
        background-color: #1E3A5F !important;
        border: 1px solid #2A4D7A !important;
        color: #FFFFFF !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }
    button[kind="primary"]:hover {
        background-color: #162D4A !important;
        border-color: #2A4D7A !important;
    }

    /* Hasil prediksi bersih & adaptif */
    .result-box {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 8px;
        padding: 1.05rem 1.15rem;
        margin-bottom: 1rem;
        color: var(--text-color);
    }
    .result-meta {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-color);
        opacity: 0.68;
    }
    .result-sub {
        font-size: 0.8rem;
        color: var(--text-color);
        opacity: 0.72;
        margin-top: 2px;
    }
    .result-conf {
        font-size: 0.92rem;
        color: var(--text-color);
    }
    .result-time {
        font-size: 0.84rem;
        color: var(--text-color);
        opacity: 0.75;
        margin-top: 3px;
    }
    .badge-pos {
        background-color: rgba(16, 185, 129, 0.16);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.45);
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
    }
    .badge-net {
        background-color: rgba(148, 163, 184, 0.18);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.45);
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
    }
    .badge-neg {
        background-color: rgba(239, 68, 68, 0.16);
        color: #EF4444;
        border: 1px solid rgba(239, 68, 68, 0.45);
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
    }
    .empty-result-box {
        background: var(--secondary-background-color);
        border-radius: 6px;
        padding: 1.25rem 1.1rem;
        color: var(--text-color);
        opacity: 0.78;
        font-size: 0.9rem;
        margin: 0.25rem 0 0.5rem 0;
    }

    /* Responsif untuk layar HP / mobile */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 3.2rem !important;
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
            padding-bottom: 2rem !important;
        }
        .main-title {
            font-size: 1.28rem !important;
            line-height: 1.3 !important;
        }
        .sub-title {
            font-size: 0.85rem !important;
        }
        .metric-card {
            padding: 0.85rem 0.95rem !important;
            margin-bottom: 0.35rem;
        }
        .metric-val {
            font-size: 1.32rem !important;
        }
        .metric-sub {
            display: inline-block;
            font-size: 0.8rem !important;
        }
        [role="radiogroup"] {
            flex-wrap: wrap !important;
            gap: 0.35rem 0.75rem !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            overflow-x: auto;
            flex-wrap: nowrap;
            scrollbar-width: none;
        }
        .stTabs [data-baseweb="tab"] {
            white-space: nowrap;
            font-size: 0.85rem !important;
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)

# Direktori dan Jalur Berkas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "Models")
EVAL_DIR = os.path.join(BASE_DIR, "Evaluation Results")
DATA_FILE = os.path.join(BASE_DIR, "Dataset FIXED", "dataset_karhutla_1500_organik.csv")
SVM_MODEL_PATH = os.path.join(MODELS_DIR, "svm_tfidf_model.joblib")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
MBERT_MODEL_DIR = os.path.join(MODELS_DIR, "saved_mbert_model")
SVM_METRICS_PATH = os.path.join(EVAL_DIR, "svm_evaluation_metrics.json")
SVM_KERNELS_PATH = os.path.join(EVAL_DIR, "svm_kernel_comparison.json")
TFIDF_STEMMING_PATH = os.path.join(EVAL_DIR, "tfidf_stemming_comparison.json")
MBERT_METRICS_PATH = os.path.join(EVAL_DIR, "mbert_evaluation_metrics.json")
MBERT_HIST_PATH = os.path.join(EVAL_DIR, "mbert_training_history.json")
RUNTIME_SUMMARY_PATH = os.path.join(EVAL_DIR, "training_runtime_summary.json")
COMP_METRICS_PATH = os.path.join(EVAL_DIR, "model_comparison_metrics.json")
TEST_COMP_PATH = os.path.join(EVAL_DIR, "test_predictions_compared.csv")
IMG_DIR = os.path.join(BASE_DIR, "Image", "Confusion Matrix")
MBERT_HF_REPO = os.environ.get("MBERT_HF_REPO", "altov/mbert-karhutla-2026")
MBERT_MAX_LEN = 128


# ==============================================================================
# PEMUATAN DATA & CACHE
# ==============================================================================
@st.cache_data
def load_corpus_data() -> pd.DataFrame:
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
        lang_map = {"id": "Bahasa Indonesia", "ms": "Bahasa Melayu", "en": "Bahasa Inggris"}
        df["bahasa_lengkap"] = df["detected_lang"].map(lang_map).fillna(df["detected_lang"])
        return df
    return pd.DataFrame()


@st.cache_data
def load_json_safe(path: str):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


@st.cache_data
def load_test_compared() -> pd.DataFrame:
    if os.path.exists(TEST_COMP_PATH):
        try:
            return pd.read_csv(TEST_COMP_PATH)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


@st.cache_data
def generate_wordcloud_array(text_blob, colormap_name="viridis"):
    """Bangkitkan gambar Word Cloud dari gabungan teks dengan stopwords trilingual."""
    from wordcloud import STOPWORDS, WordCloud

    trilingual_stopwords = set(STOPWORDS) | {
        "yang", "yg", "dan", "di", "ke", "dari", "pada", "untuk", "utk", "dengan", "dgn",
        "atau", "ini", "itu", "tu", "ni", "ada", "adalah", "akan", "dalam", "dlm", "juga",
        "sudah", "udah", "dah", "telah", "bisa", "boleh", "dapat", "dpt", "oleh", "sebagai",
        "karena", "krn", "sebab", "sbb", "agar", "supaya", "jika", "kalau", "kalo", "klau",
        "bila", "saat", "ketika", "waktu", "setelah", "sebelum", "antara", "seperti", "spt",
        "macam", "mcm", "sama", "sm", "jadi", "jd", "kita", "kami", "mereka", "kalian",
        "saya", "aku", "gua", "gw", "lu", "anda", "dia", "ia", "nya", "pun", "lah", "kah",
        "je", "jer", "kat", "dekat", "dkt", "nak", "mau", "mahu", "lagi", "lg", "masih",
        "msh", "sangat", "sgt", "banget", "bgt", "sekali", "skali", "terlalu", "lebih",
        "paling", "hanya", "cuma", "cm", "semua", "seluruh", "para", "tersebut", "tsb",
        "hal", "orang", "org", "apa", "siapa", "mana", "bagaimana", "gimana", "kenapa",
        "mengapa", "knp", "bgtu", "begitu", "gini", "gitu", "aja", "saja", "sj", "nih",
        "sih", "deh", "dong", "kok", "tuh", "yah", "ya", "oh", "eh", "amp", "rt", "via",
        "kepada", "kpd", "sebuah", "suatu", "bagian", "tentang", "ttg", "bahwa", "bhw",
        "s", "m", "re", "ve", "ll", "d", "t", "don", "didn", "doesn", "isn", "aren",
        "https", "http", "co", "com", "www",
    }

    wc = WordCloud(
        width=800,
        height=420,
        background_color="white",
        stopwords=trilingual_stopwords,
        colormap=colormap_name,
        max_words=65,
        collocations=False,
        random_state=42,
    ).generate(text_blob)
    return wc.to_array()


@st.cache_resource
def load_svm_models():
    """Muat model Baseline SVM & TF-IDF (ringan <1 MB, langsung siap pakai)."""
    svm_bundle: dict = {"load_errors": {}}
    if os.path.exists(SVM_MODEL_PATH) and os.path.exists(TFIDF_PATH):
        try:
            svm_bundle["svm"] = joblib.load(SVM_MODEL_PATH)
            svm_bundle["tfidf"] = joblib.load(TFIDF_PATH)
        except Exception as e:
            svm_bundle["load_errors"]["svm"] = str(e)
    return svm_bundle


def _has_mbert_source() -> bool:
    return os.path.exists(os.path.join(MBERT_MODEL_DIR, "config.json")) or bool(MBERT_HF_REPO)


@st.cache_resource(show_spinner="Memuat model Multilingual BERT (hanya pada pemanggilan pertama)...")
def load_mbert_model():
    """Lazy-load model mBERT dari direktori lokal atau otomatis dari Hugging Face Model Hub."""
    import torch
    from transformers import BertForSequenceClassification, BertTokenizer

    source = MBERT_MODEL_DIR if os.path.exists(os.path.join(MBERT_MODEL_DIR, "config.json")) else MBERT_HF_REPO
    tokenizer = BertTokenizer.from_pretrained(source)
    mbert = BertForSequenceClassification.from_pretrained(source, low_cpu_mem_usage=True)
    mbert.eval()
    return tokenizer, mbert


df_corpus = load_corpus_data()
models = load_svm_models()
corpus_summary = build_corpus_summary(df_corpus)

NAV_OPTIONS = [
    "Panduan Penggunaan",
    "Visualisasi Sentimen",
    "Evaluasi Kinerja Model",
    "Live Testing Prediksi",
]

if "nav_menu" not in st.session_state:
    st.session_state["nav_menu"] = NAV_OPTIONS[0]


def _go_to_page(target_page: str) -> None:
    st.session_state["nav_menu"] = target_page


# ==============================================================================
# SIDEBAR NAVIGASI
# ==============================================================================
with st.sidebar:
    st.markdown('<div class="sb-app-title">Sistem Analisis Sentimen Karhutla</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown('<div class="sb-label">Menu</div>', unsafe_allow_html=True)

    menu = st.radio(
        "Navigasi Halaman",
        NAV_OPTIONS,
        key="nav_menu",
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown('<div class="sb-label">Informasi Korpus</div>', unsafe_allow_html=True)
    if corpus_summary["total"] > 0:
        lc = corpus_summary["lang_counts"]
        lang_str = f"ID ({lc.get('id', 0):,}), MS ({lc.get('ms', 0):,}), EN ({lc.get('en', 0):,})"
        cls_str = ", ".join(corpus_summary["classes"]) if corpus_summary["classes"] else "-"
        st.markdown(
            f"""
            <div class="sb-box">
                <div class="sb-row">
                    <div class="sb-k">Total Cuitan</div>
                    <div class="sb-v">{corpus_summary['total']:,} Cuitan</div>
                </div>
                <div class="sb-row">
                    <div class="sb-k">Bahasa</div>
                    <div class="sb-v">{lang_str}</div>
                </div>
                <div class="sb-row">
                    <div class="sb-k">Kelas</div>
                    <div class="sb-v">{cls_str}</div>
                </div>
                <div class="sb-row">
                    <div class="sb-k">Model Utama</div>
                    <div class="sb-v">Multilingual BERT (cased)</div>
                </div>
                <div class="sb-row">
                    <div class="sb-k">Model Pembanding</div>
                    <div class="sb-v">Linear SVM (TF-IDF)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("Korpus dataset belum dimuat.")

    load_errors = models.get("load_errors", {})
    if "svm" in load_errors:
        st.error(f"Gagal memuat model SVM: {load_errors['svm']}")
    if "mbert" in load_errors:
        st.warning(f"Model mBERT tidak dapat dimuat: {load_errors['mbert']}")

# ==============================================================================
# HALAMAN 1: VISUALISASI SENTIMEN
# ==============================================================================
if menu == "Visualisasi Sentimen":
    st.markdown(
        """
        <div class="page-head">
            <div class="main-title">Eksplorasi Persepsi Publik Krisis Karhutla 2026 pada Media Sosial X (Twitter)</div>
            <div class="sub-title">Pemetaan Sentimen Publik Multibahasa (Indonesia, Melayu, Inggris) Terkait Krisis Kabut Asap Lintas Batas</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df_corpus.empty:
        st.warning("Berkas korpus dataset belum ditemukan.")
    else:
        with st.container(border=True):
            col_f1, col_f2 = st.columns([1, 1])
            with col_f1:
                selected_lang = st.selectbox(
                    "Filter Bahasa:",
                    ["Semua Bahasa", "Bahasa Indonesia", "Bahasa Melayu", "Bahasa Inggris"],
                )
            with col_f2:
                selected_sent = st.selectbox(
                    "Filter Sentimen:",
                    ["Semua Sentimen", "Positif", "Netral", "Negatif"],
                )

        df_filtered = df_corpus.copy()
        if selected_lang != "Semua Bahasa":
            df_filtered = df_filtered[df_filtered["bahasa_lengkap"] == selected_lang]
        if selected_sent != "Semua Sentimen":
            df_filtered = df_filtered[df_filtered["label"] == selected_sent]

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.markdown(
                f"""
            <div class="metric-card">
                <div class="metric-lbl">Total Cuitan Terpilih</div>
                <div class="metric-val">{len(df_filtered):,}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        with m2:
            n_pos = int((df_filtered["label"] == "Positif").sum())
            p_pos = (n_pos / len(df_filtered) * 100) if len(df_filtered) > 0 else 0
            st.markdown(
                f"""
            <div class="metric-card">
                <div class="metric-lbl">Sentimen Positif</div>
                <div class="metric-val" style="color: #10B981;">{n_pos:,}<span class="metric-sub">({p_pos:.1f}%)</span></div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        with m3:
            n_net = int((df_filtered["label"] == "Netral").sum())
            p_net = (n_net / len(df_filtered) * 100) if len(df_filtered) > 0 else 0
            st.markdown(
                f"""
            <div class="metric-card">
                <div class="metric-lbl">Sentimen Netral</div>
                <div class="metric-val" style="color: var(--text-color);">{n_net:,}<span class="metric-sub">({p_net:.1f}%)</span></div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        with m4:
            n_neg = int((df_filtered["label"] == "Negatif").sum())
            p_neg = (n_neg / len(df_filtered) * 100) if len(df_filtered) > 0 else 0
            st.markdown(
                f"""
            <div class="metric-card">
                <div class="metric-lbl">Sentimen Negatif</div>
                <div class="metric-val" style="color: #EF4444;">{n_neg:,}<span class="metric-sub">({p_neg:.1f}%)</span></div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

        if df_filtered.empty:
            st.info("Tidak ada data cuitan yang cocok dengan filter untuk menampilkan grafik distribusi.")
        else:
            c_chart1, c_chart2 = st.columns([1, 1])

            with c_chart1:
                with st.container(border=True):
                    st.markdown("#### Proporsi Sentimen")
                    sent_counts = df_filtered["label"].value_counts().reset_index()
                    sent_counts.columns = ["Sentimen", "Jumlah"]
                    color_map = {"Positif": "#2E7D5B", "Netral": "#8E9AAF", "Negatif": "#C84B4B"}

                    fig_donut = px.pie(
                        sent_counts,
                        values="Jumlah",
                        names="Sentimen",
                        hole=0.52,
                        color="Sentimen",
                        color_discrete_map=color_map,
                    )
                    fig_donut.update_traces(
                        textposition="inside",
                        textinfo="percent+label",
                        marker=dict(line=dict(color="#FFFFFF", width=2.5)),
                    )
                    fig_donut.update_layout(
                        margin=dict(t=10, b=10, l=10, r=10),
                        showlegend=True,
                        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
                        height=320,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_donut, width="stretch")

            with c_chart2:
                with st.container(border=True):
                    st.markdown("#### Distribusi Sentimen Berdasarkan Bahasa")
                    cross_bhs = pd.crosstab(df_filtered["bahasa_lengkap"], df_filtered["label"]).reset_index()

                    fig_bar = go.Figure()
                    for s_label, col in [("Positif", "#2E7D5B"), ("Netral", "#8E9AAF"), ("Negatif", "#C84B4B")]:
                        if s_label in cross_bhs.columns:
                            fig_bar.add_trace(
                                go.Bar(
                                    x=cross_bhs["bahasa_lengkap"],
                                    y=cross_bhs[s_label],
                                    name=s_label,
                                    marker_color=col,
                                    text=cross_bhs[s_label],
                                    textposition="outside",
                                )
                            )
                    fig_bar.update_layout(
                        barmode="group",
                        margin=dict(t=32, b=10, l=10, r=10),
                        height=320,
                        xaxis_title="",
                        yaxis_title="Jumlah Cuitan",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_bar, width="stretch")

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("#### Ringkasan Pembicaraan Publik")
            topic_summary = summarize_corpus_topics(df_filtered, text_col="clean_text", top_k=6)
            if topic_summary["total"] == 0:
                st.info("Tidak ada data cuitan yang cocok dengan filter untuk dirangkum.")
            else:
                # 1. Bar Persentase Topik di Bagian Atas (Full Width)
                df_top = pd.DataFrame(topic_summary["topics"])
                fig_top = px.bar(
                    df_top,
                    x="Persentase",
                    y="Topik",
                    orientation="h",
                    text=df_top["Persentase"].map(lambda v: f"{v:.1f}%"),
                    color_discrete_sequence=["#3B6790"],
                )
                fig_top.update_traces(textposition="outside", marker_line_width=0)
                fig_top.update_layout(
                    margin=dict(t=8, b=8, l=5, r=42),
                    height=225,
                    xaxis_title="Persentase Cuitan (%)",
                    yaxis_title="",
                    xaxis=dict(range=[0, max(100, float(df_top["Persentase"].max()) + 12)]),
                    yaxis=dict(autorange="reversed"),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_top, width="stretch")

                # 2. Ringkasan Narasi di Bagian Bawah
                top_t1 = topic_summary["topics"][0]
                top_t2 = topic_summary["topics"][1]
                scope_lang = selected_lang if selected_lang != "Semua Bahasa" else "seluruh bahasa (ID, MS, EN)"
                scope_sent = (
                    f"sentimen **{selected_sent}**"
                    if selected_sent != "Semua Sentimen"
                    else f"didominasi sentimen **{topic_summary['dominant_sentiment']} ({topic_summary['dominant_sentiment_pct']:.1f}%)**"
                )
                kw_str = ", ".join(topic_summary["top_keywords"]) if topic_summary["top_keywords"] else "-"
                st.markdown(
                    "<div style='border-top: 1px solid rgba(128, 128, 128, 0.22); margin: 0.35rem 0 0.75rem 0;'></div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"Pada filter **{scope_lang}** (**{topic_summary['total']:,} cuitan**), "
                    f"percakapan {scope_sent}. "
                    f"Isu yang paling banyak dibicarakan adalah **{top_t1['Topik']} ({top_t1['Persentase']:.1f}%)**, "
                    f"diikuti oleh **{top_t2['Topik']} ({top_t2['Persentase']:.1f}%)**."
                )
                st.markdown(f"**Kata kunci paling sering muncul:** {kw_str}")
                st.caption("Catatan: Satu cuitan dapat memuat lebih dari satu topik pembicaraan.")

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("#### Analisis Kata Kunci Dominan (Word Cloud)")
            if df_filtered.empty:
                st.info("Tidak ada data cuitan yang cocok dengan filter untuk menampilkan Word Cloud.")
            else:
                if selected_sent == "Semua Sentimen":
                    wc_configs = [
                        ("Positif", "Greens", "#059669"),
                        ("Netral", "Greys", "#475569"),
                        ("Negatif", "Reds", "#DC2626"),
                    ]
                    wc_cols = st.columns(3)
                    for col_box, (s_name, cmap, accent) in zip(wc_cols, wc_configs):
                        sub_texts = df_filtered[df_filtered["label"] == s_name]["clean_text"].dropna().astype(str)
                        joined_txt = " ".join(sub_texts).strip()
                        with col_box:
                            st.markdown(
                                f"<div style='text-align:center; font-weight:700; color:{accent}; margin-bottom:6px;'>Sentimen {s_name}</div>",
                                unsafe_allow_html=True,
                            )
                            if joined_txt:
                                wc_img = generate_wordcloud_array(joined_txt, cmap)
                                st.image(wc_img, width="stretch")
                            else:
                                st.info(f"Data {s_name} kosong.")
                else:
                    cmap_map = {"Positif": "Greens", "Netral": "Greys", "Negatif": "Reds"}
                    joined_txt = " ".join(df_filtered["clean_text"].dropna().astype(str)).strip()
                    if joined_txt:
                        _, col_mid, _ = st.columns([0.15, 0.7, 0.15])
                        with col_mid:
                            wc_img = generate_wordcloud_array(joined_txt, cmap_map.get(selected_sent, "viridis"))
                            st.image(
                                wc_img,
                                caption=f"Word Cloud Kata Dominan - {selected_sent} ({selected_lang})",
                                width="stretch",
                            )
                    else:
                        st.info("Data cuitan kosong untuk filter ini.")

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("#### Penjelajah Korpus Data Cuitan")

            search_query = st.text_input(
                "Cari Kata Kunci dalam Korpus (contoh: jerebu, ispa, hujan, bomba):", ""
            )
            df_display = filter_corpus_by_query(df_filtered, search_query, text_col="clean_text")

            st.write(f"Menampilkan **{len(df_display):,}** data cuitan:")

            cols_to_show = [
                "clean_text",
                "bahasa_lengkap",
                "label",
            ]
            existing_cols = [c for c in cols_to_show if c in df_display.columns]

            st.dataframe(
                df_display[existing_cols].rename(
                    columns={
                        "clean_text": "Teks Cuitan",
                        "bahasa_lengkap": "Bahasa",
                        "label": "Sentimen",
                    }
                ),
                width="stretch",
                hide_index=True,
                height=320,
                column_config={
                    "Teks Cuitan": st.column_config.TextColumn("Teks Cuitan", width="large"),
                    "Bahasa": st.column_config.TextColumn("Bahasa", width="small"),
                    "Sentimen": st.column_config.TextColumn("Sentimen", width="small"),
                },
            )

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        nv1, nv2, nv3 = st.columns(3)
        nv1.button("Panduan Penggunaan", on_click=_go_to_page, args=("Panduan Penggunaan",), width="stretch", key="mob_p1_guide")
        nv2.button("Evaluasi Kinerja Model", on_click=_go_to_page, args=("Evaluasi Kinerja Model",), width="stretch", key="mob_p1_eval")
        nv3.button("Live Testing Prediksi", on_click=_go_to_page, args=("Live Testing Prediksi",), width="stretch", key="mob_p1_live")

# ==============================================================================
# HALAMAN 2: EVALUASI KINERJA MODEL
# ==============================================================================
elif menu == "Evaluasi Kinerja Model":
    st.markdown(
        """
        <div class="page-head">
            <div class="main-title">Evaluasi Kinerja Model</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    svm_metrics = load_json_safe(SVM_METRICS_PATH)
    svm_kernels = load_json_safe(SVM_KERNELS_PATH)
    tfidf_stemming = load_json_safe(TFIDF_STEMMING_PATH)
    mbert_metrics = load_json_safe(MBERT_METRICS_PATH)
    mbert_hist = load_json_safe(MBERT_HIST_PATH)
    runtime_summary = load_json_safe(RUNTIME_SUMMARY_PATH)
    comp_data = load_json_safe(COMP_METRICS_PATH)
    df_test_comp = load_test_compared()

    tab_main, tab_exp, tab_err = st.tabs(
        [
            "Ringkasan Utama",
            "Rincian & Eksperimen",
            "Analisis Kesalahan",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: RINGKASAN UTAMA (SKOR RINGKAS + BENCHMARK + CM BERDAMPINGAN)
    # ------------------------------------------------------------------
    with tab_main:
        if mbert_metrics and svm_metrics:
            ov_mb = mbert_metrics.get("Overall", {})
            ov_sv = svm_metrics.get("Overall", {})
            k1, k2 = st.columns(2)
            with k1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-lbl">Model Utama · Multilingual BERT (cased)</div>
                        <div class="metric-val">{ov_mb.get('accuracy', 0)*100:.2f}%<span class="metric-sub">Akurasi · Macro-F1 {ov_mb.get('f1_macro', 0)*100:.2f}%</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-lbl">Model Pembanding · Baseline Linear SVM (TF-IDF)</div>
                        <div class="metric-val">{ov_sv.get('accuracy', 0)*100:.2f}%<span class="metric-sub">Akurasi · Macro-F1 {ov_sv.get('f1_macro', 0)*100:.2f}%</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("#### Tabel Benchmark Hasil Evaluasi")
            df_bench = build_benchmark_dataframe(svm_metrics, mbert_metrics, comp_data)
            if not df_bench.empty:
                st.dataframe(df_bench, width="stretch", hide_index=True)
                if not mbert_metrics and svm_metrics:
                    st.info(
                        "Catatan: Evaluasi mBERT sedang berlangsung. Tabel di atas menampilkan hasil pengujian Baseline Linear SVM."
                    )
            else:
                st.warning("Berkas metrik evaluasi belum ditemukan.")

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("#### Perbandingan Confusion Matrix (300 DPI)")
            st.caption("Cara baca: Sumbu Kiri = Label Asli (Manual), Sumbu Bawah = Tebakan Model, Kotak Diagonal = Tebakan Benar.")

            v_lang = st.selectbox(
                "Pilih Subset Pengujian:",
                ["Overall", "id", "ms", "en"],
                format_func=lambda x: {
                    "Overall": "Keseluruhan (Agregat)",
                    "id": "Bahasa Indonesia",
                    "ms": "Bahasa Melayu",
                    "en": "Bahasa Inggris",
                }[x],
            )

            img_mbert = os.path.join(IMG_DIR, f"Gambar 4.x Confusion Matrix mBERT {v_lang}.png")
            img_svm = os.path.join(IMG_DIR, f"Gambar 4.x Confusion Matrix SVM {v_lang}.png")

            cm_c1, cm_c2 = st.columns(2)
            with cm_c1:
                if os.path.exists(img_mbert):
                    st.image(img_mbert, caption=f"Multilingual BERT - {v_lang}", width="stretch")
                else:
                    st.warning(f"Gambar {os.path.basename(img_mbert)} belum tersedia.")
            with cm_c2:
                if os.path.exists(img_svm):
                    st.image(img_svm, caption=f"Baseline Linear SVM - {v_lang}", width="stretch")
                else:
                    st.warning(f"Gambar {os.path.basename(img_svm)} belum tersedia.")

    # ------------------------------------------------------------------
    # TAB 2: RINCIAN PER-KELAS & EKSPERIMEN (KERNEL, STEMMING, KURVA, WAKTU)
    # ------------------------------------------------------------------
    with tab_exp:
        if svm_metrics or mbert_metrics:
            with st.container(border=True):
                st.markdown("### Detail Metrik Per-Kelas (Classification Report)")
                detail_subset = st.selectbox(
                    "Pilih Subset untuk Rincian Per-Kelas:",
                    ["Overall", "id", "ms", "en"],
                    key="per_class_subset",
                    format_func=lambda x: {
                        "Overall": "Keseluruhan (Agregat)",
                        "id": "Bahasa Indonesia",
                        "ms": "Bahasa Melayu",
                        "en": "Bahasa Inggris",
                    }[x],
                )
                pc1, pc2 = st.columns(2)
                with pc1:
                    st.markdown("**Multilingual BERT (Ours)**")
                    df_pc_mb = build_per_class_dataframe(mbert_metrics, detail_subset)
                    if not df_pc_mb.empty:
                        st.dataframe(df_pc_mb, width="stretch", hide_index=True)
                    else:
                        st.info("Data per-kelas mBERT belum tersedia.")
                with pc2:
                    st.markdown("**Baseline Linear SVM (TF-IDF)**")
                    df_pc_svm = build_per_class_dataframe(svm_metrics, detail_subset)
                    if not df_pc_svm.empty:
                        st.dataframe(df_pc_svm, width="stretch", hide_index=True)
                    else:
                        st.info("Data per-kelas SVM belum tersedia.")

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

        if svm_kernels or tfidf_stemming:
            with st.container(border=True):
                if svm_kernels:
                    st.markdown("### Perbandingan 4 Fungsi Kernel SVM (5-Fold CV & Validation Set)")
                    df_k = pd.DataFrame(svm_kernels).rename(
                        columns={
                            "kernel_config": "Konfigurasi Kernel SVM",
                            "cv_5fold_f1": "5-Fold CV Macro-F1 (%)",
                            "val_accuracy": "Val Akurasi (%)",
                            "val_f1_macro": "Val Macro-F1 (%)",
                            "time_sec": "Waktu (detik)",
                        }
                    )
                    st.dataframe(df_k, width="stretch", hide_index=True)

                if tfidf_stemming:
                    st.markdown("### Uji Pengaruh Kata Dasar (Stemming) & Pembobotan Kelas TF-IDF")
                    df_st = pd.DataFrame(tfidf_stemming).rename(
                        columns={
                            "skenario_tfidf": "Skenario Prapemrosesan TF-IDF",
                            "cv_5fold_f1": "5-Fold CV Macro-F1 (%)",
                            "val_f1_macro": "Val Macro-F1 (%)",
                        }
                    )
                    st.dataframe(df_st, width="stretch", hide_index=True)

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

        if mbert_hist or runtime_summary:
            with st.container(border=True):
                if mbert_hist:
                    st.markdown("### Riwayat Pelatihan Fine-Tuning Multilingual BERT (Anti-Overfitting)")
                    df_h = pd.DataFrame(mbert_hist)
                    df_h_disp = pd.DataFrame(
                        {
                            "Epoch": df_h["epoch"],
                            "Train Loss": df_h["train_loss"].map(lambda x: f"{x:.4f}"),
                            "Val Loss": df_h["val_loss"].map(lambda x: f"{x:.4f}"),
                            "Val Akurasi": df_h["val_accuracy"].map(lambda x: f"{x * 100:.2f}%"),
                            "Val Macro-F1": df_h["val_f1_macro"].map(lambda x: f"{x * 100:.2f}%"),
                        }
                    )
                    st.dataframe(df_h_disp, width="stretch", hide_index=True)

                if runtime_summary:
                    st.markdown("### Perbandingan Durasi Waktu Pelatihan (Machine Learning vs Deep Learning)")
                    df_rt = pd.DataFrame(
                        [
                            {
                                "Model": "Baseline Linear SVM (TF-IDF + LinearSVC, 5-Fold CV)",
                                "Perangkat": "CPU",
                                "Durasi Pelatihan": f"{runtime_summary.get('svm_linear_train_sec', 3.27):.2f} detik",
                                "Catatan": f"Seluruh eksperimen 4 kernel + uji stemming: ~{runtime_summary.get('svm_full_pipeline_sec', 22.0):.0f} detik",
                            },
                            {
                                "Model": f"Multilingual BERT (bert-base-multilingual-cased, {runtime_summary.get('mbert_epochs', 4)} Epoch)",
                                "Perangkat": str(runtime_summary.get("device_mbert", "cpu")).upper(),
                                "Durasi Pelatihan": f"{runtime_summary.get('mbert_total_train_readable', '20 menit 7 detik')} ({runtime_summary.get('mbert_total_train_sec', 1207.0):.0f} detik)",
                                "Catatan": f"Rata-rata ~{runtime_summary.get('mbert_avg_epoch_sec', 301.75)/60:.1f} menit per epoch (~177 juta parameter)",
                            },
                        ]
                    )
                    st.dataframe(df_rt, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: ANALISIS KESALAHAN (ERROR ANALYSIS EXPLORER, n = 225)
    # ------------------------------------------------------------------
    with tab_err:
        with st.container(border=True):
            st.markdown("### Penjelajah Galat Prediksi Test Set (100% Organik, n = 225)")
            if df_test_comp.empty:
                st.info("Berkas Evaluation Results/test_predictions_compared.csv belum tersedia.")
            else:
                ec1, ec2, ec3 = st.columns(3)
                with ec1:
                    err_mode = st.selectbox(
                        "Kondisi Prediksi:",
                        [
                            "Salah di Salah Satu / Keduanya",
                            "mBERT Salah",
                            "SVM Salah",
                            "Keduanya Salah",
                            "mBERT Benar & SVM Salah",
                            "SVM Benar & mBERT Salah",
                            "Semua Data Uji",
                        ],
                    )
                with ec2:
                    err_lang = st.selectbox("Bahasa:", ["Semua", "id", "ms", "en"], key="err_lang")
                with ec3:
                    err_true = st.selectbox("Label Aktual:", ["Semua", "Positif", "Netral", "Negatif"], key="err_true")

                err_search = st.text_input("Cari kata kunci dalam hasil uji (aman karakter spesial):", "", key="err_q")
                df_err = filter_error_predictions(
                    df_test_comp,
                    error_mode=err_mode,
                    lang_filter=err_lang,
                    origin_filter="Semua",
                    true_filter=err_true,
                    search_query=err_search,
                )
                st.write(f"Ditemukan **{len(df_err):,}** baris sesuai filter:")
                err_cols = [
                    c
                    for c in ["clean_text", "detected_lang", "true_label", "pred_mbert", "pred_svm"]
                    if c in df_err.columns
                ]
                st.dataframe(
                    df_err[err_cols].rename(
                        columns={
                            "clean_text": "Teks Bersih",
                            "detected_lang": "Bahasa",
                            "true_label": "Aktual",
                            "pred_mbert": "Prediksi mBERT",
                            "pred_svm": "Prediksi SVM",
                        }
                    ),
                    width="stretch",
                    height=340,
                )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    nv1, nv2, nv3 = st.columns(3)
    nv1.button("Panduan Penggunaan", on_click=_go_to_page, args=("Panduan Penggunaan",), width="stretch", key="mob_p2_guide")
    nv2.button("Visualisasi Sentimen", on_click=_go_to_page, args=("Visualisasi Sentimen",), width="stretch", key="mob_p2_vis")
    nv3.button("Live Testing Prediksi", on_click=_go_to_page, args=("Live Testing Prediksi",), width="stretch", key="mob_p2_live")

# ==============================================================================
# HALAMAN 3: LIVE TESTING PREDIKSI SENTIMEN
# ==============================================================================
elif menu == "Live Testing Prediksi":
    st.markdown(
        """
        <div class="page-head">
            <div class="main-title">Pengujian Prediksi Sentimen Langsung</div>
            <div class="sub-title">Uji performa inferensi langsung model terhadap kalimat opini kebencanaan karhutla secara real-time</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    def _sync_live_input() -> None:
        st.session_state["_persisted_live_input_text"] = st.session_state.get("live_input_text", "")

    def _run_mbert_predict(text: str):
        import torch

        tokenizer, mbert = load_mbert_model()
        t0 = time.perf_counter()
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MBERT_MAX_LEN,
            padding=True,
        )
        with torch.no_grad():
            outputs = mbert(**inputs)
            softmax_probs = torch.softmax(outputs.logits, dim=1).squeeze().tolist()
        label_map_inv = get_mbert_id2label(mbert)
        pred_idx = int(np.argmax(softmax_probs))
        pred_label = label_map_inv[pred_idx]
        probs = {label_map_inv[i]: float(softmax_probs[i]) for i in range(len(softmax_probs))}
        final_lbl, final_probs, guard_info = apply_context_guard(text, pred_label, probs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return final_lbl, final_probs, guard_info, elapsed_ms

    def _run_svm_predict(text: str):
        t0 = time.perf_counter()
        clf = models["svm"]
        tfidf = models["tfidf"]
        vec = tfidf.transform([text.lower()])
        pred_label = str(clf.predict(vec)[0])
        prob_array = clf.predict_proba(vec)[0]
        classes = clf.classes_
        probs = {str(classes[i]): float(prob_array[i]) for i in range(len(classes))}
        final_lbl, final_probs, guard_info = apply_context_guard(text, pred_label, probs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return final_lbl, final_probs, guard_info, elapsed_ms

    def _render_prediction_block(
        model_title: str,
        pred_label: str,
        probs: dict,
        guard_info: dict,
        elapsed_ms: float,
        chart_key: str,
    ) -> None:
        badge_class = "badge-net"
        if pred_label == "Positif":
            badge_class = "badge-pos"
        elif pred_label == "Negatif":
            badge_class = "badge-neg"
        conf_score = probs[pred_label] * 100

        st.markdown(
            f"""
        <div class="result-box">
            <div class="result-meta">{model_title}</div>
            <div class="result-sub">Prediksi Sentimen:</div>
            <div style="margin: 8px 0;"><span class="{badge_class}">{pred_label}</span></div>
            <div class="result-conf">Tingkat Keyakinan: <b>{conf_score:.1f}%</b></div>
            <div class="result-time">Waktu Inferensi: <b>{elapsed_ms:.1f} ms</b> ({elapsed_ms / 1000:.3f} detik)</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if guard_info["overridden"]:
            raw_lbl = guard_info["raw_label"]
            raw_conf = guard_info["raw_probs"].get(raw_lbl, 0.0) * 100
            if guard_info.get("guard_type") == "positive_appreciation":
                st.info(
                    f"Context Guard aktif: pola apresiasi tulus (petugas/pemulihan) terdeteksi. "
                    f"Prediksi mentah model ({raw_lbl} {raw_conf:.1f}%) disesuaikan ke Positif."
                )
            else:
                st.info(
                    f"Context Guard aktif: pola keluhan/negasi/sarkasme terdeteksi. "
                    f"Prediksi mentah model ({raw_lbl} {raw_conf:.1f}%) disesuaikan ke Negatif."
                )

        df_prob = pd.DataFrame(
            {
                "Sentimen": ["Positif", "Netral", "Negatif"],
                "Probabilitas": [
                    probs.get("Positif", 0.0),
                    probs.get("Netral", 0.0),
                    probs.get("Negatif", 0.0),
                ],
            }
        )
        fig_prob = px.bar(
            df_prob,
            x="Probabilitas",
            y="Sentimen",
            orientation="h",
            color="Sentimen",
            color_discrete_map={"Positif": "#2E7D5B", "Netral": "#8E9AAF", "Negatif": "#C84B4B"},
            range_x=[0, 1.0],
        )
        fig_prob.update_layout(
            margin=dict(t=6, b=6, l=4, r=10),
            height=175,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        fig_prob.update_xaxes(tickformat=".0%")
        st.plotly_chart(fig_prob, width="stretch", key=chart_key)

    if "live_input_text" not in st.session_state:
        st.session_state["live_input_text"] = st.session_state.get("_persisted_live_input_text", "")

    col_in, col_res = st.columns([1.0, 1.0], gap="large")

    with col_in:
        with st.container(border=True):
            st.markdown("#### Masukkan Kalimat Opini")
            user_input = st.text_area(
                "Ketik kalimat dalam Bahasa Indonesia, Melayu, atau Inggris:",
                placeholder="",
                height=160,
                key="live_input_text",
                on_change=_sync_live_input,
            )

            available_model_names = []
            mbert_available = _has_mbert_source()
            svm_available = ("svm" in models) and ("tfidf" in models)
            if mbert_available:
                available_model_names.append("Multilingual BERT (mBERT)")
            if svm_available:
                available_model_names.append("Baseline Linear SVM (TF-IDF)")
            if mbert_available and svm_available:
                available_model_names.append("Bandingkan Keduanya")

            if not available_model_names:
                st.error("Tidak ada model inferensi yang berhasil dimuat.")
                chosen_model = None
            else:
                chosen_model = st.radio("Pilih Model Inferensi:", available_model_names, horizontal=True)

            st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
            btn_pred = st.button("Analisis Sentimen", type="primary", width="stretch")

    with col_res:
        with st.container(border=True):
            st.markdown("#### Hasil Analisis Sistem")
            if btn_pred:
                if not user_input.strip():
                    st.warning("Silakan masukkan teks kalimat terlebih dahulu sebelum melakukan analisis.")
                elif chosen_model is None:
                    st.error("Model inferensi tidak tersedia.")
                elif chosen_model == "Bandingkan Keduanya":
                    try:
                        lbl_m, prob_m, guard_m, ms_m = _run_mbert_predict(user_input)
                        lbl_s, prob_s, guard_s, ms_s = _run_svm_predict(user_input)
                        r1, r2 = st.columns(2)
                        with r1:
                            _render_prediction_block("Multilingual BERT", lbl_m, prob_m, guard_m, ms_m, "prob_mbert_cmp")
                        with r2:
                            _render_prediction_block("Baseline SVM (TF-IDF)", lbl_s, prob_s, guard_s, ms_s, "prob_svm_cmp")
                    except Exception as e:
                        st.error(f"Gagal memuat/menjalankan model mBERT: {e}")
                elif "mBERT" in chosen_model and mbert_available:
                    try:
                        lbl_m, prob_m, guard_m, ms_m = _run_mbert_predict(user_input)
                        _render_prediction_block("Multilingual BERT", lbl_m, prob_m, guard_m, ms_m, "prob_mbert_single")
                    except Exception as e:
                        st.error(f"Gagal memuat/menjalankan model mBERT: {e}")
                elif svm_available:
                    lbl_s, prob_s, guard_s, ms_s = _run_svm_predict(user_input)
                    _render_prediction_block("Baseline SVM (TF-IDF)", lbl_s, prob_s, guard_s, ms_s, "prob_svm_single")
            else:
                st.markdown(
                    """
                    <div class="empty-result-box">
                        Masukkan kalimat di kolom sebelah kiri, lalu klik tombol <b>Analisis Sentimen</b>.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    nv1, nv2, nv3 = st.columns(3)
    nv1.button("Panduan Penggunaan", on_click=_go_to_page, args=("Panduan Penggunaan",), width="stretch", key="mob_p3_guide")
    nv2.button("Visualisasi Sentimen", on_click=_go_to_page, args=("Visualisasi Sentimen",), width="stretch", key="mob_p3_vis")
    nv3.button("Evaluasi Kinerja Model", on_click=_go_to_page, args=("Evaluasi Kinerja Model",), width="stretch", key="mob_p3_eval")

# ==============================================================================
# HALAMAN 4: PANDUAN PENGGUNAAN
# ==============================================================================
elif menu == "Panduan Penggunaan":
    st.markdown(
        """
        <div class="page-head">
            <div class="main-title">Panduan Penggunaan</div>
            <div class="sub-title">Ringkasan singkat mengenai fungsi setiap halaman pada aplikasi ini</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("#### Tentang Aplikasi")
        st.write(
            "Aplikasi ini memetakan opini publik terkait krisis kabut asap kebakaran hutan dan lahan (karhutla) 2026 "
            "di media sosial X dalam tiga bahasa (Indonesia, Melayu, dan Inggris) ke dalam tiga kategori sentimen: "
            "**Positif**, **Netral**, dan **Negatif**."
        )
        st.caption(
            "Navigasi: Klik tombol di bawah setiap kartu, atau gunakan menu di sisi kiri (pada layar HP, ketuk ikon '>' di pojok kiri atas)."
        )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    g1, g2, g3 = st.columns(3)
    with g1:
        with st.container(border=True):
            st.markdown("#### 1. Visualisasi Sentimen")
            st.markdown(
                """
                Menampilkan gambaran umum opini publik dari 1.500 cuitan yang diambil dari media sosial X.
                - Gunakan **Filter Bahasa** dan **Filter Sentimen** di bagian atas untuk menyaring data.
                - Lihat **grafik proporsi**, **ringkasan topik pembicaraan**, **Word Cloud**, dan cari kata tertentu pada **Penjelajah Korpus**.
                """
            )
            st.button(
                "Buka Visualisasi Sentimen",
                on_click=_go_to_page,
                args=("Visualisasi Sentimen",),
                type="primary",
                width="stretch",
                key="mob_guide_go_vis",
            )
    with g2:
        with st.container(border=True):
            st.markdown("#### 2. Evaluasi Kinerja Model")
            st.markdown(
                """
                Menampilkan perbandingan performa model **Multilingual BERT** dan **Baseline Linear SVM** pada data uji.
                - **Ringkasan Utama:** skor Akurasi, Macro-F1, dan Confusion Matrix berdampingan.
                - **Rincian & Eksperimen:** metrik per kelas, uji 4 kernel SVM, stemming, dan waktu latih.
                - **Analisis Kesalahan:** daftar contoh cuitan yang salah diprediksi model.
                """
            )
            st.button(
                "Buka Evaluasi Kinerja Model",
                on_click=_go_to_page,
                args=("Evaluasi Kinerja Model",),
                type="primary",
                width="stretch",
                key="mob_guide_go_eval",
            )
    with g3:
        with st.container(border=True):
            st.markdown("#### 3. Live Testing Prediksi")
            st.markdown(
                """
                Menguji langsung prediksi sentimen terhadap kalimat opini baru secara real-time.
                - Ketik kalimat dalam Bahasa Indonesia, Melayu, atau Inggris di kolom input.
                - Pilih model (**mBERT**, **SVM**, atau **Bandingkan Keduanya**), lalu klik **Analisis Sentimen**.
                """
            )
            st.button(
                "Buka Live Testing Prediksi",
                on_click=_go_to_page,
                args=("Live Testing Prediksi",),
                type="primary",
                width="stretch",
                key="mob_guide_go_live",
            )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### Arti Label Sentimen")
        st.markdown(
            """
            - **Positif:** ungkapan syukur (hujan turun, udara membaik), doa/harapan baik, atau apresiasi kepada pemerintah, petugas, dan relawan.
            - **Netral:** laporan berita objektif, angka indeks kualitas udara (ISPU/IPU/PSI), informasi titik panas, atau imbauan umum.
            - **Negatif:** keluhan dampak kesehatan/aktivitas, kritik, kemarahan, ketakutan, serta kalimat sarkasme/sindiran terkait kabut asap.
            """
        )
