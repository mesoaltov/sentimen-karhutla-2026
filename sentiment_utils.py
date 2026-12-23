"""
Utilitas inferensi, Context Guard, kurasi korpus, dan diagnostik evaluasi
untuk Dashboard & Eksperimen Analisis Sentimen Karhutla Multibahasa.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

DEFAULT_ID2LABEL: dict[int, str] = {0: "Positif", 1: "Netral", 2: "Negatif"}
LABEL_ORDER: list[str] = ["Positif", "Netral", "Negatif"]

# Pola leksikal Context Guard: negasi pemadaman, gejala fisik, emosi/emoji negatif, sarkasme
NEG_GUARD_PATTERNS: list[str] = [
    r"\b(?:belum|blm|tidak|tak|gak|ga|enggak|nggak|ngak|kagak|susah|gagal|sulit|tak\s+kunjung)\s+(?:(?:juga|kunjung|bisa|dapat)\s+)?(?:padam|dipadamkan|memadamkan|teratasi|reda|hilang|selesai)\b",
    r"(?:tolak|menolak|batal|enggan)\s+(?:bantuan|status)",
    r"bantuan\s+(?:ditolak|dibatalkan)",
    r"\bnangis\b",
    r"\bmenangis\b",
    r"\bair\s*mata\b",
    r"\bsedih\b",
    r"😭",
    r"😢",
    r"💔",
    r"😡",
    r"🤬",
    r"🥺",
    r"🤮",
    r"😷",
    r"padam(?:in|kan)\s*lilin",
    r"lilin\s*ultah",
    r"lilin\s*ulang\s*tah?un",
    r"wisata\s*(?:kabut\s*)?asap",
    r"asap\s*gratis",
    r"terima\s*kasih\s*asap",
    r"kebal\s*asap",
    r"\b(?:kiriman|hadiah|eksport?|hantar|airdrop|sumbangan)\s+(?:kabut\s+)?(?:asap(?:nya)?|jerebu(?:nya)?|haze)\b",
    r"\b(?:terima\s*kasih|terimakasih|makasih|thank\s*you|thanks|tq)\b[^.!?\n]{0,30}\b(?:atas|untuk|for|sebab|kerana|karena|bagi|hantar)\s+(?:kiriman\s+|hadiah\s+|wisata\s+|the\s+|this\s+|all\s+the\s+|amazing\s+|free\s+)?(?:kabut\s+)?(?:asap(?:nya)?|jerebu(?:nya)?|haze)\b",
    r"\b(?:terima\s*kasih|terimakasih|makasih|thank\s*you|thanks|tq)\s+(?:indon\w*|pemerintah|presiden)\b[^.!?\n]{0,40}\b(?:asap(?:nya)?|jerebu(?:nya)?|haze|kebakaran|karhutla)\b",
    r"\bindon\b[^.!?\n]{0,35}\b(?:asap(?:nya)?|jerebu(?:nya)?|haze)\b",
    r"\bstress\b",
    r"\bstres\b",
    r"\bjeblok\b",
    r"\b(?:kagak|nggak|ngak|gak|ga|enggak|tidak|tak)\s*bener\b",
    r"bukannya\s*kerja",
    r"bukan\s*kerja",
    r"\bsyukuran\b",
    r"\bneraka\b",
    r"\bjahanam\b",
    r"\bterburuk\b",
    r"\btolol\b",
    r"\bbodoh\b",
    r"\bbodo\b",
    r"\bbangsat\b",
    r"\banjing\b",
    r"\bbabi\b",
    r"\bsial\b",
    r"\bkacau\b",
    r"\bkorupsi\b",
    r"\bzalim\b",
    r"\blamban\b",
    r"\blambat\b",
    r"\bispa\b",
    r"\bsesak\b",
    r"\bbatuk\b",
    r"\bpedih\b",
    r"sakit\s*tekak",
    r"\bperit\b",
    r"hirup\s*(?:racun|asap)",
    r"tak\s*boleh\s*bernafas",
    r"\bparah\b",
    r"\bseparah\b",
    r"\bteruk\b",
    r"\bmakin\s*teruk\b",
    r"\bgila\b",
    r"\bdarurat\b",
    r"\bchok\w*\b",
    r"\bsuffocat\w*\b",
    r"\bdisaster\b",
    r"\bcrisis\b",
    r"\btoxic\b",
    r"\bworst\b",
    r"\bterrible\b",
]

GUARD_REGEX = re.compile("|".join(NEG_GUARD_PATTERNS), re.IGNORECASE)

# Pola leksikal Positive Appreciation Guard (Prioritas 2, hanya aktif jika TIDAK ada pola negatif/sarkasme):
# Menjaga kalimat apresiasi tulus terhadap pemadam/petugas/relawan/hujan agar tidak salah dikira sarkasme.
POS_GRATITUDE_PATTERNS: list[str] = [
    r"\b(?:terima\s*kasih|terimakasih|makasih|thank\s*you|thanks|grateful|gratitude|salut|apresiasi|kudos|respect|alhamdulillah|syukur)\b",
]
POS_HELPER_OR_RELIEF_PATTERNS: list[str] = [
    r"\b(?:pemadam|damkar|bomba|petugas|relawan|firefighter\w*|rescuer\w*|volunteer\w*|bpbd|bnpb|manggala|tim\s+buru\s+api)\b",
    r"\b(?:sudah\s+padam|mulai\s+padam|berhasil\s+dipadamkan|api\s+padam|hujan\s+deras|hujan\s+turun|langit\s+biru|udara\s+bersih|blue\s+sk(?:y|ies)|clear\s+sk(?:y|ies)|fresh\s+air|clean\s+air)\b",
]
POS_SARCASM_BLOCK_PATTERNS: list[str] = [
    r"\b(?:pemerintah|presiden|pejabat|menteri|prabowo|jokowi|negara\s+jiran|indon|konoha|eksport?|airdrop|hadiah|gratis\w*|bioweapon)\b",
    r"\b(?:tapi|tetapi|namun|padahal|cuma|hanya|masih\s+parah|makin\s+parah|belum|tidak|tak|gak|ga|nggak|bukan)\b",
]

POS_GRATITUDE_REGEX = re.compile("|".join(POS_GRATITUDE_PATTERNS), re.IGNORECASE)
POS_HELPER_REGEX = re.compile("|".join(POS_HELPER_OR_RELIEF_PATTERNS), re.IGNORECASE)
POS_SARCASM_BLOCK_REGEX = re.compile("|".join(POS_SARCASM_BLOCK_PATTERNS), re.IGNORECASE)


def get_mbert_id2label(
    mbert_model: Any, default: dict[int, str] | None = None
) -> dict[int, str]:
    """Ambil pemetaan id2label secara dinamis dari konfigurasi model mBERT."""
    fallback = dict(default or DEFAULT_ID2LABEL)
    config = getattr(mbert_model, "config", None)
    raw_map = getattr(config, "id2label", None)
    if not isinstance(raw_map, dict) or not raw_map:
        return fallback
    parsed: dict[int, str] = {}
    for k, v in raw_map.items():
        try:
            parsed[int(k)] = str(v)
        except (TypeError, ValueError):
            continue
    return parsed if len(parsed) == 3 else fallback


def apply_context_guard(
    text: str,
    pred_label: str,
    probs: dict[str, float],
    guard_regex: re.Pattern[str] = GUARD_REGEX,
) -> tuple[str, dict[str, float], dict[str, Any]]:
    """
    Terapkan Bi-Directional Context Guard pada inferensi Live Testing:

    1. Prioritas 1 (Negative / Sarcasm Guard): aktif bila ditemukan pola negasi pemadaman,
       gejala fisik, emosi/emoji negatif, atau sarkasme -> koreksi ke 'Negatif' (>= 0.85).
    2. Prioritas 2 (Positive Appreciation Guard): hanya aktif bila TIDAK ada pola negatif/sarkasme
       maupun target sindiran politik, namun mengandung ungkapan terima kasih/apresiasi tulus
       kepada petugas pemadam/relawan atau pemulihan (api padam/hujan/udara bersih) -> koreksi ke 'Positif' (>= 0.85).
    """
    clean = str(text or "")
    base_probs = {lbl: float(probs.get(lbl, 0.0)) for lbl in LABEL_ORDER}
    veto_triggered = bool(guard_regex.search(clean))

    # Prioritas 1: Negative / Sarcasm Guard
    if veto_triggered and pred_label != "Negatif":
        target_neg = min(
            1.0, max(0.85, base_probs["Negatif"] + base_probs["Positif"])
        )
        adjusted_probs = {
            "Positif": 0.0,
            "Netral": max(0.0, 1.0 - target_neg),
            "Negatif": target_neg,
        }
        return (
            "Negatif",
            adjusted_probs,
            {
                "veto_triggered": True,
                "positive_guard_triggered": False,
                "guard_type": "negative_sarcasm",
                "overridden": True,
                "raw_label": pred_label,
                "raw_probs": base_probs,
            },
        )

    # Prioritas 2: Positive Appreciation Guard (hanya jika bebas dari sinyal negatif/sarkasme)
    pos_guard_triggered = (
        (not veto_triggered)
        and bool(POS_GRATITUDE_REGEX.search(clean))
        and bool(POS_HELPER_REGEX.search(clean))
        and (not bool(POS_SARCASM_BLOCK_REGEX.search(clean)))
    )
    if pos_guard_triggered and pred_label != "Positif":
        target_pos = min(
            1.0, max(0.85, base_probs["Positif"] + base_probs["Negatif"])
        )
        adjusted_probs = {
            "Positif": target_pos,
            "Netral": max(0.0, 1.0 - target_pos),
            "Negatif": 0.0,
        }
        return (
            "Positif",
            adjusted_probs,
            {
                "veto_triggered": False,
                "positive_guard_triggered": True,
                "guard_type": "positive_appreciation",
                "overridden": True,
                "raw_label": pred_label,
                "raw_probs": base_probs,
            },
        )

    return (
        pred_label,
        base_probs,
        {
            "veto_triggered": veto_triggered,
            "positive_guard_triggered": pos_guard_triggered,
            "guard_type": None,
            "overridden": False,
            "raw_label": pred_label,
            "raw_probs": base_probs,
        },
    )


def combine_weighted_probabilities(
    weighted_components: list[tuple[dict[str, float], float]],
) -> tuple[str, dict[str, float]]:
    """
    Gabungkan beberapa distribusi probabilitas kelas dengan bobot positif dan
    kembalikan (label_teratas, distribusi_ternormalisasi).
    """
    combined = {lbl: 0.0 for lbl in LABEL_ORDER}
    total_w = 0.0
    for prob_dict, weight in weighted_components:
        w = max(0.0, float(weight))
        if w <= 0.0 or not prob_dict:
            continue
        total_w += w
        for lbl in LABEL_ORDER:
            combined[lbl] += w * max(0.0, float(prob_dict.get(lbl, 0.0)))

    total_mass = sum(combined.values())
    if total_w <= 0.0 or total_mass <= 0.0:
        uniform = {lbl: 1.0 / len(LABEL_ORDER) for lbl in LABEL_ORDER}
        return "Netral", uniform

    normalized = {lbl: combined[lbl] / total_mass for lbl in LABEL_ORDER}
    best_label = max(LABEL_ORDER, key=lambda lbl: normalized[lbl])
    return best_label, normalized


def filter_corpus_by_query(
    df: pd.DataFrame, search_query: str, text_col: str = "clean_text"
) -> pd.DataFrame:
    """Saring DataFrame secara aman (regex=False) berdasarkan kata kunci teks."""
    if df.empty or not search_query:
        return df
    if text_col not in df.columns:
        return df.iloc[0:0]
    mask = (
        df[text_col]
        .fillna("")
        .astype(str)
        .str.contains(str(search_query), case=False, na=False, regex=False)
    )
    return df[mask]


def build_corpus_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Hitung ringkasan statistik korpus secara dinamis dari DataFrame."""
    if df.empty:
        return {
            "total": 0,
            "lang_counts": {},
            "sentiment_counts": {},
            "organic_count": 0,
            "synthetic_count": 0,
            "classes": [],
        }

    lang_counts = (
        df["detected_lang"].fillna("unknown").astype(str).value_counts().to_dict()
        if "detected_lang" in df.columns
        else {}
    )
    sentiment_counts = (
        df["label"].fillna("unknown").astype(str).value_counts().to_dict()
        if "label" in df.columns
        else {}
    )
    if "id_str" in df.columns:
        organic_count = int(df["id_str"].notna().sum())
        synthetic_count = int(df["id_str"].isna().sum())
    else:
        organic_count = int(len(df))
        synthetic_count = 0

    classes = [c for c in LABEL_ORDER if c in sentiment_counts] + [
        c for c in sentiment_counts if c not in LABEL_ORDER
    ]
    return {
        "total": int(len(df)),
        "lang_counts": {k: int(v) for k, v in lang_counts.items()},
        "sentiment_counts": {k: int(v) for k, v in sentiment_counts.items()},
        "organic_count": organic_count,
        "synthetic_count": synthetic_count,
        "classes": classes,
    }


def build_benchmark_dataframe(
    svm_metrics: dict[str, Any] | None,
    mbert_metrics: dict[str, Any] | None,
    comp_data: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """
    Susun tabel komparasi metrik lengkap (Akurasi, Precision Macro, Recall Macro,
    Macro F1-Score, Margin Delta F1) untuk halaman Evaluasi Kinerja Model.
    """
    rows: list[dict[str, Any]] = []
    subset_keys = ["Overall", "id", "ms", "en"]

    if svm_metrics and mbert_metrics:
        for key in subset_keys:
            if key not in svm_metrics or key not in mbert_metrics:
                continue
            s = svm_metrics[key]
            m = mbert_metrics[key]
            delta_f1 = (m["f1_macro"] - s["f1_macro"]) * 100.0
            rows.append(
                {
                    "Subset Evaluasi": m["subset"],
                    "Model": "Baseline Linear SVM (TF-IDF)",
                    "Akurasi": f"{s['accuracy'] * 100:.2f}%",
                    "Precision Macro": f"{s['precision_macro'] * 100:.2f}%",
                    "Recall Macro": f"{s['recall_macro'] * 100:.2f}%",
                    "Macro F1-Score": f"{s['f1_macro'] * 100:.2f}%",
                    "Margin F1 vs Baseline": "-",
                }
            )
            rows.append(
                {
                    "Subset Evaluasi": m["subset"],
                    "Model": "Multilingual BERT (Ours)",
                    "Akurasi": f"{m['accuracy'] * 100:.2f}%",
                    "Precision Macro": f"{m['precision_macro'] * 100:.2f}%",
                    "Recall Macro": f"{m['recall_macro'] * 100:.2f}%",
                    "Macro F1-Score": f"{m['f1_macro'] * 100:.2f}%",
                    "Margin F1 vs Baseline": (
                        f"+{delta_f1:.2f}%" if delta_f1 >= 0 else f"{delta_f1:.2f}%"
                    ),
                }
            )
        return pd.DataFrame(rows)

    if comp_data:
        for row in comp_data:
            rows.append(
                {
                    "Subset Evaluasi": row["subset"],
                    "Model": "Baseline Linear SVM (TF-IDF)",
                    "Akurasi": f"{row['svm_accuracy'] * 100:.2f}%",
                    "Precision Macro": "-",
                    "Recall Macro": "-",
                    "Macro F1-Score": f"{row['svm_macro_f1'] * 100:.2f}%",
                    "Margin F1 vs Baseline": "-",
                }
            )
            rows.append(
                {
                    "Subset Evaluasi": row["subset"],
                    "Model": "Multilingual BERT (Ours)",
                    "Akurasi": f"{row['mbert_accuracy'] * 100:.2f}%",
                    "Precision Macro": "-",
                    "Recall Macro": "-",
                    "Macro F1-Score": f"{row['mbert_macro_f1'] * 100:.2f}%",
                    "Margin F1 vs Baseline": (
                        f"+{row['delta_f1']:.2f}%"
                        if row["delta_f1"] >= 0
                        else f"{row['delta_f1']:.2f}%"
                    ),
                }
            )
        return pd.DataFrame(rows)

    if svm_metrics:
        for key in subset_keys:
            if key not in svm_metrics:
                continue
            v = svm_metrics[key]
            rows.append(
                {
                    "Subset Evaluasi": v["subset"],
                    "Model": "Baseline Linear SVM (TF-IDF)",
                    "Akurasi": f"{v['accuracy'] * 100:.2f}%",
                    "Precision Macro": f"{v['precision_macro'] * 100:.2f}%",
                    "Recall Macro": f"{v['recall_macro'] * 100:.2f}%",
                    "Macro F1-Score": f"{v['f1_macro'] * 100:.2f}%",
                    "Margin F1 vs Baseline": "-",
                }
            )
    return pd.DataFrame(rows)


def build_per_class_dataframe(
    metrics_dict: dict[str, Any] | None, subset_key: str = "Overall"
) -> pd.DataFrame:
    """Bangun tabel metrik per-kelas (Classification Report) untuk subset terpilih."""
    if not metrics_dict or subset_key not in metrics_dict:
        return pd.DataFrame()
    per_class = metrics_dict[subset_key].get("per_class", {})
    rows = []
    for lbl in LABEL_ORDER:
        if lbl not in per_class:
            continue
        m = per_class[lbl]
        rows.append(
            {
                "Kelas Sentimen": lbl,
                "Precision": f"{m['precision'] * 100:.2f}%",
                "Recall": f"{m['recall'] * 100:.2f}%",
                "F1-Score": f"{m['f1'] * 100:.2f}%",
            }
        )
    return pd.DataFrame(rows)


def _eval_slice(y_true: pd.Series, y_pred: pd.Series, active_labels: list[str] | None = None) -> dict[str, float]:
    labels_to_use = active_labels or sorted(list(set(y_true) | set(y_pred)))
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=labels_to_use, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=labels_to_use, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels_to_use, average="macro", zero_division=0)
        ),
    }


def compute_slice_metrics_from_predictions(df_comp: pd.DataFrame) -> pd.DataFrame:
    """
    Hitung evaluasi berbasis irisan (Slice-Based Analysis) dari test_predictions_compared.csv:
    Keseluruhan, Organik vs Sintetis, serta masing-masing bahasa pada slice Organik,
    lengkap dengan dukungan per-kelas dan peringatan sampel minoritas < 10.
    """
    if df_comp.empty or "true_label" not in df_comp.columns:
        return pd.DataFrame()

    df = df_comp.copy()
    is_org = df["id_str"].notna() if "id_str" in df.columns else pd.Series(True, index=df.index)
    has_lang = "detected_lang" in df.columns

    slices: list[tuple[str, pd.DataFrame, list[str]]] = [
        ("Keseluruhan Test Set", df, LABEL_ORDER),
        ("Slice Organik (Cuitan Asli X)", df[is_org], LABEL_ORDER),
        ("Slice Sintetis (Bank Positif)", df[~is_org], ["Positif"]),
    ]
    if has_lang:
        slices.extend(
            [
                ("Organik - Bahasa Indonesia (id)", df[is_org & (df["detected_lang"] == "id")], LABEL_ORDER),
                ("Organik - Bahasa Melayu (ms)", df[is_org & (df["detected_lang"] == "ms")], LABEL_ORDER),
                ("Organik - Bahasa Inggris (en)", df[is_org & (df["detected_lang"] == "en")], LABEL_ORDER),
            ]
        )

    rows = []
    for name, sub, active_lbls in slices:
        if sub.empty:
            continue
        vc = sub["true_label"].value_counts().to_dict()
        n_neg = int(vc.get("Negatif", 0))
        n_net = int(vc.get("Netral", 0))
        n_pos = int(vc.get("Positif", 0))
        low_classes = [f"{lbl}={int(vc.get(lbl, 0))}" for lbl in active_lbls if int(vc.get(lbl, 0)) < 10]
        note = (
            f"Sampel minim ({', '.join(low_classes)}) - varians Macro-F1 tinggi"
            if low_classes
            else "Memadai (>=10/kelas aktif)"
        )
        row: dict[str, Any] = {
            "Irisan Evaluasi (Slice)": name,
            "Jumlah Sampel": int(len(sub)),
            "Dukungan (Neg/Net/Pos)": f"{n_neg}/{n_net}/{n_pos}",
            "Catatan Validitas": note,
        }
        if "pred_mbert" in sub.columns:
            m = _eval_slice(sub["true_label"], sub["pred_mbert"], active_lbls)
            row["Akurasi mBERT"] = f"{m['accuracy'] * 100:.2f}%"
            row["Macro-F1 mBERT"] = f"{m['f1_macro'] * 100:.2f}%"
        if "pred_svm" in sub.columns:
            s = _eval_slice(sub["true_label"], sub["pred_svm"], active_lbls)
            row["Akurasi SVM"] = f"{s['accuracy'] * 100:.2f}%"
            row["Macro-F1 SVM"] = f"{s['f1_macro'] * 100:.2f}%"
        rows.append(row)

    return pd.DataFrame(rows)


def filter_error_predictions(
    df_comp: pd.DataFrame,
    error_mode: str = "Salah di Salah Satu / Keduanya",
    lang_filter: str = "Semua",
    origin_filter: str = "Semua",
    true_filter: str = "Semua",
    search_query: str = "",
) -> pd.DataFrame:
    """Saring data test_predictions_compared.csv untuk Error Analysis Explorer."""
    if df_comp.empty:
        return df_comp

    df = df_comp.copy()
    if "asal_data" not in df.columns:
        if "id_str" in df.columns:
            df["asal_data"] = np.where(df["id_str"].notna(), "Organik", "Sintetis")
        else:
            df["asal_data"] = "Organik"

    if lang_filter != "Semua" and "detected_lang" in df.columns:
        df = df[df["detected_lang"] == lang_filter]
    if origin_filter != "Semua":
        df = df[df["asal_data"] == origin_filter]
    if true_filter != "Semua" and "true_label" in df.columns:
        df = df[df["true_label"] == true_filter]

    has_mbert = "pred_mbert" in df.columns
    has_svm = "pred_svm" in df.columns

    if has_mbert and has_svm:
        m_wrong = df["pred_mbert"] != df["true_label"]
        s_wrong = df["pred_svm"] != df["true_label"]
        if error_mode == "Salah di Salah Satu / Keduanya":
            df = df[m_wrong | s_wrong]
        elif error_mode == "mBERT Salah":
            df = df[m_wrong]
        elif error_mode == "SVM Salah":
            df = df[s_wrong]
        elif error_mode == "Keduanya Salah":
            df = df[m_wrong & s_wrong]
        elif error_mode == "mBERT Benar & SVM Salah":
            df = df[(~m_wrong) & s_wrong]
        elif error_mode == "SVM Benar & mBERT Salah":
            df = df[m_wrong & (~s_wrong)]
    elif has_mbert and error_mode == "mBERT Salah":
        df = df[df["pred_mbert"] != df["true_label"]]
    elif has_svm and error_mode == "SVM Salah":
        df = df[df["pred_svm"] != df["true_label"]]

    if search_query:
        df = filter_corpus_by_query(df, search_query, text_col="clean_text")

    return df


TOPIC_PATTERNS: list[tuple[str, str]] = [
    (
        "Kondisi Kebakaran & Lingkungan",
        r"\b(?:karhutla|kebakaran|hotspot\w*|titik\s*(?:api|panas)|bmkg|hektar\w*|hectare\w*|orangutan\w*|habitat|wildfire\w*|forest\s*fire\w*|kalimantan|sumat\w*|riau|bromo|borneo|el\s*nino|peatland|gambut)\b",
    ),
    (
        "Dampak Kesehatan, Cuaca, & Aktivitas",
        r"\b(?:ispa|batuk|sesak|tekak|sakit|mask\w*|n95|purifier|sekolah|school|hujan|rain\w*|langit|sky|skies|udara|air\s+quality|ipu|ispu|psi|aqi|kabus|sejuk|panas|jog\w*|cycl\w*|breathe|breathing|throat|chok\w*|mata|pedih|perit)\b",
    ),
    (
        "Pemerintah, Kebijakan, & Korporasi",
        r"\b(?:pemerintah\w*|presiden\w*|prabowo|jokowi|anwar|menteri|minister|dpr|govt|government|kerajaan|policy|law|act|legal|sue|embassy|bnpb|bpbd|tni|polri|pejabat|rezim|negara|korporasi|company|companies|sawit|palm\s+oil)\b",
    ),
    (
        "Pemadam, Relawan, & Solidaritas",
        r"\b(?:damkar|pemadam\w*|bomba|firefighter\w*|relawan|volunteer\w*|donasi|donat\w*|bantuan|aid|rescue\w*|doa\w*|pray\w*|manggala)\b",
    ),
]

TOPIC_STOPWORDS: set[str] = {
    "yang", "yg", "dan", "di", "ke", "dari", "pada", "untuk", "utk", "dengan", "dgn",
    "atau", "ini", "itu", "tu", "ni", "ada", "adalah", "akan", "dalam", "dlm", "juga",
    "sudah", "udah", "dah", "telah", "bisa", "boleh", "dapat", "oleh", "sebagai",
    "karena", "krn", "sebab", "agar", "supaya", "jika", "kalau", "kalo", "bila",
    "saat", "ketika", "waktu", "setelah", "sebelum", "antara", "seperti", "macam",
    "sama", "jadi", "kita", "kami", "mereka", "kalian", "saya", "aku", "gua", "gw",
    "anda", "dia", "nya", "pun", "lah", "je", "kat", "dekat", "nak", "mau", "mahu",
    "lagi", "masih", "sangat", "banget", "sekali", "terlalu", "lebih", "paling",
    "hanya", "cuma", "semua", "seluruh", "para", "tersebut", "orang", "apa", "siapa",
    "mana", "kenapa", "mengapa", "aja", "saja", "nih", "sih", "deh", "dong", "kok",
    "tuh", "yah", "ya", "the", "and", "for", "that", "this", "with", "from", "are",
    "was", "were", "have", "has", "had", "not", "but", "you", "your", "they", "their",
    "our", "out", "all", "can", "will", "just", "about", "into", "over", "after",
    "more", "still", "very", "now", "been", "being", "than", "then", "when", "what",
    "who", "how", "why", "its", "tak", "tidak", "hari", "today", "https", "http",
}


def summarize_corpus_topics(
    df: pd.DataFrame, text_col: str = "clean_text", top_k: int = 5
) -> dict[str, Any]:
    """Hitung ringkasan proporsi 4 topik utama & kata kunci dominan untuk subset korpus."""
    if df.empty or text_col not in df.columns:
        return {
            "total": 0,
            "dominant_sentiment": "-",
            "dominant_sentiment_pct": 0.0,
            "topics": [],
            "top_keywords": [],
        }

    total = int(len(df))
    texts = df[text_col].fillna("").astype(str).str.lower()

    # Sentimen dominan
    if "label" in df.columns and not df["label"].dropna().empty:
        vc = df["label"].value_counts()
        dom_sent = str(vc.index[0])
        dom_pct = float(vc.iloc[0] / total * 100.0)
    else:
        dom_sent = "-"
        dom_pct = 0.0

    # Hitung persentase 4 topik utama
    topics: list[dict[str, Any]] = []
    for name, pat in TOPIC_PATTERNS:
        cnt = int(texts.str.contains(pat, regex=True).sum())
        topics.append(
            {
                "Topik": name,
                "Jumlah": cnt,
                "Persentase": round(cnt / total * 100.0, 1),
            }
        )
    topics.sort(key=lambda r: r["Persentase"], reverse=True)

    # Top-k kata kunci (panjang >= 3, bukan angka murni, bukan stopword)
    word_counts: dict[str, int] = {}
    for line in texts:
        for token in re.findall(r"[a-zA-Z]{3,}", line):
            if token in TOPIC_STOPWORDS:
                continue
            word_counts[token] = word_counts.get(token, 0) + 1
    top_keywords = [
        w for w, _ in sorted(word_counts.items(), key=lambda x: x[1], reverse=True)[:top_k]
    ]

    return {
        "total": total,
        "dominant_sentiment": dom_sent,
        "dominant_sentiment_pct": round(dom_pct, 1),
        "topics": topics,
        "top_keywords": top_keywords,
    }
