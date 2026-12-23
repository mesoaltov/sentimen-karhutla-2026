# Sistem Analisis Sentimen Multibahasa Krisis Karhutla 2026

Dashboard web interaktif (Streamlit) untuk pemetaan dan pengujian prediksi sentimen publik multibahasa (Bahasa Indonesia, Melayu, dan Inggris) terkait krisis kabut asap karhutla pada media sosial X (Twitter).

## Komponen Model
- **Model Utama:** Multilingual BERT (`bert-base-multilingual-cased`), bobot fine-tuned dihosting secara publik dan gratis pada Hugging Face Model Hub (`altov/mbert-karhutla-2026`) dan dimuat secara otomatis (*lazy load*) saat pengujian langsung.
- **Model Pembanding (Baseline):** TF-IDF (N-gram 1-2, 5.000 fitur) + Calibrated Linear SVM (`C=1.0`, `class_weight='balanced'`).

## Cara Menjalankan di Streamlit Community Cloud
1. Unggah seluruh isi folder ini ke repositori publik GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan klik **Create app**.
3. Pilih repositori GitHub tersebut dengan berkas utama `app.py`, lalu klik **Deploy**.
4. (Opsional) Jika nama Model Repo Hugging Face berbeda dari default `altov/mbert-karhutla-2026`, atur variabel environment `MBERT_HF_REPO` di pengaturan *Secrets* Streamlit Cloud.
