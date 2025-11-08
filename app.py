import streamlit as st

st.set_page_config(page_title="Social Media Prediction App", layout="wide")

# Sidebar untuk navigasi halaman
page = st.sidebar.selectbox("Pilih Halaman", ["Prediksi Otomatis", "Prediksi Manual"])

if page == "Prediksi Otomatis":
    from topicrec import run_automatic
    run_automatic()
elif page == "Prediksi Manual":
    from topicpred import run_manual
    run_manual()
