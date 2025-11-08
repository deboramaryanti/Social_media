import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Prediksi Social Media TikTok", layout="wide")
st.title("Prediksi Social Media TikTok")

# === 1️⃣ Upload Data ===
uploaded_file = st.file_uploader("Upload CSV TikTok - Video", type=['csv'])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Data berhasil dimuat!")

    # Preprocessing
    df['Post time'] = pd.to_datetime(df['Post time'])
    df['day_name'] = df['Post time'].dt.day_name()
    df['hour'] = df['Post time'].dt.hour
    df['month_name'] = df['Post time'].dt.strftime('%B')
    df['Total Engagement'] = df['Likes'] + df['Comments'] + df['Shares']
    df['Engagement Rate (%)'] = (df['Total Engagement'] / df['Video views']) * 100

    order_day = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    df['day_name'] = pd.Categorical(df['day_name'], categories=order_day, ordered=True)

    # Tabel semua data
    st.subheader("Data Upload")
    st.dataframe(df[['Topic','SubTopic','day_name','hour','Total Engagement','Engagement Rate (%)']])

    # === 2️⃣ Rekomendasi Topik ===
    st.subheader("Rekomendasi Topik")
    best_topic = df.groupby(['Topic','SubTopic'])[['Total Engagement','Engagement Rate (%)']].mean().sort_values(
        'Engagement Rate (%)', ascending=False
    ).reset_index().iloc[0]

    st.markdown(
        f"Berdasarkan rata-rata engagement rate dan total engagement, topik yang direkomendasikan adalah **{best_topic['Topic']} — {best_topic['SubTopic']}**. Dengan detail informasi sebagai berikut:"
    )

    # Tabel rekomendasi topik terbaik
    best_topic_table = df[
        (df['Topic'] == best_topic['Topic']) & 
        (df['SubTopic'] == best_topic['SubTopic'])
    ][['Topic','SubTopic','day_name','hour','Total Engagement','Engagement Rate (%)']]
    st.dataframe(best_topic_table.style.highlight_max(subset=['Engagement Rate (%)'], color='darkblue'))

    # === 3️⃣ Prediksi Engagement dari Topik dan Jam Posting ===
    st.subheader("Prediksi Engagement dari Topik dan Jam Posting")
    col1, col2, col3 = st.columns(3)
    with col1:
        topic_input = st.selectbox("Pilih Topic", df['Topic'].unique())
    with col2:
        subtopic_input = st.selectbox("Pilih SubTopic", df['SubTopic'].unique())
    with col3:
        hour_input = st.slider("Pilih Jam Posting", 0, 23, 9)
    
    selected_date = st.date_input("Pilih Tanggal")
    day_name_input = selected_date.strftime('%A')
    month_name_input = selected_date.strftime('%B')

    if st.button("Prediksi"):
        # Feature & Model
        features = ['Topic','SubTopic','day_name','month_name','hour']
        X = pd.get_dummies(df[features], drop_first=True)
        y_total = df['Total Engagement']
        y_rate = df['Engagement Rate (%)']

        X_train, X_test, y_train, y_test = train_test_split(X, y_total, test_size=0.2, random_state=42)
        X_train2, X_test2, y_train2, y_test2 = train_test_split(X, y_rate, test_size=0.2, random_state=42)

        param_grid = {'n_estimators':[100,200], 'max_depth':[5,10,15], 'min_samples_split':[2,5,10]}
        model_total = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=3, scoring='r2', n_jobs=-1).fit(X_train, y_train)
        model_rate = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=3, scoring='r2', n_jobs=-1).fit(X_train2, y_train2)

        best_total_model = model_total.best_estimator_
        best_rate_model = model_rate.best_estimator_

        # Prediksi
        test_input = pd.DataFrame({
            'Topic':[topic_input],
            'SubTopic':[subtopic_input],
            'day_name':[day_name_input],
            'month_name':[month_name_input],
            'hour':[hour_input]
        })
        test_encoded = pd.get_dummies(test_input)
        test_encoded = test_encoded.reindex(columns=X.columns, fill_value=0)

        pred_total = best_total_model.predict(test_encoded)[0]
        pred_rate = best_rate_model.predict(test_encoded)[0]

        st.markdown("### Hasil Prediksi")
        st.metric("Predicted Total Engagement", f"{pred_total:,.0f}")
        st.metric("Predicted Engagement Rate (%)", f"{pred_rate:.2f}%")

    # === 4️⃣ Best Jam Posting dari Data Upload ===
    st.subheader("⏰ Best Jam Posting dari Data Upload")
    hourly_perf = df.groupby('hour')[['Total Engagement','Engagement Rate (%)']].mean().reset_index()
    best_hours = hourly_perf.sort_values('Engagement Rate (%)', ascending=False).head(5)
    st.dataframe(best_hours.style.highlight_max(axis=0, color='darkblue'))

else:
    st.info("👆 Silakan upload file CSV terlebih dahulu.")