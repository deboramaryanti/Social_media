import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor

# === 1️⃣ Load Data ===
st.set_page_config(page_title="Prediksi Topik & Jam Posting Ideal", layout="wide")
st.title("Social Media Tiktok Performance Prediction App")

uploaded_file = st.file_uploader("Tiktok - Video.csv", type=['csv'])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Data berhasil dimuat!")

    # === 2️⃣ Preprocessing ===
    df['Post time'] = pd.to_datetime(df['Post time'])
    df['day_name'] = df['Post time'].dt.day_name()
    df['month_name'] = df['Post time'].dt.strftime('%B')
    df['hour'] = df['Post time'].dt.hour
    df['Total Engagement'] = df['Likes'] + df['Comments'] + df['Shares']
    df['Engagement Rate (%)'] = (df['Total Engagement'] / df['Video views']) * 100

    # Urutan kategori
    order_day = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    df['day_name'] = pd.Categorical(df['day_name'], categories=order_day, ordered=True)

    # === 3️⃣ Feature Engineering ===
    features = ['Topic', 'SubTopic', 'day_name', 'month_name', 'hour']
    X = pd.get_dummies(df[features], drop_first=True)
    y1 = df['Total Engagement']
    y2 = df['Engagement Rate (%)']

    # Split data
    X_train, X_test, y1_train, y1_test = train_test_split(X, y1, test_size=0.2, random_state=42)
    X_train2, X_test2, y2_train, y2_test = train_test_split(X, y2, test_size=0.2, random_state=42)

    # === 4️⃣ Model Training dengan Hyperparameter Tuning ===
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [5, 10, 15],
        'min_samples_split': [2, 5, 10]
    }

    model1 = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid, cv=3, scoring='r2', n_jobs=-1
    ).fit(X_train, y1_train)

    model2 = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid, cv=3, scoring='r2', n_jobs=-1
    ).fit(X_train2, y2_train)

    best_model_eng = model1.best_estimator_
    best_model_rate = model2.best_estimator_

    st.sidebar.success("✅ Model berhasil dilatih!")

    # === 5️⃣ User Input ===
    st.subheader("Prediksi Topik dan Jam Posting Ideal")
    col1, col2, col3 = st.columns(3)

    with col1:
        topic = st.selectbox("Pilih Topik", df['Topic'].unique())
    with col2:
        subtopic = st.selectbox("Pilih SubTopic", df['SubTopic'].unique())
    with col3:
        day_name = st.selectbox("Pilih Hari", order_day)

    month_name = st.selectbox("Pilih Bulan", sorted(df['month_name'].unique()))
    hour = st.slider("Pilih Jam Posting (0-23)", 0, 23, 9)

    # === 6️⃣ Prediksi Individual berdasarkan input user ===
    test_input = pd.DataFrame({
        'Topic': [topic],
        'SubTopic': [subtopic],
        'day_name': [day_name],
        'month_name': [month_name],
        'hour': [hour]
    })

    test_encoded = pd.get_dummies(test_input)
    test_encoded = test_encoded.reindex(columns=X.columns, fill_value=0)

    pred_total = best_model_eng.predict(test_encoded)[0]
    pred_rate = best_model_rate.predict(test_encoded)[0]

    st.markdown(f"### 💡 Prediksi Hasil untuk {topic} — {subtopic}")
    st.metric("Predicted Total Engagement", f"{pred_total:,.0f}")
    st.metric("Predicted Engagement Rate (%)", f"{pred_rate:.2f}%")

    # === 6️⃣a Prediksi 3 Bulan Berikutnya ===
    st.subheader("🔮 Prediksi 3 Bulan Berikutnya Setelah Oktober")

    # Buat daftar bulan berikutnya
    months_next = ['November', 'December', 'January']
    pred_future = []

    for m in months_next:
        for d in order_day:
            for h in range(0, 24):  # prediksi tiap jam
                row = pd.DataFrame({
                    'Topic': [topic],
                    'SubTopic': [subtopic],
                    'day_name': [d],
                    'month_name': [m],
                    'hour': [h]
                })
                row_encoded = pd.get_dummies(row)
                row_encoded = row_encoded.reindex(columns=X.columns, fill_value=0)

                pred_total_h = best_model_eng.predict(row_encoded)[0]
                pred_rate_h = best_model_rate.predict(row_encoded)[0]

                pred_future.append({
                    'Month': m,
                    'Day': d,
                    'Hour': h,
                    'Predicted Total Engagement': pred_total_h,
                    'Predicted Engagement Rate (%)': pred_rate_h
                })

    df_future = pd.DataFrame(pred_future)

    # Tampilkan prediksi summary per bulan (rata-rata)
    monthly_summary = (
        df_future.groupby('Month')[['Predicted Total Engagement', 'Predicted Engagement Rate (%)']]
        .mean()
        .reset_index()
    )

    st.dataframe(monthly_summary.style.format({
        'Predicted Total Engagement': '{:,.0f}',
        'Predicted Engagement Rate (%)': '{:.2f}%'
    }))


    # === 7️⃣ Jam Posting Ideal ===
    st.subheader("⏰ Rekomendasi Jam Posting Terbaik (berdasarkan data historis)")

    hourly_perf = (
        df.groupby('hour')[['Total Engagement', 'Engagement Rate (%)']]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=hourly_perf, x='hour', y='Engagement Rate (%)', marker='o', label='Engagement Rate (%)')
    sns.lineplot(data=hourly_perf, x='hour', y='Total Engagement', marker='s', label='Total Engagement')
    plt.title('Rata-rata Engagement per Jam Posting')
    plt.xlabel('Jam Posting')
    plt.ylabel('Rata-rata Nilai')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    st.pyplot(fig)

    best_hours = hourly_perf.sort_values('Engagement Rate (%)', ascending=False).head(5)
    st.dataframe(best_hours.style.highlight_max(axis=0, color='lightgreen'))
else:
    st.info("👆 Silakan upload file CSV terlebih dahulu untuk mulai analisis.")
