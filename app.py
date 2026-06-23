import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

st.title("🎯 Aplikasi Estimasi Penjualan Superstore (ANN)")
st.write("Aplikasi ini menggunakan model Artificial Neural Network (ANN) untuk memprediksi nilai Sales secara interaktif.")

# Load model dan pemroses data
model = tf.keras.models.load_model('model_ann_sales.h5')
with open('scaler_sales.pkl', 'rb') as f: scaler = pickle.load(f)
with open('encoder_sales.pkl', 'rb') as f: encoder = pickle.load(f)

# Form Input Pengguna
st.subheader("Masukkan Parameter Transaksi:")
ship_mode = st.selectbox("Ship Mode", ['Second Class', 'Standard Class', 'First Class', 'Same Day'])
segment = st.selectbox("Segment", ['Consumer', 'Corporate', 'Home Office'])
region = st.selectbox("Region", ['South', 'West', 'Central', 'East'])
category = st.selectbox("Category", ['Furniture', 'Office Supplies', 'Technology'])
sub_category = st.selectbox("Sub-Category", ['Bookcases', 'Chairs', 'Labels', 'Tables', 'Storage', 'Art', 'Phones', 'Binders', 'Paper'])

if st.button("Hitung Prediksi Sales"):
    # Membuat DataFrame dari input
    input_data = pd.DataFrame([[ship_mode, segment, region, category, sub_category]], 
                              columns=['Ship Mode', 'Segment', 'Region', 'Category', 'Sub-Category'])
    
    # Preprocessing input (Encoding & Scaling)
    scaled_input = scaler.transform(encoder.transform(input_data))
    
    # Prediksi & balikkan dari skala log menggunakan expm1
    pred_log = model.predict(scaled_input)[0][0]
    pred_asli = np.expm1(pred_log)
    
    # Tampilkan hasil
    st.success(f"Estimasi Nilai Penjualan: ${pred_asli:.2f}")