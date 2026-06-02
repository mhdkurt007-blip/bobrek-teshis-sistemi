import streamlit as pd
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sqlite3
from datetime import datetime

# 1. VERİTABANI BAŞLATMA (Rapor 4 & 5 ile Tam Uyumlu)
def init_db():
    conn = sqlite3.connect('bobrek_analizleri.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analiz_verileri (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            zaman_damgasi TEXT,
            yas REAL,
            bmi REAL,
            serum_kreatinin REAL,
            bun REAL,
            albumin REAL,
            sistolik_tansiyon REAL,
            tahmin_sonucu TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# 2. MODEL VE SCALER YÜKLEME (Bellek Optimizasyonu Dahil)
@st.cache_resource
def load_assets():
    # Raporlarınızda belirtilen dosya isimleri kullanılmıştır
    model = joblib.load('demo_bobrek_modeli.pkl')
    scaler = joblib.load('veri_olcekleyici.pkl')
    return model, scaler

try:
    model, scaler = load_assets()
except Exception as e:
    st.error(f"Model dosyaları yüklenirken hata oluştu! Lütfen klasörünüzü kontrol edin. Hata: {e}")
# Arayüz Başlıkları
st.set_page_config(page_title="Böbrek Hastalıkları Risk Sınıflandırma", layout="centered")
st.title("🏥 Kronik Böbrek Hastalığı (CKD) Erken Teşhis Sistemi")
st.write("Lütfen hastaya ait güncel tahlil ve demografik verileri giriniz.")

# Form Yapısı ve Katı Sınırlandırmalar (Edge-Case Kontrolleri)
with st.form(key='bobrek_formu'):
    st.subheader("Hasta Tahlil Bilgileri")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Yaş", min_value=0, max_value=120, value=45, step=1)
        bmi = st.number_input("Vücut Kitle İndeksi (BMI)", min_value=10.0, max_value=60.0, value=24.5, step=0.1)
        bp_systolic = st.number_input("Sistolik Kan Basıncı (Büyük Tansiyon)", min_value=50, max_value=250, value=120, step=1)
        
    with col2:
        # Rapor 4 ve 5'te belirtilen 15'ten büyük kreatinin kontrolü buraya entegre edilmiştir
        serum_creatinine = st.number_input("Serum Kreatinin (mg/dL)", min_value=0.0, max_value=15.0, value=1.2, step=0.1)
        blood_urea_nitrogen = st.number_input("Kan Üre Azotu (BUN) (mg/dL)", min_value=1.0, max_value=200.0, value=20.0, step=0.1)
        albumin_serum = st.number_input("Serum Albümin (g/dL)", min_value=0.0, max_value=6.0, value=4.0, step=0.1)

    submit_button = st.form_submit_button(label='Risk Analizi Yap')
if submit_button:
    # 1. Giriş Verilerini Model Formatına Getirme (Colab'deki feature sırasıyla birebir aynı olmalı)
    girdi_verisi = pd.DataFrame([{
        'age': age,
        'bmi': bmi,
        'serum_creatinine': serum_creatinine,
        'blood_urea_nitrogen': blood_urea_nitrogen,
        'albumin_serum': albumin_serum,
        'bp_systolic': bp_systolic
    }])
    
    try:
        # 2. Verileri Ölçekleme (Scaling)
        girdi_olcekli = scaler.transform(girdi_verisi)
        
        # 3. Model Tahmini
        tahmin = model.predict(girdi_olcekli)[0]
        # Eğer model olasılık veriyorsa risk yüzdesini de alabiliriz
        tahmin_olasilik = model.predict_proba(girdi_olcekli)[0][1] * 100
        
        # Sonucu Etiketleme
        durum_metni = "Kronik Böbrek Hastalığı Riski Yüksek (Hasta)" if tahmin == 1 else "Sağlıklı / Risk Düşük"
        
        # 4. Veritabanına Loglama (Rapor 4 & 5 Maddesi)
        conn = sqlite3.connect('bobrek_analizleri.db')
        cursor = conn.cursor()
        zaman = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute('''
            INSERT INTO analiz_verileri (zaman_damgasi, yas, bmi, serum_kreatinin, bun, albumin, sistolik_tansiyon, tahmin_sonucu)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (zaman, age, bmi, serum_creatinine, blood_urea_nitrogen, albumin_serum, bp_systolic, durum_metni))
        conn.commit()
        conn.close()
        
        # 5. Ekrana Sonuçları Basma
        st.success("Analiz Başarıyla Tamamlandı ve Veritabanına Kaydedildi!")
        
        if tahmin == 1:
            st.error(f"🚨 Sonuç: {durum_metni}")
            st.warning(f"Hesaplanan Risk Oranı: %{tahmin_olasilik:.2f}")
        else:
            st.success(f"✅ Sonuç: {durum_metni}")
            st.info(f"Hesaplanan Risk Oranı: %{tahmin_olasilik:.2f}")
            
    except Exception as e:
        st.error(f"Hesaplama sırasında bir hata meydana geldi: {e}")

# Veritabanı Kayıtlarını Gösterme Kısmı (Hocaların test etmesi için harika bir ispat alanı)
if st.checkbox("Geçmiş Analiz Kayıtlarını Göster (SQLite Logları)"):
    st.subheader("Veritabanı Günlükleri")
    conn = sqlite3.connect('bobrek_analizleri.db')
    df_logs = pd.read_sql_query("SELECT * FROM analiz_verileri ORDER BY id DESC", conn)
    conn.close()
    if not df_logs.empty:
        st.dataframe(df_logs)
    else:
        st.write("Henüz kaydedilmiş bir analiz bulunmuyor.")
        