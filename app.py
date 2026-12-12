from pathlib import Path
import re
import numpy as np
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
CLASSES = ["alt.atheism", "comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware", "comp.windows.x", "misc.forsale", "rec.autos", "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey", "sci.crypt", "sci.electronics", "sci.med", "sci.space", "soc.religion.christian", "talk.politics.guns", "talk.politics.mideast", "talk.politics.misc", "talk.religion.misc"]

@st.cache_resource
def model_yukle():
    return tf.keras.models.load_model(ROOT / "text_classification_lstm.keras", compile=False)

def temizle(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text)).strip()

st.set_page_config(page_title="Haber Konusu Tahmini", page_icon="📰")
st.title("Haber Metni Konu Siniflandirma")
st.write("Egitilmis LSTM metni 20 Newsgroups konu basligindan birine ayirir.")
text = st.text_area("Ingilizce haber metni", height=200, placeholder="Siniflandirilacak metni buraya yaz...")
if st.button("Konuyu tahmin et", type="primary"):
    if not text.strip():
        st.warning("Once bir metin gir.")
    else:
        probs = model_yukle().predict(np.asarray([temizle(text)], dtype=str), verbose=0)[0]
        order = np.argsort(probs)[::-1][:5]
        st.subheader(f"Tahmin: {CLASSES[int(order[0])]}  (%{probs[order[0]] * 100:.1f})")
        st.bar_chart({CLASSES[int(i)]: float(probs[i]) for i in order})
        st.caption("Bu proje 20 sinifli haber veri kumesiyle egitilmistir; guven puani dogru cevap garantisi degildir.")
