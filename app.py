import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.title("Spotify Unsupervised Learning Project")

st.write("### Dataset: Spotify Tracks DB")

st.write("""
Unsupervised learning — это метод машинного обучения без меток.
Мы используем его для поиска скрытых структур в данных.
""")

st.write("### Project Description")
st.write("Кластеризация треков Spotify с помощью K-Means")

df = pd.read_csv("SpotifyFeatures.csv")
st.write("### Sample Data")
st.write(df.head(10))


model = joblib.load("kmeans_model.pkl")

st.write("### Введите параметры трека")

danceability = st.slider("Danceability", 0.0, 1.0)
energy = st.slider("Energy", 0.0, 1.0)

if st.button("Predict"):
    sample = [[danceability, energy, -5, 0.05, 0.1, 0.0, 0.2, 0.9, 120]]
    result = model.predict(sample)
    st.write("Cluster:", result[0])

fig, ax = plt.subplots()
ax.scatter(df['danceability'], df['energy'])
st.pyplot(fig)