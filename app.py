import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Model saha labels load karanna
model = tf.keras.models.load_model('waste_model.keras')
with open('class_names.json', 'r') as f:
    class_indices = json.load(f)
    # Reverse the dictionary to map index to class name
    class_names = {v: k for k, v in class_indices.items()}

st.title("♻️ Smart Waste Classification System")
st.write("Upload an image to classify the waste material.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Waste', use_container_width=True)
    
    # Preprocessing
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Prediction
    predictions = model.predict(img_array)
    predicted_idx = np.argmax(predictions)
    predicted_class = class_names[predicted_idx]
    confidence = np.max(predictions)
    
    # Results display
    st.write(f"### Predicted Class: {predicted_class}")
    st.write(f"### Confidence: {confidence*100:.2f}%")
    
    # Probabilities bar chart
    st.write("### Probabilities for all classes:")
    st.bar_chart(predictions[0])