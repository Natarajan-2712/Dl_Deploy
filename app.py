# 1. Import Libraries 
 
import streamlit as st 
import tensorflow as tf 
import numpy as np 
from PIL import Image, ImageOps 
 
 
# 2. Load Trained CNN Model 
 
model = tf.keras.models.load_model("mnist_cnn.keras") 
 
 
# 3. Create Web Application 
 
st.title("MNIST Digit Classifier") 
 
st.write("Upload a handwritten digit image") 
 
 
# 4. Upload Image 
 
uploaded_file = st.file_uploader( 
    "Upload Image", 
    type=["png", "jpg", "jpeg"] 
) 
 
 
# 5. Process Uploaded Image 
 
if uploaded_file is not None: 
 
 
    image = Image.open(uploaded_file).convert("L") 
 
    st.image(image, caption="Uploaded Image") 
 
    # Resize Image 
    image = image.resize((28, 28)) 
 
    # Convert Image to Array 
    image_array = np.array(image) 
 
    # Invert white paper with dark handwriting 
    image_array = 255 - image_array 
 
    # Normalize Image 
    image_array = image_array / 255.0 
 
    # Reshape Image 
    image_array = image_array.reshape(1, 28, 28, 1) 
 
 
    # 6. Predict Image 
 
    prediction = model.predict(image_array) 
 
    predicted_digit = np.argmax(prediction) 
 
    confidence = np.max(prediction) * 100 
 
 
    # 7. Display Result 
 
    st.success(f"Predicted Digit: {predicted_digit}") 
 
    st.write(f"Confidence: {confidence:.2f}%") 
 
 
