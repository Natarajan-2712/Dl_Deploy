# 1. Import Libraries 
 
import numpy as np 
import matplotlib.pyplot as plt 
 
import tensorflow as tf 
from tensorflow.keras import layers, models 
from tensorflow.keras.preprocessing.image import ImageDataGenerator 
 
# 2. Load MNIST Dataset 
 
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data() 
 
# 3. Reshape Images 
 
x_train = x_train.reshape(-1, 28, 28, 1) 
x_test = x_test.reshape(-1, 28, 28, 1) 
 
# 4. Normalize Images 
 
x_train = x_train / 255.0 
x_test = x_test / 255.0 
 
# 5. Data Augmentation 
 
datagen = ImageDataGenerator( 
    rotation_range=15, 
    width_shift_range=0.1, 
    height_shift_range=0.1, 
    zoom_range=0.1 
 
) 
 
train_generator = datagen.flow( 
    x_train, 
    y_train, 
    batch_size=64 
) 
 
# 6. Create CNN Model 
 
model = models.Sequential([ 
 
    layers.Input(shape=(28, 28, 1)), 
 
    layers.Conv2D( 
        32, (3, 3), 
        activation="relu" 
    ), 
 
    layers.MaxPooling2D((2, 2)), 
 
    layers.Conv2D( 
        64, (3, 3), 
        activation="relu" 
    ), 
 
    layers.MaxPooling2D((2, 2)), 
    layers.Flatten(), 
    layers.Dense(64, activation="relu"), 
    layers.Dense(10, activation="softmax") 
 
]) 
 
# 7. Compile Model 
 
model.compile( 
    optimizer="adam", 
    loss="sparse_categorical_crossentropy", 
    metrics=["accuracy"] 
) 
 
# 8. Train Model 
 
history = model.fit( 
    train_generator, 
    epochs=5, 
    validation_data=(x_test, y_test) 
) 
 
# 9. Evaluate Model 
 
test_loss, test_accuracy = model.evaluate( 
    x_test, 
    y_test 
) 
 
print("Test Loss:", test_loss) 
print("Test Accuracy:", test_accuracy) 
 
# 10. Select an Image 
 
index = 5 
image = x_test[index] 
actual_label = y_test[index] 
 
print("Actual Label:", actual_label) 
 
# 11. Display Original Image 
 
plt.imshow(image.reshape(28, 28), cmap="gray") 
plt.title("Actual Image") 
plt.axis("off") 
 
plt.show() 
 
# 12. Prepare Input Image 
 
input_image = np.expand_dims(image, axis=0) 
 
# 13. Predict Image 
 
prediction = model.predict(input_image) 
 
# 14. Get Predicted Label 
 
predicted_label = np.argmax(prediction) 
 
print("Predicted Label:", predicted_label) 
 
# 15. Display Prediction 
 
plt.imshow(image.reshape(28, 28), cmap="gray") 
plt.title(f"Predicted Label: {predicted_label}") 
plt.axis("off") 
 
plt.show() 
 
# 10. Save Trained CNN Model 
 
model.save("mnist_cnn.keras") 
 
print("CNN Model Saved Successfully!") 
from google.colab import files 
files.download("mnist_cnn.keras") 
 
 
model.save("mnist_cnn.keras") 
 
 
