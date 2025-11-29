import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("egg_model.h5")

# Path to the test folder
test_folder = "test"

# Supported image extensions
valid_extensions = [".jpg", ".jpeg", ".png"]

# Loop through all images in test folder
for img_name in os.listdir(test_folder):
    if any(img_name.lower().endswith(ext) for ext in valid_extensions):
        img_path = os.path.join(test_folder, img_name)

        # Load and preprocess image
        img = image.load_img(img_path, target_size=(150, 150))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        # Predict
        prediction = model.predict(img_array)

        # Print result
        if prediction[0][0] > 0.5:
            label = "Damaged Egg"
        else:
            label = "Not Damaged Egg"

        print(f"{img_name}  ->  {label}")
