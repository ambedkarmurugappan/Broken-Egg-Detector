import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# Load dataset from folder "dataset"
train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train = train_datagen.flow_from_directory(
    "dataset",
    target_size=(150, 150),
    batch_size=32,
    class_mode="binary",
    subset='training'
)

val = train_datagen.flow_from_directory(
    "dataset",
    target_size=(150, 150),
    batch_size=32,
    class_mode="binary",
    subset='validation'
)

# CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    MaxPooling2D(),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Training (only 5 epochs)
history = model.fit(train, validation_data=val, epochs=5)

# Save the trained model
model.save("egg_model.h5")

print("Training completed! Model saved as egg_model.h5")

# Convert model to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the TFLite model
with open("egg_color_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model saved!")
