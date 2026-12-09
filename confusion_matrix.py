import matplotlib
matplotlib.use("TkAgg")  # Enables GUI plot window
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import numpy as np
import os

# === Load model ===
model = tf.keras.models.load_model("model_freshness/keras_model.h5")

# === Prepare dataset ===
test_dir = "/home/beesto/fish_fresness"
img_size = (224, 224)
batch_size = 32

test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

# === Predictions ===
predictions = model.predict(test_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes
class_labels = list(test_generator.class_indices.keys())

# === Confusion Matrix ===
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix - Fish Freshness Model")
plt.show()

# === Classification Report ===
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_labels))
