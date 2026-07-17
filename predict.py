import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model('waste_model.h5')

# Class labels
classes = {
    0: 'cardboard',
    1: 'glass',
    2: 'metal',
    3: 'paper',
    4: 'plastic',
    5: 'trash'
}

# Image path
img_path = 'sample.jpg'

# Load image
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Prediction
prediction = model.predict(img_array)

predicted_class = np.argmax(prediction)
confidence = np.max(prediction)

print("Predicted Waste Type:", classes[predicted_class])
print("Confidence:", confidence)