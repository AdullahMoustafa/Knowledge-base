from keras.models import load_model
from keras.preprocessing import image
import numpy as np

model = load_model('cat_dog_model.h5')

img_path = 'dataset/dogs/dog5.jpg'  
img = image.load_img(img_path, target_size=(150, 150))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

prediction = model.predict(img_array)
label = "Dog 🐶" if prediction[0][0] > 0.5 else "Cat 🐱"
confidence = prediction[0][0] if prediction[0][0] > 0.5 else 1 - prediction[0][0]

print(f"Image tested: {img_path}")
print(f"Prediction: {label}")
print(f"Confidence: {confidence * 100:.2f}%")
