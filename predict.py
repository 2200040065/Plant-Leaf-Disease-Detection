from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np

model = load_model("model/plant_disease_model.h5")

# Load class order from dataset
datagen = ImageDataGenerator()

generator = datagen.flow_from_directory(
    "dataset",
    target_size=(224,224),
    batch_size=1,
    class_mode="categorical",
    shuffle=False
)

class_indices = generator.class_indices
classes = {v:k for k,v in class_indices.items()}

img_path = input("Enter image path: ")

img = image.load_img(img_path, target_size=(224,224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

prediction = model.predict(img_array)

predicted_class = classes[np.argmax(prediction)]

print("Prediction:", predicted_class)