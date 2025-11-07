import os
import random
import numpy as np
import cv2
from matplotlib.pyplot import imread, imshow
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.imagenet_utils import preprocess_input
from tensorflow.keras.models import load_model

# Rutas
modelo_path = r"D:\XENO_CANTO AUDIOS GUASCA\mejor_modelo_effnetb0.keras"
carpeta_imagenes = r"D:\XENO_CANTO AUDIOS GUASCA\Audios\espectrogramas\Sturnella_magna"

# Cargar modelo
print("Cargando modelo...")
model = load_model(modelo_path)
print("Modelo cargado correctamente ✅")

# Escoger una imagen aleatoria de la carpeta
imagenes = [f for f in os.listdir(carpeta_imagenes) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
if not imagenes:
    raise ValueError("No se encontraron imágenes en la carpeta especificada.")

img_path = os.path.join(carpeta_imagenes, random.choice(imagenes))
print(f"Imagen seleccionada: {img_path}")

# Cargar y procesar la imagen
img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convertir BGR → RGB
img = cv2.resize(img, (224, 224))

x = np.expand_dims(img, axis=0)
x = preprocess_input(x)

print('Forma de la imagen de entrada:', x.shape)

# Mostrar imagen
plt.imshow(img)
plt.axis('off')
plt.title("Imagen seleccionada")
plt.show()

# Predicción
preds = model.predict(x)
print("Predicciones (valores de salida del modelo):")
print(preds)
