import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0



# Ruta a la carpeta donde están tus imágenes
dataset = r"D:\XENO_CANTO AUDIOS GUASCA\Audios\espectrogramas"

# Listar el contenido (carpetas o clases dentro de 'Imagenes')
dataset_path = os.listdir(dataset)

print("Carpetas encontradas en el dataset:")
print(dataset_path)

print("Tipos de clases (etiquetas) encontradas:", len(dataset_path))

class_labels = []

for item in dataset_path:
    # Ruta completa a cada subcarpeta
    item_path = os.path.join(dataset, item)
    
    # Listar los archivos dentro de cada subcarpeta
    all_classes = os.listdir(item_path)
    
    # Agregar a la lista con la ruta completa a cada imagen
    for file_name in all_classes:
        full_path = os.path.join(item_path, file_name)
        class_labels.append((item, full_path))

# Construir un DataFrame
df = pd.DataFrame(data=class_labels, columns=['Labels', 'image'])

print(df.head())
print(df.tail())

# Verificar cuántas muestras hay por categoría

print("\nTotal de imágenes en el dataset:", len(df))

label_count = df['Labels'].value_counts()
print("\nNúmero de imágenes por clase:")
print(label_count)


path = r'D:\XENO_CANTO AUDIOS GUASCA\Audios\espectrogramas'
dataset_path = os.listdir(path)

images = []
labels = []

for i in dataset_path:
    data_path = os.path.join(path, i)
    filenames = os.listdir(data_path)

    for f in filenames:
        img_path = os.path.join(data_path, f)
        try:
            # Lectura compatible con nombres que tengan acentos o ñ
            img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                images.append(img)
                labels.append(i)
            else:
                print(f"No se pudo decodificar la imagen: {img_path}")
        except Exception as e:
            print(f"Error leyendo {img_path}: {e}")

images = np.array(images)

images = images.astype('float32') / 255.0
print(images.shape)

from sklearn.preprocessing import LabelEncoder , OneHotEncoder
y=df['Labels'].values
print(y)

y_labelencoder = LabelEncoder ()
y = y_labelencoder.fit_transform (y)
print (y)

y=y.reshape(-1,1)

from sklearn.compose import ColumnTransformer
ct = ColumnTransformer([('my_ohe', OneHotEncoder(sparse_output=False), [0])], remainder='drop')
Y = ct.fit_transform(y).astype('float32') #.toarray()
print(Y[:5])
print(Y[35:])





images, Y = shuffle(images, Y, random_state=1)


train_x, test_x, train_y, test_y = train_test_split(
    images, Y, test_size=0.15, random_state=415)

train_x = np.array(train_x, dtype='float32')
test_x = np.array(test_x, dtype='float32')
train_y = np.array(train_y, dtype='float32')
test_y = np.array(test_y, dtype='float32')

#inpect the shape of the training and testing.
print(train_x.shape)
print(train_y.shape)
print(test_x.shape)
print(test_y.shape)




NUM_CLASSES = 8
IMG_SIZE = 224
size = (IMG_SIZE, IMG_SIZE)


inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))


# Using model without transfer learning

outputs = EfficientNetB0(include_top=True, weights=None, classes=NUM_CLASSES)(inputs)


model = tf.keras.Model(inputs, outputs)
 

early_stop = EarlyStopping(

        monitor = 'loss',
        patience = 5,
        restore_best_weights = True
    )

reduce_lr = ReduceLROnPlateau(

        monitor = 'loss',
        factor = 0.3,
        patience = 3,
        min_lr = 1e-6,
        verbose = 2
    )

checkpoint = ModelCheckpoint(

        'mejor_modelo_effnetb0.keras',
        monitor = 'loss',
        save_best_only = True,
        verbose=2,
        mode ='min'
    )

callbacks = [early_stop, reduce_lr, checkpoint]




model.summary()

#Compilación y ejecución de entrenamiento
model.compile(optimizer=Adam(learning_rate=0.0001),  loss="categorical_crossentropy", metrics=["accuracy"] )

hist = model.fit(train_x, train_y, epochs=35, verbose=2, callbacks = callbacks)
