#%% from keras.datasets import cifar10
from keras.datasets import mnist
from keras import models

from keras import layers
from keras.optimizers import RMSprop, Adam
from keras.utils import to_categorical

#%% Wczytanie i przygotowanie danych
(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

train_images = train_images.reshape((60000, 28, 28, 1))
train_images = train_images.astype('float32')/255

test_images = test_images.reshape((10000, 28, 28, 1))
test_images = test_images.astype('float32')/255

train_labels, test_labels = to_categorical(train_labels), to_categorical(test_labels)

#%% Budowa modelu sieci konwolucyjnej
model = models.Sequential()

model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Conv2D(128, (3, 3), activation='relu'))

model.add(layers.Flatten())

model.add(layers.Dense(128, activation='relu'))

model.add(layers.Dropout(0.5))

model.add(layers.Dense(10, activation='softmax'))

# Kompilacja modelu
model.compile(optimizer=Adam(), # RMSprop()
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Trenowanie modelu
#history = model.fit(train_images, train_labels, epochs=5)
history = model.fit(train_images, train_labels, epochs=5, batch_size=64, validation_data=(test_images, test_labels))

# Ewaluacja modelu
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f'Test accuracy: {test_acc}')

# Wizualizacja zmian w accuracy i loss w trakcie treningu
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Accuracy on training set')
plt.plot(history.history['val_accuracy'], label='Accuracy on validation set')
plt.title('Training and validation accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Loss on training set')
plt.plot(history.history['val_loss'], label='Loss on validation set')
plt.title('Training and validation loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.show()

# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
