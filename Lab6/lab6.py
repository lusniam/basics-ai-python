# %%
from sklearn.datasets import load_iris
import pandas as pd

data = load_iris()
y = data.target
X = data.data
y = pd.Categorical(y)
y = pd.get_dummies(y).values
class_num = y.shape[1]
print(class_num)

# %%
from keras.layers import Dense, BatchNormalization
from keras.layers import Dropout, GaussianNoise
from keras.layers import LayerNormalization
from keras.models import Sequential
from keras.optimizers import Adam

#%%
neuron_num = 64
do_rate = 0.5
noise = 0.1
learning_rate = 0.001
train_epochs = 100

# Use only classes in the block list, not instances
block = [Dense, LayerNormalization, BatchNormalization, Dropout, GaussianNoise]

args = [(neuron_num, 'selu'), (), (), (do_rate,), (noise,)]
model = Sequential()
# First layer with specified input shape
model.add(Dense(neuron_num, activation='relu', input_shape=(X.shape[1],)))

repeat_num = 2
for i in range(repeat_num):
    for layer, arg in zip(block, args):
        model.add(layer(*arg))

# Add the output layer after constructing all other layers
model.add(Dense(class_num, activation='softmax'))
model.compile(optimizer=Adam(learning_rate), loss='binary_crossentropy', metrics=('accuracy', 'Recall', 'Precision'))
model.summary()

#%%
from sklearn.model_selection import train_test_split
X_train,X_test, y_train, y_test=train_test_split(X, y, test_size=0.2, shuffle=False)

model.fit(X_train, y_train, batch_size=32, epochs=train_epochs, validation_data=(X_test, y_test), verbose=0)
acc = max(model.history.history['val_accuracy'])

#%% Testowanie wpływu regularyzacji
reg_rate = [0, 0.0001, 0.001, 0.01, 0.1]

#%% Przetestowanie wpływu warstwy Dropout
do_rate = [0, 0.2, 0.3, 0.5]

#%% Przetestowanie wpływu warstwy GaussianNoise
noise = [0, 0.1, 0.2, 0.3]

