# %%
from scipy.io import wavfile
import numpy as np
import pandas as pd
import os

path = 'Lab4/voices/'
files = os.listdir(path)
fs = 16000
seconds = 3
X_raw = np.zeros((len(files), fs * seconds))
for i, file in enumerate(files):
    X_raw[i, :] = wavfile.read(f"{path}/{file}")[1]

# y = pd.read_csv('Genders_voices.csv', sep=';').values

# %%
from scipy.fft import fft
import matplotlib.pyplot as plt

X_fft = np.abs(fft(X_raw, axis=-1)) / X_raw.shape[1]
low_cut = 50 * seconds
high_cut = 280 * seconds
X_fft_cut = X_fft[:, low_cut:high_cut]

fig, ax = plt.subplots(2, 1)
ax[0].plot(np.arange(X_raw.shape[1]), X_raw[2, :])
ax[0].grid()

ax[1].scatter(np.arange(X_raw.shape[1]), X_fft[2, :], s=0.5)
ax[1].grid()

fig.tight_layout()
fig.show()

# %%
mean_num = 3
X_fft = np.reshape(X_fft, (X_fft.shape[0], X_fft.shape[1] // mean_num, mean_num))
X_fft = X_fft.mean(axis=-1)
low_cut = 50
high_cut = 280

X_fft_cut = X_fft[:, low_cut:high_cut]
X_fft_cut = X_fft_cut / np.expand_dims(X_fft_cut.max(axis=1), axis=-1)

plt.plot(np.arange(X_fft_cut.shape[1]), X_fft_cut[5, :])
plt.grid()
plt.tight_layout()
plt.show()
plt.xlabel('frequnecy [Hz]')
plt.ylabel('Amplitude')

# %% PCA
# from matplotlib import rcParams
from sklearn.decomposition import PCA

example = np.random.randn(500, 2)
example[:250, :] -= 2
example[250:, :] += 2
example_PCAed = PCA(2).fit_transform(example)
# rcParams['font.size'] = 18
# rcParams['font.family'] = 'Times New Roman'

fig, ax = plt.subplots(1, 2, figsize=(20, 10))
ax[0].scatter(example[:, 0], example[:, 1])
ax[1].scatter(example_PCAed[:, 0], example_PCAed[:, 1])
lim = 6
ax[0].set_ylim([-lim, lim])
ax[0].set_xlim([-lim, lim])
ax[1].set_xlim([-lim, lim])
ax[1].set_ylim([-lim, lim])
ax[0].set_xlabel('x')
ax[0].set_ylabel('y')
ax[0].grid()

ax[1].set_xlabel('PC 1')
ax[1].set_ylabel('PC 2')
ax[0].set_title('Dane pierwotne')
ax[1].set_title('Dane po PCA')
ax[1].grid()
fig.show()

# %% PCA part2 voice_extracted_features.csv

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA


def qualitative_to_0_1(data_in, column, value_to_be_1):
    mask = data_in[column].values == value_to_be_1
    data_in[column][mask] = 1
    data_in[column][~mask] = 0
    return data_in


data = pd.read_csv("Lab4/voice_extracted_features.csv", sep=',')
data = qualitative_to_0_1(data, 'label', 'female')
features = list(data.columns)
vals = data.values.astype(float)
X = vals[:, :-1]
y = vals[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
pca_transform = PCA()
pca_transform.fit(X_train)
variances = pca_transform.explained_variance_ratio_
cumulated_variances = variances.cumsum()
plt.scatter(np.arange(variances.shape[0]), cumulated_variances)
plt.yticks(np.arange(0, 1.1, 0.1))
PC_num = (cumulated_variances < 0.95).sum()

plt.tight_layout()
plt.grid()
plt.show()

#%%
X_paced = PCA(2).fit_transform(X_train)
fig, ax = plt.subplots(1, 1)
females = y_train == 1
ax.scatter(X_paced[females, 0], X_paced[females, 1], label='female')
ax.scatter(X_paced[~females, 0], X_paced[~females, 1], label='male')
ax.legend()
fig.show()

#%% Independent Component Analysis ICA

from sklearn.datasets import load_digits
from sklearn.decomposition import FastICA
X, y = load_digits(return_X_y=True)
transformer = FastICA(n_components=7, random_state=0)
X_transformed = transformer.fit_transform(X)

#%%
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier as kNN
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA

# digits = load_digits()


X, y1 = load_digits(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y1, test_size=0.2, random_state=6, stratify=y)
pca_transform = PCA(n_components=9)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_train_pcaed = pca_transform.fit_transform(X_train)
X_test_pcaed = pca_transform.transform(X_test)
X_train_pcaed_scaled = scaler.fit_transform(X_train_pcaed)
X_test_pcaed_scaled = scaler.transform(X_test_pcaed)

model = kNN(5, weights='distance')
model.fit(X_train_pcaed_scaled, y_train)
y_predict = model.predict(X_test_pcaed_scaled)

from sklearn.metrics import confusion_matrix
cf = confusion_matrix(y_test, y_predict)
print(cf)

#%% pipeline
from sklearn.pipeline import Pipeline
pipe = Pipeline([('transformer', PCA(n_components=9)),
                 ('scaler', StandardScaler()),
                 ('classifier', kNN(weights='distance'))])

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
cf = confusion_matrix(y_test, y_pred)
print(cf)
