# Real-Time Speech Recognition Using TensorFlow

## Overview
Automatic Speech Recognition (ASR) transforms spoken language into text, powering applications like voice assistants, smart devices, and transcription tools. ASR operates by extracting audio features, processing them through machine learning models, and generating text outputs. For instance, a spoken word like "hello" is converted into text data.

This tutorial demonstrates how to create a simple ASR system using **TensorFlow**. We will use the **Mini Speech Commands Dataset**, which contains audio files for common speech commands like "no", "yes," "up," "down," etc. This example will guide you through preprocessing audi data into spectrograms, creating a Convolutional Neural Network (CNN), and training the model to recognize commands.

## Understanding Spectrograms

Spectrograms are a visual representation of the frequency content of a signal over time. They are particularly useful for analyzing audio signals, such as speech or music, because they show how different frequency components (like pitch and tone) vary over the duration of the sound.

#### How Spectrograms are Created
To generate a spectrogram:

1. **Convert the Signal**: The audio waveform, initially represented in the time domain, is converted to the frequency domain using the Short-Time Fourier Transform (STFT). This process essentially breaks down the audio signal into small segments, computes the Fourier Transform on each segment, and then assembles these frequency components over time.
2. **Magnitude Calculation**: Since Fourier Transforms often yield complex values, we take the magnitude of each component to represent the strength of each frequency.
3. **Color Mapping**: The resulting spectrogram matrix can be visualized as an image, where time runs along the x-axis and frequency on the y-axis. Color intensity represents amplitude, where brighter or darker colors indicate higher or lower frequency energy.

![Spectrogram Process Diagram](images/Spectrogram-19thC.png)  
*Caption: Example of a Spectrogram showing frequency changes over time*

#### Why Spectrograms are Useful for Audio Classification
By transforming audio into a spectrogram, we capture frequency characteristics over time, making it possible to interpret patterns like pitch variations, intensity, and rhythm. Convolutional Neural Networks (CNNs) excel at identifying spatial hierarchies within images, making spectrograms an ideal input. Instead of analyzing raw audio, the CNN can leverage the spectrogram as a structured, image-like input that captures the essential acoustic properties of speech commands or other sounds.


## Backrgound on Convolutional Neural Networks (CNNs)

Convolutional Neural Networks (CNNs) are commonly used in image recognition tasks because they excel at recognizing spatial patterns, like edges and textures, in data. This spatial pattern recognition is key when working with spectrograms since they visually represent frequency changes over time, similar to images. Here’s a quick overview of CNN layers typically used in these models:

- Convolutional layer: Detect local features such as patterns in frequency over time that are chracteristric of certain commands
- Pooling layer: Reduces dimensiolality of the spectrogram and reduces risk of overfitting
- Full-connected layer: Interpret the detected features and assign probabilities to each class
- Normalization layer: Adjust values in spectrogram for convergence and ensures data consistency


## Setup and Dependencies

Begin by installing and importing the necessary libraries. We'll use TensorFlow for model building, Matplotlib for visualization, and Seaborn for plotting.

```python
!pip install -U -q tensorflow tensorflow_datasets

import os
import pathlib
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras import layers, models
from IPython import display
```

## Download and Prepare Dataset

We use TensorFlow's get **get_file** function to download the Mini Speech Commands dataset if it's not already in the specified directory.

```python
# Define the dataset path
DATASET_PATH = 'data/mini_speech_commands'
data_dir = pathlib.Path(DATASET_PATH)

# Download and extract if the dataset does not exist
if not data_dir.exists():
    tf.keras.utils.get_file(
        'mini_speech_commands.zip',
        origin="http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip",
        extract=True,
        cache_dir='.',
        cache_subdir='data'
    )

# Verify the dataset structure
commands = np.array(tf.io.gfile.listdir(str(data_dir)))
commands = commands[(commands != 'README.md') & (commands != '.DS_Store')]
print('Commands:', commands)
```

## Load the Dataset and Create Train/Validation Splits

TensorFlow's **audio_dataset_from_directory** simplifies loading audio files directly from directories and labels them based on folder names. We split the dataset for training and validation.

```python
# Load audio dataset and split it into training and validation sets
train_ds, val_ds = tf.keras.utils.audio_dataset_from_directory(
    directory=data_dir,
    batch_size=64,
    validation_split=0.2,
    seed=0,
    output_sequence_length=16000,
    subset='both'
)

# Display the label names
label_names = np.array(train_ds.class_names)
print("Label names:", label_names)

def squeeze(audio, labels):
  audio = tf.squeeze(audio, axis=-1)
  return audio, labels

train_ds = train_ds.map(squeeze, tf.data.AUTOTUNE)
val_ds = val_ds.map(squeeze, tf.data.AUTOTUNE)

test_ds = val_ds.shard(num_shards=2, index=0)
val_ds = val_ds.shard(num_shards=2, index=1)

for example_audio, example_labels in train_ds.take(1):  
  print(example_audio.shape)
  print(example_labels.shape)

label_names[[1,1,3,0]]

plt.figure(figsize=(16, 10))
rows = 3
cols = 3
n = rows * cols
for i in range(n):
  plt.subplot(rows, cols, i+1)
  audio_signal = example_audio[i]
  plt.plot(audio_signal)
  plt.title(label_names[example_labels[i]])
  plt.yticks(np.arange(-1.2, 1.2, 0.2))
  plt.ylim([-1.1, 1.1])
```

![mutliwaveform](images/mutliwaveforms.png)
**Figure 1**: Mutli Waveforms

## Converting to Spectrograms

To train a CNN, we need to convert the audio waveforms into spectrograms, which represent frequency over time.

```python
def get_spectrogram(waveform):
    # Compute the Short-Time Fourier Transform (STFT)
    spectrogram = tf.signal.stft(
        waveform, frame_length=255, frame_step=128
    )
    # Get the magnitude of the STFT
    spectrogram = tf.abs(spectrogram)
    # Add a channel dimension for compatibility with CNNs
    spectrogram = spectrogram[..., tf.newaxis]
    return spectrogram
```

We'll apply the function to each waveform in the dataset.

```python
def make_spec_ds(ds):
    return ds.map(
        map_func=lambda audio, label: (get_spectrogram(audio), label),
        num_parallel_calls=tf.data.AUTOTUNE
    )

# Convert the training and validation sets to spectrograms
train_spectrogram_ds = make_spec_ds(train_ds)
val_spectrogram_ds = make_spec_ds(val_ds)
```
## Exploring Waveforms and Spectrograms for Audio Samples
In this section, we analyze individual samples from the dataset by examining both their waveforms and corresponding spectrograms.

```python
for i in range(3):
    label = label_names[example_labels[i]]
    waveform = example_audio[i]
    spectrogram = get_spectrogram(waveform)

    print('Label:', label)
    print('Waveform shape:', waveform.shape)
    print('Spectrogram shape:', spectrogram.shape)
    print('Audio playback')
    display.display(display.Audio(waveform, rate=16000))  # Plays the audio
```

**display_audio**: provides an option to listen to each sample!

To visualize the spectrogram, we plot the frequency components over time. The plot reveals the intensity of each frequency component, which our CNN will use to classify commands.

```python
def plot_spectrogram(spectrogram, ax):
    if len(spectrogram.shape) > 2:
        assert len(spectrogram.shape) == 3
        spectrogram = np.squeeze(spectrogram, axis=-1)
    
    # Convert frequencies to log scale and transpose for correct orientation
    log_spec = np.log(spectrogram.T + np.finfo(float).eps)
    height, width = log_spec.shape
    X = np.linspace(0, np.size(spectrogram), num=width, dtype=int)
    Y = range(height)
    
    # Plot the log-transformed spectrogram
    ax.pcolormesh(X, Y, log_spec)
```

Now, we can plot the spectrogram and waveform for a sample command. This dual visualization will help us understand the data our model will process.

```python
fig, axes = plt.subplots(2, figsize=(12, 8))
timescale = np.arange(waveform.shape[0])

# Plot waveform
axes[0].plot(timescale, waveform.numpy())
axes[0].set_title('Waveform')
axes[0].set_xlim([0, 16000])

# Plot spectrogram
plot_spectrogram(spectrogram.numpy(), axes[1])
axes[1].set_title('Spectrogram')
plt.suptitle(label.title())
plt.show()
```

![W&S](images/spect.png)
**Figure 1:** Waveform and Spectrogram for the spoken command "Right".


## Preparing Spectrogram Datasets

Now, we can examine the spectrograms for different examples of the dataset:

```python
for example_spectrograms, example_spect_labels in train_spectrogram_ds.take(1):
    break
rows = 3
cols = 3
n = rows*cols
fig, axes = plt.subplots(rows, cols, figsize=(16, 9))

for i in range(n):
    r = i // cols
    c = i % cols
    ax = axes[r][c]
    plot_spectrogram(example_spectrograms[i].numpy(), ax)
    ax.set_title(label_names[example_spect_labels[i].numpy()])

plt.show()
```

![MutlSpect](images/mutlspect.png)
**Figure 2:** Mutliple Command Spectrograms

## Optimizing Data Loading with Cahcing and Prefecthing

To speed up the training process, we use TensorFlow's caching and prefacing capabilities, which eanble efficient data loading.

```python
train_spectrogram_ds = train_spectrogram_ds.cache().shuffle(10000).prefetch(tf.data.AUTOTUNE)
val_spectrogram_ds = val_spectrogram_ds.cache().prefetch(tf.data.AUTOTUNE)
test_spectrogram_ds = test_spectrogram_ds.cache().prefetch(tf.data.AUTOTUNE)
```
- Cache: Stores data in memory after first epoch to reduce loading time.
- Shuffle: Randomly shuffles the dataset to help with model generalizaiton.
- Prefetch: Loads the next batchj while the current one is being processed.

## Defining the CNN Artchitecture

Now that we have the preprocessed spectrograms, we can set up a CNN to classify audio commands.

```python
input_shape = example_spectrograms.shape[1:]
print('Input shape:', input_shape)
num_labels = len(label_names)

# Instantiate the Normalization layer and adapt it to the training data
norm_layer = layers.Normalization()
norm_layer.adapt(data=train_spectrogram_ds.map(lambda spec, label: spec))

model = models.Sequential([
    layers.Input(shape=input_shape),
    # Resize and normalize the input
    layers.Resizing(32, 32),
    norm_layer,
    layers.Conv2D(32, 3, activation='relu'),
    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_labels),
])
model.summary()
```

Explanation:
1. Normalization Layer: Scales pixels values to imrpove mpodel convergence
2. Convolutional Layer:
    - Two convolutional layers (Conv2D) extract features from spectrogram images, with ReLU as the activation function
    - MaxPooling2D redcuces the spatial dimensions, helping the model focus on important features.
    - Dropout layers prevent overfitting by randomly disbaling neurons during training.
3. Dense Layer:
    - Flatten layers converts the 2D matrix to a vector.
    - A dense layer with 128 neruons captures more abstract patterns

## Model Training

We start by compiling the model with an optimizer, loss function and metrics. These components are essential for configuring the learning process before training.

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'],
)
```
- Optimizer: **Adam** is chosen for efficiency and robusteness.
- Loss Functions: We use **SparseCategoricalCrossEntropy** becasue it is ideal for mutliclass classification
- Metrics: **Accuracy** is used to monitor model performance in terms of correct predictions.

Next, we traing the model on the spectrogram datsaet, using ealry stopping to halt training if the model stops improving.

``` python
EPOCHS = 10
history = model.fit(
    train_spectrogram_ds,
    validation_data=val_spectrogram_ds,
    epochs=EPOCHS,
    callbacks=[tf.keras.callbacks.EarlyStopping(verbose=1, patience=2)],
)
```

## Evaluating the Model

Let's plot the training and validation loss and accuracy to see how well our model does.

``` python
metrics = history.history
plt.figure(figsize=(16,6))

# Plotting loss
plt.subplot(1,2,1)
plt.plot(history.epoch, metrics['loss'], metrics['val_loss'])
plt.legend(['loss', 'val_loss'])
plt.ylim([0, max(plt.ylim())])
plt.xlabel('Epoch')
plt.ylabel('Loss [CrossEntropy]')

# Plotting accuracy
plt.subplot(1,2,2)
plt.plot(history.epoch, 100*np.array(metrics['accuracy']), 100*np.array(metrics['val_accuracy']))
plt.legend(['accuracy', 'val_accuracy'])
plt.ylim([0, 100])
plt.xlabel('Epoch')
plt.ylabel('Accuracy [%]')
```

![Val_Metrics](images/metrics.png)
**Figure 3:** Training and Validation Loss Curves

We then evaluate the model's final performance on the test dataset to understand its generalization to unseen datasets.

```python
model.evaluate(test_spectrogram_ds, return_dict=True)
```
We can also use a confusion matrix to checkl how well the model did classifying each of the test commands.

```python
y_pred = model.predict(test_spectrogram_ds)
y_pred = tf.argmax(y_pred, axis=1)
y_true = tf.concat(list(test_spectrogram_ds.map(lambda s,lab: lab)), axis=0)

confusion_mtx = tf.math.confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(confusion_mtx,
            xticklabels=label_names,
            yticklabels=label_names,
            annot=True, fmt='g')
plt.xlabel('Prediction')
plt.ylabel('Label')
plt.show()
```

![Conf_matrix](images/confmatrix.png)

## Making Prediction on a Sample Audio File

Finally, we test our model on an individual audio clip of someone saying "no" to see if it correclty predicst the command.

```python
x = data_dir/'no/01bb6a2a_nohash_0.wav'
x = tf.io.read_file(str(x))
x, sample_rate = tf.audio.decode_wav(x, desired_channels=1, desired_samples=16000,)
x = tf.squeeze(x, axis=-1)
waveform = x
x = get_spectrogram(x)
x = x[tf.newaxis,...]

# Get model predictions
prediction = model(x)
x_labels = ['no', 'yes', 'down', 'go', 'left', 'up', 'right', 'stop']
plt.bar(x_labels, tf.nn.softmax(prediction[0]))
plt.title('No')
plt.show()

# Playback the original audio
display.display(display.Audio(waveform, rate=16000))
```

