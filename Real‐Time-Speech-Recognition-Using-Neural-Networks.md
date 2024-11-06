# Real-Time Speech Recognition Using TensorFlow

## Overview
**Automatic Speech Recognition** (ASR) transforms spoken language into text, powering applications like voice assistants, smart devices, and transcription tools. ASR operates by extracting audio features, processing them through machine learning models, and generating text outputs. For instance, a spoken word like "hello" is converted into text data.

This tutorial demonstrates how to create a simple ASR system using **TensorFlow**. We will use the **Mini Speech Commands Dataset**, which contains audio files for common speech commands such as "no", "yes," "up," "down," etc. This example will guide you through preprocessing audio data into spectrograms, creating a Convolutional Neural Network (CNN), and training the model to recognize commands.

## Understanding Spectrograms

Spectrograms are a visual representation of the frequency content of a signal over time. They are particularly useful for analyzing audio signals, such as speech or music, because they show how different frequency components (like pitch and tone) vary over the duration of the sound.

### Steps to create a Spectrogram

- Convert Time Domain to Frequency Domain
    - Break down the audio signal to small segments and compute frequencies for each segment using a short-time-fourier transform (STFT).
- Calculate Magntitude
    - Fourier Transforms produce complex numbers, so we want to work wth the magnitude to represent frequency strengths.
- Color Mapping:
    - Time runs along the x-axis, and frequency along the y-axis.
    - Color intensity represents amplitude.

In Figure 1 below, you can see an example of a simple spectrogram.

![Spectrogram Process Diagram](https://drive.google.com/uc?export=view&id=1yOM1Is6NAQIBVpFt5gMLT7E4jgEAo_pU)
  
*Figure 1: Example of a Spectrogram showing frequency changes over time*

In the context of speech recognition, spectrograms allow us to capture critical information about the audio signal. Using its spatial pattern recognition capabilities - or in plain English, its ability to detect shapes and details - the CNN can interpret the spectrograms to classify audio commands accurately.

## Convolutional Neural Networks (CNNs)

**What are CNNs?**
- CNNs are a type of neural network widely used in image recognition. This type of neural network excels in identifying spatial patterns, such as edges and textures in data.

**Key Components:**
- **Convolutional Layers**: Identify local features in the input (e.g., patterns in a spectrogram).
- **Pooling Layers**: Reduce dimensionality and emphasize important features.
- **Fully Connected Layers**: Interpret extracted features and assign probabilities for classification.

![CNN Structure](https://drive.google.com/uc?export=view&id=1frnUw-mNmDQsPqKz-HzTo-9Jq2HIMY8M)

*Figure 2: Structure of a Convolutional Neural Network showing the flow from input to classification.*

Our aim is to recognize spoken words and assign, or "classify", each audio clip to one of several pre-defined, or "labeled", categories.

## About TensorFlow
TensorFlow is an open-source machine learning library developed by Google. It is widely used for creating machine learning models, including deep learning model such as speech recognition. If you are interested in learning more about TensorFlow, visit the [official TensorFlow documentation](https://www.tensorflow.org/)

## Setup and Dependencies

In your local environment, begin by installing and importing the necessary libraries. We'll use TensorFlow for model building, Matplotlib for visualization, and Seaborn for plotting.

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

We use TensorFlow's `get_file` function to download the Mini Speech Commands dataset if it's not already in the specified directory.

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

TensorFlow's `audio_dataset_from_directory` simplifies loading audio files directly from directories and labels them based on folder names. We split the dataset for training and validation.

Let's begin! The following code loads the audio files from the specified directory, splits them into training and validation sets, and sets each audio file’s length to 1 second (16,000 samples).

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

```

After loading the dataset, we can print the class (command) names to ensure they were loaded correctly.

```python
#Display the label names
label_names = np.array(train_ds.class_names)
print("Label names:", label_names)
```
`Commands: ['right' 'go' 'no' 'left' 'stop' 'up' 'down' 'yes']`

## Squeeze the Audio Tensor Dimensions

The audio files may have unnecessary extra dimensions (like empty channels). We can use the `squeeze` function to remove the extra dimensions for consistency.

```python
def squeeze(audio, labels):
  audio = tf.squeeze(audio, axis=-1)
  return audio, labels

train_ds = train_ds.map(squeeze, tf.data.AUTOTUNE)
val_ds = val_ds.map(squeeze, tf.data.AUTOTUNE)
```

## Creating a Test Set

To ensure a proper evaluation after training, we split the validation set in half to create a separate test set.

```python

test_ds = val_ds.shard(num_shards=2, index=0)
val_ds = val_ds.shard(num_shards=2, index=1)
```
## Visualizing Sample Audio Waveforms

Let's visualize a few sample audio waveforms from the dataset to get a better understanding of the data. This plot will display a selection of audio waveforms along with their associated labels. 

The results are outlined in **Figure 3** below.

```python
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

![mutliwaveform](https://drive.google.com/uc?export=view&id=11GNqODPVQzj7X1asy02OPaVR3gLJ2Yoo)

*Figure 3: Mutliple Waveforms of the Dataset Commands*

## Converting to Spectrograms

To train a CNN, we need to convert the audio waveforms into spectrograms, which represent frequency over time.

### Define the Spectrogram Conversion Function

We start by defining the `get_spectrogram` function, which will transform each audio waveform into a spectrogram.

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
- **Short-Time Fourier Transform (STFT)**: Converts each waveform into frequency components.
- **Magnitude Calculation**: We take the absolute value to keep only the magnitude of each frequency.
- **Channel Dimension**: Adds a new dimension, so the spectrogram is compatible with CNNs that expect image-like data.

### Apply Spectrogram Conversion to the Dataset

Next, we apply our function to each audio waveform in the training and valiation datasets using `make_spec_ds`. This funtion maps the transformation across the dataset.

```python
def make_spec_ds(ds):
    return ds.map(
        map_func=lambda audio, label: (get_spectrogram(audio), label),
        num_parallel_calls=tf.data.AUTOTUNE
    )
```

## Exploring the Waveforms and Spectrograms for Audio Samples

### Display Sample Waveform and Spectrogram with Audio Playback

We can start by analyzing and listening to three examples to understand the transformation.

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
Note: `display.Audio` allows us to listen to each sample.

### Visualizing Spectrograms

We define a `plot_spectrogram` function to visualize the frequency components over time.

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

Now, let's look at the spectrograms obtained from the dataset to get a broader view of the data the model will be trained on.

```python
for example_spectrograms, example_spect_labels in train_spectrogram_ds.take(1):
    break
rows = 3
cols = 3
n = rows * cols
fig, axes = plt.subplots(rows, cols, figsize=(16, 9))

for i in range(n):
    r = i // cols
    c = i % cols
    ax = axes[r][c]
    plot_spectrogram(example_spectrograms[i].numpy(), ax)
    ax.set_title(label_names[example_spect_labels[i].numpy()])

plt.show()
```
![Mutliple Spectrograms](https://drive.google.com/uc?export=view&id=1ZrmImxZWEKZxOMO0BdTcX9oIXP94jj8c)

*Figure 5: Mutliple Command Spectrograms*

Finally, let's use our function to create a combined plot of the waveform and its spectrogram for a sample command.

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
    
![MutlSpect](https://drive.google.com/uc?export=view&id=1Z4i7CWj5iIDaR5KkALaKX0xwM0ufYPpx)

*Figure 6: Waveform to Spectrogram Mapping for 'Right" command.*

## Optimizing Data Loading with Caching and Prefetching

To speed up the training process, we use TensorFlow's caching and prefacing capabilities, which enable efficient data loading.

```python
train_spectrogram_ds = train_spectrogram_ds.cache().shuffle(10000).prefetch(tf.data.AUTOTUNE)
val_spectrogram_ds = val_spectrogram_ds.cache().prefetch(tf.data.AUTOTUNE)
test_spectrogram_ds = test_spectrogram_ds.cache().prefetch(tf.data.AUTOTUNE)
```
- **Cache**: Stores data in memory after first epoch to reduce loading time.
- **Shuffle**: Randomly shuffles the dataset to help with model generalizaiton.
- **Prefetch**: Loads the next batchj while the current one is being processed.

## Defining the CNN Artchitecture

With our spectrograms ready, we can now setup a Convolutional Neural Network (CNN) to classify the audio commands. 

Below, we outline the model architecture designed to capture patterns in the spectrograms and differentiate between various commands.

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
After running this cell, you should see something like this:
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ resizing_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Resizing</span>)           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">1</span>)      │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ normalization_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Normalization</span>) │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>, <span style="color: #00af00; text-decoration-color: #00af00">1</span>)      │             <span style="color: #00af00; text-decoration-color: #00af00">3</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_6 (<span style="color: #0087ff; text-decoration-color: #0087ff">Conv2D</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">30</span>, <span style="color: #00af00; text-decoration-color: #00af00">30</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)     │           <span style="color: #00af00; text-decoration-color: #00af00">320</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_7 (<span style="color: #0087ff; text-decoration-color: #0087ff">Conv2D</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">28</span>, <span style="color: #00af00; text-decoration-color: #00af00">28</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)     │        <span style="color: #00af00; text-decoration-color: #00af00">18,496</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">MaxPooling2D</span>)  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">14</span>, <span style="color: #00af00; text-decoration-color: #00af00">14</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)     │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_6 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">14</span>, <span style="color: #00af00; text-decoration-color: #00af00">14</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)     │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ flatten_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Flatten</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">12544</span>)          │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_6 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                 │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │     <span style="color: #00af00; text-decoration-color: #00af00">1,605,760</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_7 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_7 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                 │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">8</span>)              │         <span style="color: #00af00; text-decoration-color: #00af00">1,032</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>

- **Normalization Layer**: Scales pixels values to improve model convergence.
- **Convolutional Layers**:
    - Two convolutional layers `Conv2D` extract features from spectrogram images, with **ReLU** (a threshold operation) as the activation function.
    - `MaxPooling2D` redcuces the spatial dimensions, helping the model focus on important features.
    - `Dropout` layers prevent overfitting by randomly disbaling neurons during training.
- **Fully Connected (Dense) Layers**:
    - Flatten layers converts the 2D matrix to a vector.
    - A dense layer with 128 neurons captures more abstract patterns.

This CNN architecture is designed to capture the distinct audio patterns in each spectrogram and classify the commands accurately.

## Model Training

We start by compiling the model with an **optimizer, loss function and metrics**. These components are essential for configuring the learning process before training.

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'],
)
```
- **Optimizer**: `Adam` is chosen for efficiency and robusteness.
- **Loss Functions**: We use `SparseCategoricalCrossEntropy` becasue it is ideal for mutliclass classification
- **Metrics**: `Accuracy` is used to monitor model performance in terms of correct predictions.

Next, we train the model on the spectrogram dataset, using **early stopping** to halt training if the model stops improving. 

``` python
EPOCHS = 10
history = model.fit(
    train_spectrogram_ds,
    validation_data=val_spectrogram_ds,
    epochs=EPOCHS,
    callbacks=[tf.keras.callbacks.EarlyStopping(verbose=1, patience=2)],
)
```
**Note**: Epoch refers to the one entire passing of training data through the algorithm. It is a hyperparameter that determines the process of training in our model.

- Early stopping is a form of regularization illustrated below for clarity.

![EarlyStop](https://drive.google.com/uc?export=view&id=1VS3f7NOebIrEbyHRDhAFT7gc9HlELXPj)

*Figure 7: Early Stopping Callback Function*


## Evaluating the Model

To assess the model performance, we plot the training and validation loss and accuracy over epochs. This gives us a clear view of how well the model learns and generalizes.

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

![Val_Metrics](https://drive.google.com/uc?export=view&id=1kaI4-82tvZQBifE41GhvzKak0gefuANM)

*Figure 8: Training and Validation Loss and Accuracy Curves*

The twp graphs above show how well our model is learning over time.

- Loss Plot:
    - Loss is a measure of how far off the model's predictions are from the correct answers.
    - Training loss shows how the model does on the data it is learning from.
    - Validation loss shows how it peforms on new, unseen data.
- Accuracy Plot:
    - Accuracy is simply the percentage of corerct answers
    - Higher accuracy is better

After training, we evaluate the model's performance on the test dataset to check how well it generalizes to new, unseen data.

```python
model.evaluate(test_spectrogram_ds, return_dict=True)
```

To analyze classification results in more detail, we can create a confusion matrix, which shows the frequency of correct and incorrect predictions for each command class.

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

![Conf_matrix](https://drive.google.com/uc?export=view&id=1S7a48OsQ47JnTC96OC9-K8aGemVV__gR)

*Figure 9: Confusion Matrix - Labels and Model Predictions*

As you can see in the confusion matrix, the model is more prone to make prediction errors for similar words such as "no" and "go" or "go" and "down". This suggests that certain commands might require additional tuning, perhaps with more training data or by enhancing the preprocessing steps to capture subtle differences in similar audio signals.

## References

1. **ScienceDirect on Spectrograms**  
   *"Spectrogram."* ScienceDirect, [https://www.sciencedirect.com/topics/engineering/spectrogram](https://www.sciencedirect.com/topics/engineering/spectrogram).

2. **Spectrogram - Wikipedia**  
   *"Spectrogram."* Wikipedia, The Free Encyclopedia, Wikimedia Foundation, [https://en.wikipedia.org/wiki/Spectrogram](https://en.wikipedia.org/wiki/Spectrogram).

3. **Waveform Analysis Paper**  
   Balaji, V., and G. Sadashivappa. *"Waveform Analysis and Feature Extraction from Speech Data of Dysarthric Persons."* 2019 6th International Conference on Signal Processing and Integrated Networks (SPIN), IEEE, 2019, pp. 955–960. doi:10.1109/SPIN.2019.8711768.

4. **Image of CNN Structure**  
   *"Image of CNN Structure."* ImageKit, [https://ik.imagekit.io/upgrad1/abroad-images/imageCompo/images/41Q35ZMU.png?pr-true](https://ik.imagekit.io/upgrad1/abroad-images/imageCompo/images/41Q35ZMU.png?pr-true).

5. **TensorFlow Audio Tutorial**  
   *"Simple Audio Recognition: Recognizing Keywords."* TensorFlow, [https://www.tensorflow.org/tutorials/audio/simple_audio#setup](https://www.tensorflow.org/tutorials/audio/simple_audio#setup).

6. **SpeechRecognition Library on PyPI**  
   *"SpeechRecognition."* PyPI, [https://pypi.org/project/SpeechRecognition/](https://pypi.org/project/SpeechRecognition/).

7. **Deepgram - Python Audio Libraries**  
   *"Best Python Audio Libraries for Speech Recognition in 2023."* Deepgram, [https://deepgram.com/learn/best-python-audio-libraries-for-speech-recognition-in-2023](https://deepgram.com/learn/best-python-audio-libraries-for-speech-recognition-in-2023).
