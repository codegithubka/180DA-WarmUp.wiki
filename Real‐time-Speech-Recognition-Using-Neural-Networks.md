# Real-Time Speech Recognition Using TensorFlow

## Overview
Automatic Speech Recognition (ASR) transforms spoken language into text, powering applications like voice assistants, smart devices, and transcription tools. ASR operates by extracting audio features, processing them through machine learning models, and generating text outputs. For instance, a spoken word like "hello" is converted into text data.

This tutorial demonstrates how to create a simple ASR system using **TensorFlow** and the **Google Speech Command Dataset**. The focus will be on recognizing spoken commands, with steps including preprocessing audio data using **MFCCs** (Mel-Frequency Cepstral Coefficients) and building a **Recurrent Neural Network (RNN)** model.

---

## Dataset: Google Speech Command Dataset
The Google Speech Command dataset includes over 65,000 short audio clips labeled with 30 different commands. This dataset is available for download [here](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz). 

### Instructions:
1. Download the dataset from the provided link.
2. Extract the dataset for further processing.

## Understanding MFCCs

MFCCs, or Mel-Frequency Cepstral Coefficients, are widely used in speech recognition as they represent the **short-term power spectrum of audio signals**, mimicking human auditory perception. This process transforms raw audio into feature vectors, which are suitable for model input.

### How MFCCs Work:
1. **Pre-emphasis**: Enhances higher frequencies.
2. **Framing**: Divides the audio signal into overlapping segments.
3. **Windowing**: Reduces signal discontinuities at segment edges.
4. **Fourier Transform**: Converts signals into the frequency domain.
5. **Mel Filter Bank**: Emphasizes important frequencies for human hearing.
6. **Logarithm and DCT**: Compresses values and removes correlation between features.

This process converts the raw audio signal into a feature vector that captures the essential characteristics of the speech.

![MFCC Process](https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTlEGzcrExl2WezclKkx76naqC6yVzJPoQN3g&s)

*Figure 1: Overview of the MFCC feature extraction process. This shows how the raw audio signal is transformed into MFCC coefficients, capturing essential speech characteristics.*

## Recurrent Neural Network (RNN) Model

RNNs are neural networks specifically designed to handle sequential data. They are extensively used in applications like speech recognition, language modeling, and image captioning.

### RNN Structure:
1. **Input Layer**: Receives MFCC features as input.
2. **Hidden Layers**: Processes the intermediate data sequentially.
3. **Output Layer**: Produces the predicted label for the current input.
4. **Backpropagation**: Adjusts weights to reduce error.
5. **Challenges**: RNNs face the **vanishing gradient problem**, which affects learning of long-term dependencies.

### Solution:
Advanced RNN architectures like **LSTMs (Long Short-Term Memory)** and **GRUs (Gated Recurrent Units)** address this issue by retaining information over long sequences.

![RNN Architecture](https://stanford.edu/~shervine/teaching/cs-230/illustrations/architecture-rnn-ltr.png?9ea4417fc145b9346a3e288801dbdfdc)

*Figure 2: Standard RNN architecture illustrating how data flows sequentially, with each time step dependent on previous states.*

![RNN, LSTM, and GRU](https://www.researchgate.net/publication/376002442/figure/fig2/AS:11431281207603328@1701259563442/RNN-LSTM-and-GRU-architecture-development-Initialize-the-initial-hidden-state-and-cell.jpg)

*Figure 3: Comparison of RNN, LSTM, and GRU architectures. LSTMs and GRUs can maintain information over longer sequences, helping address the vanishing gradient problem.*

## Train-Validation Split

In machine learning, it’s essential to evaluate model performance on unseen data to ensure generalization. **Training and validation splits** help accomplish this.

### What is the Train-Validation Split?
- **Training Set**: This portion of data is used to train the model, helping it learn relationships between input (MFCCs) and output (spoken command labels).
- **Validation Set**: A smaller data subset used to monitor performance on unseen data and tune hyperparameters to prevent overfitting.

### Google Speech Commands Dataset Split
The Google Speech Commands dataset is divided into:
- **Training Set**: Majority of data used for model training.
- **Validation Set**: A small subset used for performance tuning.

This setup allows for an unbiased evaluation of the model’s generalization ability.

We will now **load the dataset** using TensorFlow Datasets and split it into training and valiation sets.


```python
import tensorflow_datasets as tfds
import pydub

# Load the Google Speech Commands dataset
train_ds, validation_ds = tfds.load(
    'speech_commands',
     split=['train', 'validation'],
     as_supervised=True
) #Return (audio, label) pairs

# Check the size of each split
train_size = len(list(train_ds))
val_size = len(list(validation_ds))

print(f'Training Set Size: {train_size}')
print(f'Validation Set Size: {val_size}')
```


## Preprocessing Audio Data with MFCCs

Before feeding audio data into the RNN model, MFCCs are extracted from each audio sample using the `librosa` library.

### MFCC Matrix
Each audio sample is transformed into a **time vs. frequency matrix**, where:
- **Rows** represent different MFCC coefficients.
- **Columns** represent time frames within the audio clip.

This MFCC matrix serves as input for the RNN.

```python
import librosa
import tensorflow as tf

def preprocess_audio(audio):
    """Extract MFCCs from the audio signal."""
    audio = tf.squeeze(audio).numpy()  # Remove extra dimensions
    mfcss = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=13)  # Extract 13 MFCCS
    return mfcss.T  # Transpose to shape (time_steps, n_mfcc)

# Test the function
for audio, label in train_ds.take(1):
    mfcc_sample = preprocess_audio(audio)

print("MFCC Sample Shape:", mfcc_sample.shape)  # Should print: (time_steps, 13)
```

## Visualizing MFCCs

To better understand how audio is represented, it’s useful to visualize MFCCs. The x-axis denotes **time frames**, and the y-axis shows **MFCC coefficients**.

```python
import matplotlib.pyplot as plt

# Sample MFCC visualization
plt.figure(figsize=(10, 4))
plt.imshow(mfcc_sample, cmap='inferno', aspect='auto')
plt.title('MFCC Features')
plt.xlabel('Time Frames')
plt.ylabel('MFCC Coefficients')
plt.colorbar(label='Amplitude')
plt.show()
```

## Building the RNN Model

Now that we have preprocessed the audio data, we can build a simple RNN model using TensorFlow. We will use the `tf.keras.Sequential` API to define the model architecture.

The RNN will take the MFCCs as input and output the predicted label. We'll use a `SimpleRNN` layer followed by a `Dense` layer for classification.


```python
# List all the class labels from the dataset
commands = set()  # Use a set to collect unique labels

for audio, label in train_ds:
    commands.add(label.numpy())  # Collect unique labels as integers

print(f"Number of unique classes: {len(commands)}")
print(f"Class labels (as integers): {commands}"
```

```python
# Adjust the output layer based on the actual number of classes
num_classes = len(commands)  # Use the detected number of unique labels

model = tf.keras.models.Sequential([
    tf.keras.layers.SimpleRNN(128, input_shape=(None, 13), return_sequences=True, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax') 
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()
```
## Data Preparation and Training

In this step, we will:

- Convert each audio clip into MFCC features using the `preprocess_audio` function.
- Batch the data for efficient training.
- Use the training set for learning and the validation set to monitor performance.

```python
def prepare_data(data):
    """Prepare data by extracting MFCCs and returning (features, label) pairs."""
    audio, label = data
    mfccs = preprocess_audio(audio)  # Extract MFCCs
    return mfccs, label  # Return the features and the label

# Preprocess and batch the training and validation datasets
train_ds = train_ds.map(prepare_data).batch(32).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(prepare_data).batch(32).prefetch(tf.data.AUTOTUNE)
```

We are now ready to train our RNN model using the training dataset and monitor the performance with the validation dataset. Training will run for 10 epochs, but you can experiment with more epochs if needed.

```python
import matplotlib.pyplot as plt

# Plot training and validation accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Model Accuracy')
plt.show()

# Plot training and validation loss
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Model Loss')
plt.show()
```

## Real-Time Speech Recognition
Finally, let's use the trained model to predict **spoken commands** in real-time using audio input from the microphone.

```python
import sounddevice as sd
import numpy as np

def record_audio(duration=1, sr=16000):
    """Record audio from the microphone."""
    print("Recording...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()  # Wait for recording to complete
    return np.squeeze(audio)  # Remove extra dimensions

def recognize_speech():
    """Record audio and predict the spoken command."""
    audio = record_audio()
    mfcc_features = preprocess_audio(audio)
    input_data = np.expand_dims(mfcc_features, axis=0)  # Reshape for model input
    prediction = model.predict(input_data)
    predicted_class = np.argmax(prediction)
    print(f"Predicted Command: {predicted_class}")
```

To test the system:
- Run the recognize_speech() function in your Python environment.
- Speak clearly into the microphone when prompted.
- The function will output the predicted command based on the audio input.

## Notes:
- Noise sensitivity: For better results, run the test in a quiet environment, as background noise may interefere with accuracy.
- Model Accuracy: The accuracy of the prediction may vary based on the quality of your microphone and model training.