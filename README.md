# Sign Language Detection 🤟

A desktop-based sign language recognition system that uses **MediaPipe Hands** for hand landmark detection and a **scikit-learn classifier** for real-time sign prediction.

The application supports both **live webcam recognition** and **image upload**, with confidence scores, prediction smoothing, and sentence building.

> **Note:** This project is a landmark-based, frame-wise recognizer. It is designed for static hand poses and does not model temporal hand movement.

---

## ✨ Features

- 🎥 **Real-time webcam recognition**
- 🖼️ **Image upload recognition**
- ✋ **Two-hand detection**
- 📍 **126 normalized hand-landmark features** (63 per hand × up to 2 hands)
- 🤖 **Automatic model selection** between Random Forest, SVM (RBF), and MLP
- 📊 **5-fold cross-validation and test evaluation**
- 📈 **Confusion matrix generation**
- 🔤 **Top-3 prediction probabilities**
- 🧠 **Prediction smoothing** for more stable results
- 💬 **Sentence builder** with stable-prediction debouncing
- 🕒 **Configurable operating-time access gate**
- 🖥️ Lightweight **Tkinter desktop GUI**

---

## 🧠 System Overview

The recognition pipeline is:

```
Webcam / Image
      ↓
MediaPipe Hands
      ↓
21 landmarks per detected hand
      ↓
Normalization & handedness handling
      ↓
126-dimensional feature vector
      ↓
Scikit-learn classifier
      ↓
Predicted sign + confidence
      ↓
Smoothing / sentence building
```

### Landmark Features

Each hand contributes:

- 21 landmarks
- X, Y and Z coordinates
- 21 × 3 = **63 features**

For two hands:

- Left hand → 63 features
- Right hand → 63 features
- Total → **126 features**

Missing hands are represented by zero-filled features so the classifier always receives a fixed-size input.

The landmark coordinates are normalized relative to the wrist and palm scale, with handedness-aware X-axis handling. This reduces the effect of hand position, size and left/right orientation.

---

## 🗣️ Supported Vocabulary

The vocabulary is controlled through `LABELS` in `config.py`.

The original project vocabulary includes:

```text
HELLO
YES
NO
THANK_YOU
PLEASE
HELP
STOP
I_LOVE_YOU
```

You can add or remove labels by editing `config.py`, then recollecting suitable samples and retraining the model.

---

## 🤖 Model Training

The training script compares three classifiers:

| Model | Configuration |
|---|---|
| Random Forest | 400 estimators |
| SVM | RBF kernel, probability enabled |
| MLP | 256 → 128 hidden layers |

Model selection is based on **5-fold cross-validation** on the training split.

The selected pipeline is then evaluated on a held-out test set and saved as:

```text
models/sign_model.joblib
```

A confusion matrix is generated at:

```text
models/confusion_matrix.png
```

### Previous Evaluation

In an earlier 8-class training run, the selected **SVM with an RBF kernel** achieved:

- Cross-validation accuracy: **99.05%**
- Held-out test accuracy: **98.17%**

These figures should be treated as results for that specific user-collected dataset and split. They do not establish equivalent performance for unseen users or real-world deployment.

---

## 🖥️ Application

### Live Recognition

The live mode:

1. Captures frames from the webcam.
2. Detects up to two hands using MediaPipe.
3. Extracts normalized landmarks.
4. Predicts the sign and confidence.
5. Smooths predictions across recent frames.
6. Adds a word to the sentence only after it remains stable for a configured number of frames.

### Image Recognition

The upload mode:

- Detects hands in a still image
- Draws hand landmarks and bounding boxes
- Predicts the sign
- Displays the confidence
- Shows the top-3 class scores

---

## 🛠️ Installation

### Recommended Environment

This project was developed and tested using **Python 3.11**.

Create a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

On macOS/Linux, make sure Tkinter is available for the desktop interface.

---

## 🚀 Usage

### 1. Collect Training Data

```bash
python collect_data.py
```

Use the keyboard controls shown by the collector to select labels and record samples.

For reliable training data, vary:

- hand position
- rotation
- distance from camera
- lighting
- background conditions

Aim for several hundred samples per class.

### 2. Train the Model

```bash
python train_model.py
```

This trains the candidate classifiers, evaluates them and saves the best pipeline.

### 3. Run the Application

```bash
python app.py
```

For demonstrations outside the configured access window:

```bash
python app.py --force-unlock
```

### Streamlit deployment

The browser app supports image uploads and camera snapshots. It does not use a
continuous webcam stream. The trained model bundle must be included in the
repository as either `models/sign_model.joblib` or `sign_model.joblib`.

Run locally:

```bash
streamlit run streamlit_app.py
```

To deploy on Streamlit Community Cloud:

1. Push this project to a GitHub repository with the trained model bundle.
2. Create an app from that repository and set the main file to
   `streamlit_app.py`.
3. In Advanced settings, select Python 3.12, then deploy. Do not select Python
   3.13: the pinned MediaPipe version used by this project has no compatible
   Linux wheel for it. Python dependencies are listed in `requirements.txt`;
   Linux libraries required by OpenCV are listed in `packages.txt`.

The Streamlit app observes the same operating hours configured in `config.py`.
Those hours use the machine's local clock; on hosted deployments, check the
server's timezone if the app remains locked.

---

## ⚙️ Configuration

Important settings are stored in `config.py`, including:

- vocabulary / labels
- number of hand features
- detection confidence
- tracking confidence
- classification confidence threshold
- smoothing window
- stable-frame threshold
- camera resolution
- operating hours

Example:

```python
NUM_FEATURES = 126
CONFIDENCE_THRESHOLD = 0.70
SMOOTHING_WINDOW = 12
STABLE_FRAMES_TO_COMMIT = 10
```

---

## 📁 Project Structure

```text
sign-language-detection/
│
├── app.py                # Desktop recognition application
├── collect_data.py       # Webcam-based dataset collection
├── train_model.py        # Model training and evaluation
├── hand_utils.py         # MediaPipe hand detection and features
├── config.py             # Project configuration
├── requirements.txt      # Python dependencies
│
├── data/
│   └── landmarks.csv     # Locally generated training data
│
└── models/
    ├── sign_model.joblib
    └── confusion_matrix.png
```

Generated datasets and evaluation artifacts are excluded from version control.
The current trained model bundle is included at the repository root as
`sign_model.joblib` so the application can load it when deployed.

---

## ⚠️ Limitations

### Static gesture recognition

The classifier works frame-by-frame. Signs whose meaning depends strongly on **motion over time** cannot be represented fully by a single frame.

### Dataset limitations

Training data collected from a small number of users or environments may not generalize well to:

- different users
- different hand shapes
- different cameras
- different lighting
- different backgrounds

### Unknown gestures

A closed-set classifier always chooses one of its known classes. An unfamiliar hand pose can therefore receive a plausible prediction.

A useful future improvement is adding a **NEUTRAL / NONE** class containing non-sign poses.

---

## 🔮 Future Improvements

- Temporal sequence models such as LSTM/GRU/Transformers
- Dynamic sign recognition using frame sequences
- Larger multi-user datasets
- More sign classes
- Unknown/neutral gesture rejection
- Better calibration across different cameras and lighting
- Browser-based deployment
- Text-to-speech output
- Language translation and continuous sentence recognition

---

## 🧰 Technologies Used

- **Python**
- **OpenCV**
- **MediaPipe**
- **NumPy**
- **Pandas**
- **scikit-learn**
- **Joblib**
- **Matplotlib**
- **Tkinter**
- **Pillow**

---

## 👨‍💻 Author

**Vaibhav Nikam**

Electronics and Telecommunication Engineering Student

GitHub: [VN-18](https://github.com/Vn18dev)

---

## 📄 License

This project is intended for educational and research purposes. Add a license file to the repository when you decide how you want the project to be distributed.
