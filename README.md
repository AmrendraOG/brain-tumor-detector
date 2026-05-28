# Brain Tumor Detector

A deep learning-based web application that detects and classifies brain tumors from MRI scan images using a trained CNN model. The application is built with Flask and TensorFlow/Keras, allowing users to upload MRI images and get instant predictions.

---

## Features

* Upload MRI brain scan images
* Detect and classify brain tumors
* Simple and clean Flask web interface
* TensorFlow/Keras powered prediction model
* Fast image processing and prediction
* Supports multiple tumor classes

---

## Tumor Classes

The model can classify MRI scans into the following categories:

* Glioma
* Meningioma
* Pituitary Tumor
* No Tumor

---

## Tech Stack

* Python
* Flask
* TensorFlow / Keras
* NumPy
* HTML / CSS

---

## Project Structure

```bash
brain-tumor-detector/
│
├── models/
│   └── model.h5
│   └── segmentation.pth
│
├── templates/
│   └── index.html
│   └── noSegIndex.html
│ 
├── main.py
├── segmentClassify.py
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/AmrendraOG/brain-tumor-detector.git
```

Move into the project directory:

```bash
cd brain-tumor-detector
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Model Download

The trained model file is not included in the repository because of GitHub file size limitations.

Download the trained model from the Google Drive link below and place it inside the `models` folder.

Expected path:

```bash
models/model.h5
```

Drive Link:

[Models Download](https://drive.google.com/drive/folders/17VePnWkAOd-X6yT6vlhznvtuMy-laFSD?usp=sharing)

---

## Run the Application

Start the Flask server:

```bash
python app.py
```

The application will run on:

```bash
http://127.0.0.1:5000
```

---

## How It Works

1. User uploads an MRI scan image
2. Image gets preprocessed and resized
3. The trained CNN model predicts the tumor class
4. Prediction result is displayed on the webpage

---

## Requirements

Example dependencies:

```txt
flask
tensorflow
keras
numpy
pillow
```

---

## Future Improvements

* Better UI/UX
* MRI heatmap visualization
* Cloud deployment
* Mobile responsive design
* Improved model accuracy

---

## Disclaimer

This project is developed for educational and research purposes only. It should not be considered a replacement for professional medical diagnosis.

---

## Author

GitHub: https://github.com/AmrendraOG

---

## Repository

https://github.com/AmrendraOG/brain-tumor-detector
