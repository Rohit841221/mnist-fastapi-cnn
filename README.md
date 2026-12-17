# Handwritten Digit Recognition API (CNN + FastAPI)

A deep learning web application and REST API built with **TensorFlow/Keras** and **FastAPI** to classify handwritten digits (`0–9`). The Convolutional Neural Network was trained on 42,000 grayscale images from the MNIST dataset, achieving **98.64% validation accuracy**.

## Features
- **Custom CNN Model:** Built using `Conv2D`, `BatchNormalization`, `MaxPooling2D`, and `Dropout` layers to extract spatial features and reduce overfitting.
- **Image Preprocessing Pipeline:** Automatically converts uploaded images to grayscale, inverts light backgrounds, removes outer border noise, crops bounding boxes, and aligns digits by center-of-mass (`scipy.ndimage`) to match the `28x28` MNIST format.
- **FastAPI Backend & Web UI:** Includes a lightweight HTML upload interface at `/` and a JSON prediction endpoint at `/predict` with interactive Swagger documentation at `/docs`.

## Project Structure
```text
├── main.py                   # FastAPI application and preprocessing pipeline
├── mnist_cnn_model.keras     # Trained Keras CNN model (98.64% val accuracy)
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

## Tech Stack
- **Deep Learning:** TensorFlow, Keras
- **Image Processing:** Pillow (PIL), SciPy, NumPy
- **Backend & API:** FastAPI, Uvicorn

## API Usage

### `POST /predict`
Upload an image file (`multipart/form-data`) to get the predicted digit and confidence score.

**Example Response:**
```json
{
  "digit": 8,
  "confidence": 98.42
}
```

## Local Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the FastAPI server:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

3. Open `http://localhost:8000` in your browser for the web interface, or `http://localhost:8000/docs` for the Swagger API docs.
