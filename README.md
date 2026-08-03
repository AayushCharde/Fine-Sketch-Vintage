# Fine-Sketch-Vintage

A real-time hand-drawn sketch recognition application powered by deep learning. Draw on a canvas and the AI predicts what you're sketching — instantly.

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)

## Features

- **Real-time Prediction** — Recognizes sketches as you draw on the canvas
- **Deep Learning Model** — CNN trained with Keras/TensorFlow on the Quick, Draw! dataset
- **Web Interface** — Interactive drawing canvas served via Flask
- **Multiple Categories** — Supports recognition across multiple sketch categories

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Framework | TensorFlow / Keras |
| Model | CNN (Convolutional Neural Network) |
| Dataset | Google Quick, Draw! |
| Web Server | Flask |
| Model Format | `.keras` (saved model) |

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/AayushCharde/Fine-Sketch-Vintage.git
   cd Fine-Sketch-Vintage
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   python app.py
   ```

4. Open the local URL displayed in your terminal to start drawing.

## Project Structure

```
Fine-Sketch-Vintage/
├── app.py                  # Flask web server and prediction logic
├── Fine_Sketch_M2.ipynb    # Model training notebook
├── quickdraw_model.keras   # Pre-trained model
├── categories.json         # Supported sketch categories
└── requirements.txt        # Python dependencies
```

## How It Works

1. The CNN model is trained on Google's Quick, Draw! dataset using the notebook (`Fine_Sketch_M2.ipynb`)
2. The trained model (`quickdraw_model.keras`) is loaded by the Flask server
3. Users draw on an HTML canvas in the browser
4. The drawing is sent to the server, preprocessed, and fed into the model
5. The predicted category is returned and displayed in real-time

## License

This project is open source and available under the [GNU GPLv3 License](LICENSE).
