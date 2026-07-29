# Traffic Sign Recognition System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![License](https://img.shields.io/badge/License-MIT-green)

A production-ready Traffic Sign Recognition system using an SE-CNN attention model, Grad-CAM explainability, and a polished offline Streamlit UI.

## Screenshot

Add screenshots of the Streamlit interface here after running the app.

## Features

- Custom CNN with Squeeze-and-Excitation attention blocks
- Grad-CAM heatmaps for explainable AI predictions
- Top-3 predictions with confidence bars
- Single-image and batch prediction modes
- Downloadable JSON prediction reports
- Training history chart displayed in the app
- Preprocessing visualizer for original, resized, and normalized images
- Dark premium Streamlit UI

## Folder Structure

```text
traffic_sign_recognition/
├── dataset/
│   └── train/
│       ├── Stop/
│       ├── Speed_Limit/
│       ├── Yield/
│       ├── No_Entry/
│       ├── Go_Straight/
│       ├── Turn_Left/
│       ├── Turn_Right/
│       └── Warning/
├── samples/
├── models/
│   ├── train.py
│   └── se_cnn.py
├── utils/
│   ├── gradcam.py
│   ├── preprocess.py
│   └── report.py
├── app.py
├── class_names.pkl
├── model.h5
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
python models/train.py --epochs 50
streamlit run app.py
```

Run commands from inside the `traffic_sign_recognition` folder.

## Dataset Setup

Download the GTSRB dataset from the official benchmark site:

https://benchmark.ini.rub.de/gtsrb_dataset.html

Create the eight selected class folders under `dataset/train/` and place the corresponding images inside:

- `Stop`
- `Speed_Limit`
- `Yield`
- `No_Entry`
- `Go_Straight`
- `Turn_Left`
- `Turn_Right`
- `Warning`

For demo mode, add 2-3 representative images per class into `samples/` or class-specific subfolders like `samples/Stop/`.

## How Grad-CAM Works

Grad-CAM uses gradients from the predicted class flowing into the final convolution layer. The weighted activation map highlights the image regions that most influenced the model, then overlays that heatmap on the original traffic sign image.

## Tech Stack

| Layer | Technology |
| --- | --- |
| Model | TensorFlow, Keras Functional API |
| Attention | Squeeze-and-Excitation blocks |
| Explainability | Grad-CAM, OpenCV |
| UI | Streamlit, custom CSS |
| Data | GTSRB selected classes |
| Reports | JSON |

## Training Outputs

After training, the project saves:

- `model.h5`: best trained model
- `class_names.pkl`: class names in model-output order
- `training_log.csv`: epoch-level metrics
- `training_history.png`: accuracy and loss curves

## Author

Ramagiri Srinath

MCA Final Year Project — ManPower Development College

## License

MIT
