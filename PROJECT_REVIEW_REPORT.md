# Traffic Sign Recognition Using CNN - Senior Engineer Review

Prepared for: Ramagiri Srinath  
Branch: MCA  
Academic Year: 2024-2026  
Project path: `C:\MyCode\withAngela\traffic_sign_recognition`

## 1. High-Level Summary

This project is a Traffic Sign Recognition system built with Python, TensorFlow/Keras, and Streamlit. Its primary purpose is to classify traffic sign images into 8 selected classes using a trained Squeeze-and-Excitation CNN model, then explain predictions with Grad-CAM heatmaps.

The project has three major parts:

1. Model architecture: `models/se_cnn.py` defines the SE-CNN neural network.
2. Training pipeline: `models/train.py` trains the model on `dataset/train`, saves `model.h5`, `class_names.pkl`, `training_log.csv`, and `training_history.png`.
3. User interface: `app.py` loads the saved model and provides single-image prediction, batch prediction, model info, Grad-CAM visualization, preprocessing preview, and JSON report download.

Current validation observations:

- The saved model loads successfully.
- Model input shape is `(None, 64, 64, 3)`.
- Model output shape is `(None, 8)`.
- Model parameters: `2,196,534`.
- Dataset contains 21,127 images across 8 classes.
- A random balanced sample of 160 images gave 100.00% accuracy.
- The latest training log row shows training accuracy around 99.98% and validation accuracy around 98.98%.

Overall, the project is functional and presentation-ready, but it needs a few engineering corrections before it should be described as production-grade.

## 2. Step-by-Step Explanation

### 2.1 Project Startup and App Initialization

`app.py` is the main Streamlit application.

Lines 5-24 import libraries and helper functions. Streamlit is used for the UI, TensorFlow loads the trained model, PIL handles images, and helper modules provide preprocessing, Grad-CAM, and report generation.

Lines 26-31 define important project paths:

- `MODEL_PATH`: points to `model.h5`.
- `CLASS_NAMES_PATH`: points to `class_names.pkl`.
- `TRAINING_HISTORY_PATH`: points to `training_history.png`.
- `DATASET_DIR`: points to `dataset/train`.
- `SAMPLES_DIR`: points to `samples`.

Lines 32-51 define fallback class names and display icons. The saved `class_names.pkl` is more important than this fallback because it preserves the exact output order learned during training.

Lines 54-130 configure the Streamlit page and inject custom CSS. This gives the app its dark theme, cards, confidence colors, sidebar styling, and prediction badges.

### 2.2 Loading the Model and Classes

`load_model()` in `app.py` lines 133-142 checks whether `model.h5` exists. If it exists, TensorFlow loads the trained model. Streamlit caches this result using `@st.cache_resource`, so the model is not reloaded on every UI interaction.

`load_class_names()` in lines 145-155 loads `class_names.pkl`. This file is essential because the model predicts numeric indexes, and those indexes must be mapped to the correct class labels.

Example:

```text
Prediction vector: [0.01, 0.95, 0.02, ...]
Highest index: 1
class_names[1]: No_Entry
Final label: No_Entry
```

### 2.3 Single Image Prediction Flow

The user selects `Single Image` mode in the sidebar. This calls `single_image_mode()` in `app.py`.

Execution flow:

1. User uploads an image or clicks `Try Demo Image`.
2. The app reads the image with PIL and converts it to RGB.
3. The app shows the image and metadata.
4. User clicks `Analyze Image`.
5. `render_single_result()` calls `predict_image()`.
6. `predict_image()` calls `preprocess_image()`.
7. The model predicts class probabilities.
8. The app sorts predictions and shows Top 3 results.
9. Grad-CAM is generated for explanation.
10. A JSON report can be downloaded.

The core prediction logic is in `predict_image()`:

```python
image_array = preprocess_image(image)
predictions = model.predict(image_array, verbose=0)[0]
top_indices = predictions.argsort()[-3:][::-1]
```

This converts the image into the model's expected format, predicts probabilities, and selects the top 3 classes.

### 2.4 Batch Prediction Flow

`batch_predict_mode()` allows 1 to 20 uploaded images.

Execution flow:

1. User uploads multiple images.
2. User clicks `Analyze All`.
3. The app loops through each uploaded file.
4. Each image is predicted individually.
5. Results are displayed in a 3-column grid.
6. The app calculates class counts and average confidence.
7. A bar chart shows prediction distribution.

This is useful for demonstrations, but it can be optimized by predicting all images in one model call instead of calling `model.predict()` repeatedly.

### 2.5 Model Info Flow

`model_info_mode()` displays:

- Model architecture name.
- Dataset type.
- Input size.
- Number of parameters.
- Total classes.
- Training history image.
- Keras model summary.
- Dataset class distribution.
- Class sample images.

This is useful for viva/project preparation because it explains both the model and the dataset.

### 2.6 Training Flow

`models/train.py` is used when training the model.

Execution flow:

1. `parse_args()` reads `--epochs` and `--batch_size`.
2. `build_generators()` reads images from `dataset/train`.
3. Images are resized to `64 x 64`.
4. Images are normalized using `rescale=1.0 / 255.0`.
5. Data augmentation applies rotation, zoom, shifting, and brightness changes.
6. 80% of images are used for training and 20% for validation.
7. `save_class_names()` saves the model-output class order.
8. `build_se_cnn()` creates the CNN architecture.
9. `model.fit()` trains the model.
10. The model and history chart are saved.

### 2.7 CNN Architecture Flow

`models/se_cnn.py` defines a Squeeze-and-Excitation CNN.

The architecture is:

```text
Input 64 x 64 x 3
  -> Conv block 1: 32 filters + SE attention + pooling
  -> Conv block 2: 64 filters + SE attention + pooling
  -> Conv block 3: 128 filters + SE attention + pooling
  -> Dropout
  -> Flatten
  -> Dense 256
  -> Dropout
  -> Dense num_classes with softmax
```

The SE block improves the CNN by learning which feature channels are more important. This is better than a plain CNN because the network can emphasize useful visual features and reduce weaker ones.

### 2.8 Preprocessing Flow

`utils/preprocess.py` prepares images for inference.

Important steps:

1. Convert input to RGB.
2. Resize image to `64 x 64`.
3. Convert image to NumPy array.
4. Normalize pixel values from `0-255` to `0-1`.
5. Add a batch dimension.

Final model input shape:

```text
(1, 64, 64, 3)
```

### 2.9 Grad-CAM Flow

`utils/gradcam.py` explains model predictions.

Execution flow:

1. Find the last convolution layer.
2. Build a temporary model that outputs convolution features and predictions.
3. Use gradients to find which feature-map areas influenced the chosen class.
4. Create a heatmap.
5. Overlay heatmap on the original image.

The result helps answer: "Where did the model look when making this prediction?"

### 2.10 Report Generation

`utils/report.py` creates a JSON report containing:

- Timestamp.
- Filename.
- Top predicted class.
- Top confidence score.
- Top 3 predictions.
- Grad-CAM availability.
- Model type.
- Dataset description.

This improves project completeness because predictions are not only displayed but can also be exported.

## 3. Key Issues & Bugs

### Issue 1: Default class order can produce wrong labels

Severity: High

`app.py` has fallback class names that do not match the trained class order. The saved class order is:

```python
['Go_Straight', 'No_Entry', 'Speed_Limit', 'Stop', 'Turn_Left', 'Turn_Right', 'Warning', 'Yield']
```

The fallback list is:

```python
['Stop', 'Speed_Limit', 'Yield', 'No_Entry', 'Go_Straight', 'Turn_Left', 'Turn_Right', 'Warning']
```

If `class_names.pkl` is missing or corrupted, the model will still run, but prediction labels may be wrong.

Recommended fix: fail clearly if `class_names.pkl` is missing, or set the fallback to the exact training order.

### Issue 2: Validation data uses augmentation

Severity: High

In `models/train.py`, the same `ImageDataGenerator` is used for both training and validation. Because the generator includes augmentation, validation images can also be randomly rotated, shifted, zoomed, or brightened.

Validation data should be stable and should usually only be rescaled.

Recommended fix: use one generator for training augmentation and another generator for validation rescaling only.

### Issue 3: Final model save may overwrite best checkpoint

Severity: Medium

The callback saves the best model by `val_accuracy`, but after training, the code calls:

```python
model.save(str(PROJECT_ROOT / "model.h5"))
```

This can overwrite the best checkpoint with the final epoch model. If the final epoch is worse than the best epoch, the saved model may not be the best model.

Recommended fix: either remove the final save or reload/save the best checkpoint intentionally.

### Issue 4: Unsafe HTML rendering with user-controlled values

Severity: Medium

The app uses `unsafe_allow_html=True` and inserts values such as filenames into HTML. Uploaded filenames should be escaped before being placed into HTML.

Recommended fix: use `html.escape()` for filename, class names, and other user-controlled text.

### Issue 5: Pickle loading has security risk

Severity: Medium

`class_names.pkl` is loaded with `pickle`. Pickle can execute arbitrary code if the file is malicious.

For a local academic project this is acceptable, but for production, use JSON instead.

Recommended fix: save class names as `class_names.json`.

### Issue 6: Grad-CAM hides all exceptions

Severity: Low to Medium

`generate_gradcam()` catches every exception and silently returns the original image. This prevents app crashes, but it also hides real bugs.

Recommended fix: log the exception or return a status flag such as `(image, gradcam_available)`.

### Issue 7: Hard-coded comparison values

Severity: Low

The model info page shows Basic CNN vs SE-CNN values as hard-coded text. These values may not match actual training results.

Recommended fix: calculate these from actual experiment logs or clearly label them as illustrative.

### Issue 8: Dataset class imbalance

Severity: Medium

Dataset distribution is highly imbalanced:

```text
Speed_Limit: 12,781
Turn_Left: 421
Turn_Right: 690
Stop: 781
```

This can bias the model toward larger classes. Current results are strong, but imbalance should still be discussed in the project analysis.

Recommended fix: use class weights, oversampling, or targeted augmentation for smaller classes.

### Issue 9: No independent test set

Severity: Medium

The project uses a validation split from `dataset/train`. For stronger academic evaluation, use a separate `dataset/test` folder.

Recommended fix: add independent test evaluation and confusion matrix.

### Issue 10: Batch prediction is not vectorized

Severity: Low

Batch mode loops through images and calls `model.predict()` one image at a time. This is simple but slower.

Recommended fix: preprocess images into one NumPy batch and call `model.predict(batch)` once.

## 4. Code Quality & Style

Positive points:

- Code is split into reasonable modules: app, model, preprocessing, Grad-CAM, report.
- Function names are mostly clear and descriptive.
- Type hints are used in many places.
- Streamlit caching is used for model loading.
- The UI has useful modes: single prediction, batch prediction, model info.
- The project includes training artifacts and logs.

Areas to improve:

1. `app.py` is large and mixes UI, inference, configuration, styling, and reporting logic. It would be cleaner to split it into smaller modules such as `ui.py`, `inference.py`, and `config.py`.
2. CSS is embedded directly in `app.py`. Moving it to a separate file would improve readability.
3. Error handling often catches broad `Exception`. This is acceptable for UI fallback, but logs should be added.
4. `DEFAULT_CLASS_NAMES` is dangerous because its order differs from training output.
5. `unsafe_allow_html=True` is used frequently. It should be limited and sanitized.
6. The model file uses legacy `.h5` format. Keras now recommends `.keras` format for newer projects.
7. The report uses UTC timestamp, which is good technically, but for local reports it may also be useful to include local timezone.
8. There are no automated tests. Even a small test file would improve reliability.

Suggested architecture:

```text
traffic_sign_recognition/
  app.py
  config.py
  inference.py
  ui/
    sidebar.py
    single_image.py
    batch.py
    model_info.py
  models/
    se_cnn.py
    train.py
  utils/
    preprocess.py
    gradcam.py
    report.py
    evaluation.py
```

## 5. Performance & Optimization

### Model loading

Current:

```python
tf.keras.models.load_model(MODEL_PATH)
```

Optimization:

```python
tf.keras.models.load_model(MODEL_PATH, compile=False)
```

For inference, compilation is not needed. This can reduce load time and avoid warnings about compiled metrics.

### Demo image scanning

`get_demo_images()` recursively scans `samples` and potentially the full dataset each time the demo button is clicked.

Optimization: cache the result using `@st.cache_data`.

### Batch prediction

Current batch mode predicts images one by one. This creates repeated TensorFlow overhead.

Optimization: preprocess all uploaded images into one batch array and call `model.predict(batch)` once.

### Dataset counting

`class_distribution()` counts images every time model info is rendered.

Optimization: cache the result unless the dataset changes.

### Training performance

The model is trained on CPU in native Windows TensorFlow 2.21, according to the environment warning. GPU support for native Windows TensorFlow 2.11+ is not available.

Optimization options:

- Use WSL2 for GPU TensorFlow.
- Use TensorFlow DirectML if compatible.
- Use a smaller model for faster iteration.
- Use callbacks and early stopping, which the project already does.

### Model format

Use `.keras` format for future model saves:

```python
model.save("model.keras")
```

This is the current recommended Keras format.

## 6. Suggested Refactored Code

The following snippets show targeted improvements. They are intentionally focused so you can apply them safely without rewriting the whole project.

### 6.1 Safer class loading and faster model loading

```python
# app.py
import json
from html import escape

EXPECTED_CLASS_NAMES = [
    "Go_Straight",
    "No_Entry",
    "Speed_Limit",
    "Stop",
    "Turn_Left",
    "Turn_Right",
    "Warning",
    "Yield",
]


@st.cache_resource(show_spinner=False)
def load_model() -> tf.keras.Model | None:
    """Load the trained model for inference only.

    compile=False is used because the Streamlit app does not train the model.
    This makes loading faster and avoids metric compilation warnings.
    """
    if not MODEL_PATH.exists():
        st.error("model.h5 was not found. Train the model first.")
        return None

    try:
        return tf.keras.models.load_model(MODEL_PATH, compile=False)
    except Exception as exc:
        st.error(f"Could not load model.h5: {escape(str(exc))}")
        return None


@st.cache_data(show_spinner=False)
def load_class_names() -> list[str]:
    """Load class names and validate that the output order is safe."""
    if not CLASS_NAMES_PATH.exists():
        st.error("class_names.pkl is missing. Prediction labels cannot be trusted.")
        return EXPECTED_CLASS_NAMES

    try:
        with CLASS_NAMES_PATH.open("rb") as file:
            class_names = list(pickle.load(file))
    except Exception as exc:
        st.error(f"Could not load class names: {escape(str(exc))}")
        return EXPECTED_CLASS_NAMES

    if len(class_names) != len(EXPECTED_CLASS_NAMES):
        st.warning("Class count does not match the expected model output count.")

    return class_names
```

Why this is better:

- Prevents silent wrong labels when `class_names.pkl` is missing.
- Uses the correct trained class order as fallback.
- Loads the model faster for inference.
- Escapes error text before displaying in HTML-capable UI.

### 6.2 Cached demo image discovery

```python
@st.cache_data(show_spinner=False)
def get_demo_images() -> list[Path]:
    """Return demo images without repeatedly scanning folders."""
    extensions = ("*.jpg", "*.jpeg", "*.png")

    for root in (SAMPLES_DIR, DATASET_DIR):
        if not root.exists():
            continue

        images = []
        for extension in extensions:
            images.extend(root.rglob(extension))

        if images:
            return sorted(images)

    return []
```

Why this is better:

- Avoids repeated filesystem scanning.
- Keeps demo selection stable and predictable.
- Still supports fallback from `samples` to `dataset/train`.

### 6.3 Safer metadata rendering

```python
from html import escape


def render_image_metadata(metadata: dict[str, str]) -> None:
    """Render image metadata safely inside custom HTML."""
    filename = escape(str(metadata["filename"]))
    size = escape(str(metadata["size"]))
    image_format = escape(str(metadata["format"]))

    st.markdown(
        f"""
        <div class="card">
            <strong>Filename:</strong> {filename}<br>
            <strong>Size:</strong> {size}<br>
            <strong>Format:</strong> {image_format}
        </div>
        """,
        unsafe_allow_html=True,
    )
```

Why this is better:

- Prevents uploaded filenames from being interpreted as HTML.
- Keeps your custom card design.

### 6.4 Correct training and validation generators

```python
def build_generators(batch_size: int):
    """Create separate train and validation generators.

    Training data uses augmentation.
    Validation data only uses rescaling so validation results are stable.
    """
    train_dir = PROJECT_ROOT / "dataset" / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=False,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
        validation_split=0.2,
    )

    validation_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.2,
    )

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(64, 64),
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42,
    )

    validation_generator = validation_datagen.flow_from_directory(
        train_dir,
        target_size=(64, 64),
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=42,
    )

    return train_generator, validation_generator
```

Why this is better:

- Validation metrics become more trustworthy.
- Results are easier to explain in project viva.

### 6.5 Prevent overwriting the best model

```python
best_model_path = PROJECT_ROOT / "model.keras"

callbacks = [
    ModelCheckpoint(
        str(best_model_path),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    ),
    EarlyStopping(
        monitor="val_accuracy",
        patience=10,
        restore_best_weights=True,
        mode="max",
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        patience=5,
        factor=0.5,
        min_lr=1e-6,
        verbose=1,
    ),
    CSVLogger(str(PROJECT_ROOT / "training_log.csv")),
]

history = model.fit(
    train_generator,
    epochs=args.epochs,
    validation_data=validation_generator,
    callbacks=callbacks,
)

# Save final restored best weights intentionally.
model.save(str(best_model_path))
```

Why this is better:

- Uses one metric consistently for checkpointing and early stopping.
- Uses modern `.keras` format.
- Makes final save intentional instead of accidentally replacing the best checkpoint.

### 6.6 Vectorized batch prediction

```python
def predict_many_images(
    model: tf.keras.Model,
    class_names: list[str],
    images: list[Image.Image],
) -> list[list[dict[str, float | str]]]:
    """Predict multiple images in one TensorFlow call."""
    batch = np.vstack([preprocess_image(image) for image in images])
    predictions = model.predict(batch, verbose=0)

    all_results = []
    for prediction in predictions:
        top_indices = prediction.argsort()[-3:][::-1]
        top3 = [
            {
                "class": class_names[index] if index < len(class_names) else f"Class_{index}",
                "confidence": float(prediction[index]),
            }
            for index in top_indices
        ]
        all_results.append(top3)

    return all_results
```

Why this is better:

- Reduces repeated TensorFlow prediction overhead.
- Makes batch prediction faster and cleaner.

### 6.7 Grad-CAM with explicit status

```python
def safe_generate_gradcam(
    model: Model,
    img_array: np.ndarray,
    class_idx: int,
    last_conv_layer_name: str,
) -> tuple[np.ndarray, bool, str | None]:
    """Generate Grad-CAM and return status instead of hiding failures."""
    try:
        gradcam = generate_gradcam(model, img_array, class_idx, last_conv_layer_name)
        return gradcam, True, None
    except Exception as exc:
        original = np.squeeze(img_array, axis=0)
        if original.max() <= 1.0:
            original = original * 255
        fallback = np.uint8(np.clip(original, 0, 255))
        return fallback, False, str(exc)
```

Why this is better:

- The UI can tell the user whether Grad-CAM actually worked.
- Bugs are easier to debug.

## Final Senior Engineer Assessment

The project is strong for an MCA academic submission. It has a working trained CNN model, a usable Streamlit interface, explainable AI through Grad-CAM, batch prediction, model summary, and downloadable reports.

The most important improvements are:

1. Fix validation generator so validation data is not augmented.
2. Prevent fallback class order from producing wrong labels.
3. Avoid overwriting the best model checkpoint.
4. Add a separate test set and confusion matrix.
5. Sanitize HTML values in the Streamlit UI.
6. Add basic automated tests.

If these are addressed, the project will be much stronger technically and easier to defend during review or viva.
