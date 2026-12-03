# Weapon Detection System

A Python desktop application for detecting weapons in images and video files. The application uses a Tkinter graphical interface, OpenCV's DNN module for inference, and a Keras model-building/training routine.

> **Important:** This README documents the behavior and file paths expected by the supplied `WeaponDetection.py` source. It does not claim that every model file or dataset is included in this repository. You must obtain the dataset and compatible model assets separately.

---

## 1. Project overview

The application provides a graphical interface with the following operations:

1. Upload a weapon dataset.
2. Generate/load the Keras-based detection model.
3. Select an image and run weapon detection.
4. Select a video and run frame-by-frame weapon detection.
5. Display training accuracy and loss graphs.

The source contains two model-related workflows:

- **Keras model workflow:** `createFRCNNModel()` constructs a CNN with two outputs: bounding-box coordinates and a two-class softmax output. It trains or loads weights from `model/frcnn_model_weights.hdf5`.
- **OpenCV DNN inference workflow:** `loadModel()`, `detectWeapon()`, and `detectVideoWeapon()` load a network using `model/frcn.checkpoints` and `model/frcn_config.cfg`, then run inference on images or video frames.

These are separate pieces of the supplied code. The source does not establish that the Keras model and the OpenCV DNN files are the same trained model or that their formats are interchangeable. Ensure that the configuration and weight files are a matching pair for the network OpenCV is expected to load.

---

## 2. Repository structure

The following is the directory layout expected by the current source code:

```text
Weapon-Detection-System/
│
├── WeaponDetection.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── Dataset/
│   ├── images/
│   │   ├── image_001.jpg
│   │   ├── image_002.jpg
│   │   └── ...
│   │
│   └── annotations/
│       └── xmls/
│           ├── image_001.xml
│           ├── image_002.xml
│           └── ...
│
├── model/
│   ├── frcn_config.cfg
│   ├── frcn.checkpoints
│   ├── frcnn_model_weights.hdf5
│   ├── history.pckl
│   ├── X.txt.npy
│   ├── Y.txt.npy
│   └── bb.txt.npy
│
├── testImages/
│   ├── sample_01.jpg
│   └── ...
│
└── Videos/
    ├── sample_video.mp4
    └── ...
```

Some entries are generated or required only for particular workflows:

- `Dataset/images/` and `Dataset/annotations/xmls/` are read during dataset preprocessing.
- `model/X.txt.npy`, `model/Y.txt.npy`, and `model/bb.txt.npy` are cached processed arrays. The program loads them if `model/X.txt.npy` exists.
- `model/frcnn_model_weights.hdf5` is the Keras weights file checked by the training routine.
- `model/history.pckl` stores the Keras training history used by the graph function.
- `model/frcn_config.cfg` and `model/frcn.checkpoints` are passed to OpenCV's `readNet()` in the inference setup.
- `testImages/` and `Videos/` are initial directories shown in the file-selection dialogs. The code does not automatically populate them.

Create the `model/` directory before running the application. The supplied code does not create it automatically.

---

## 3. Dataset format

### Expected image and annotation pairing

The preprocessing function walks through:

```text
Dataset/annotations/xmls/
```

For each XML file, it reads the image filename from the XML `<filename>` element and then looks for that image under:

```text
Dataset/images/
```

Each annotation file must therefore refer to an image that exists in the images folder. Keep the image names and XML filenames paired consistently.

### Pascal VOC XML fields expected by the code

The source reads these fields from each XML annotation:

- `<filename>` — image filename, including its extension.
- `<object>` — an annotated object.
- `<name>` — object/class name.
- `<bndbox>` — bounding-box container.
- `<xmin>`, `<ymin>`, `<xmax>`, `<ymax>` — box coordinates.

A simplified example of the XML structure expected by the parser is:

```xml
<annotation>
    <filename>image_001.jpg</filename>
    <object>
        <name>weapon</name>
        <bndbox>
            <xmin>50</xmin>
            <ymin>40</ymin>
            <xmax>180</xmax>
            <ymax>220</ymax>
        </bndbox>
    </object>
</annotation>
```

This is an illustrative schema example. Use the actual coordinates and class names from the dataset annotations; do not copy the sample coordinates as real labels.

### Important dataset limitations in the current source

The current preprocessing code has assumptions that you should understand before selecting a dataset:

1. It appends the label `0` for every annotated object (`Y.append(0)`). It therefore does **not** preserve multiple class names from the XML. A dataset with several weapon categories will be treated as one class by this code unless the label-processing logic is changed.
2. The model's classification output is `Dense(2, activation='softmax')`, while the current preprocessing code creates only label `0`. This means the code is not currently implementing a complete multi-class weapon classifier.
3. The preprocessing loop appends one image for every XML object. If an image has multiple annotated objects, the same image can be added more than once, with one bounding box per appended record.
4. The code assumes the XML files are in `Dataset/annotations/xmls/` and images are in `Dataset/images/`. If a downloaded dataset has a different layout, reorganize it or update the paths.
5. The code resizes images to 128 × 128 and converts them from OpenCV BGR to RGB before adding them to the training array.
6. Bounding boxes are converted to normalized values by `convert_bb()`. The function is written around the 128 × 128 resized image dimensions.

### Dataset checklist

Before training, check that:

- Every XML file is valid and can be parsed.
- Every XML `<filename>` refers to an existing image.
- The image and XML filenames match correctly.
- The XML contains the expected bounding-box tags.
- Coordinates are within the original image dimensions.
- The dataset's class labels are understood.
- The dataset's license permits your intended use and redistribution.

---

## 4. Model and detection workflow

### Dataset preprocessing — `uploadDataset()`

When the user selects **Upload Weapon Dataset**, the function checks whether cached arrays already exist:

```text
model/X.txt.npy
model/Y.txt.npy
model/bb.txt.npy
```

If `model/X.txt.npy` exists, it loads the cached arrays. Otherwise, it reads XML annotations, loads the corresponding images, resizes them to 128 × 128, converts their color format, normalizes bounding boxes, and stores the resulting arrays.

The function then reports the number of processed images in the GUI.

**Note:** In the supplied source, the directory selected in the file dialog is assigned to `filename`, but the preprocessing code uses fixed paths beginning with `Dataset/`. Selecting another folder does not change those paths.

### Keras model creation — `createFRCNNModel()`

The function:

1. Splits the arrays into training and test portions.
2. Defines an input tensor of shape `(128, 128, 3)`.
3. Applies convolution, ReLU activation, and max-pooling layers.
4. Flattens the feature maps and applies two dense layers.
5. Creates a four-value bounding-box output and a two-class softmax output.
6. Compiles the model with Adam and mean-squared-error / categorical-cross-entropy losses.
7. Trains for 10 epochs if the expected Keras weights file does not exist; otherwise, it loads those weights.
8. Predicts on the test split and calculates accuracy, precision, recall, and F1 score for the classification output.

The function saves training history to `model/history.pckl` when it trains the model.

The implementation is described here as the CNN/FRCNN-style model present in the source. It should not be assumed to be a canonical Region Proposal Network + Region of Interest pooling Faster R-CNN implementation.

### OpenCV DNN loading — `loadModel()`

The function attempts to load the network using:

```python
cv2.dnn.readNet("model/frcn.checkpoints", "model/frcn_config.cfg")
```

It then sets the class list to `['Weapon']`, obtains output-layer names, calls the Keras model routine, and reports that the weapon detection model is loaded.

The OpenCV inference files must be compatible with OpenCV's DNN loader. The supplied source does not include those files, so obtain the correct matching configuration and weights separately.

### Image detection — `detectWeapon()`

The image workflow:

1. Reads the selected image.
2. Creates a 416 × 416 input blob.
3. Runs the OpenCV network's forward pass.
4. Filters detections using a confidence threshold of `0.5`.
5. Applies Non-Maximum Suppression (NMS).
6. Draws bounding boxes and the class label on the image.
7. Displays the resulting image.

### Video detection — `detectVideoWeapon()`

The video workflow opens a selected video and repeats the inference process for each frame. It draws detected boxes and displays the frames. Press **Q** to stop playback.

### Training graphs — `graph()`

The graph function reads `model/history.pckl` and plots the stored class accuracy and class loss values. This file must exist and contain the expected history keys for the graph to work.

---

## 5. Installation

### Requirements

Create a `requirements.txt` file with the following starting dependencies:

```text
numpy
opencv-python
tensorflow
keras
matplotlib
scikit-learn
```

Tkinter is normally included with standard desktop Python installations. On some Linux distributions it may need to be installed through the operating system's package manager.

The original source imports older Keras APIs, including `keras.utils.np_utils` and `keras.preprocessing.image`. These APIs may not be available in every modern TensorFlow/Keras release. The unpinned requirements above are a starting point, not a verified compatible environment. If installation or imports fail, use a Python/Keras version compatible with the source or update the imports and training code.

### Setup steps

1. Install Python.
2. Clone or download this repository.
3. Open a terminal in the project root.
4. Create and activate a virtual environment.
5. Install dependencies.
6. Create the required folders and place the dataset/model assets in the expected locations.
7. Run the application.

Example commands:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

Run:

```bash
python WeaponDetection.py
```

---

## 6. Using the application

The desktop window contains these controls:

| Button | Function |
|---|---|
| Upload Weapon Dataset | Loads cached arrays or preprocesses the dataset from the fixed `Dataset/` paths |
| Generate & Load Weapon Detection Model | Loads the OpenCV DNN files and invokes the Keras model routine |
| Upload Image | Opens a file picker to select an image |
| Detect Weapon from Image | Runs detection on the selected image |
| Detect Weapon from Video | Opens a video file and runs detection frame by frame |
| FRCNN Weapon Detection Training Accuracy-Loss Graph | Displays training accuracy and loss from the saved history |

Recommended order:

1. Prepare the dataset and model folders.
2. Upload/process the dataset.
3. Generate/load the model.
4. Select an image and run image detection, or select a video and run video detection.
5. View the training graph if a training history file has been generated.

---

## 7. Known issues and checks before relying on results

This README intentionally records important issues visible in the supplied source rather than implying that the application is production-ready.

- **Class handling:** the preprocessing code hardcodes every label to `0`, while the classification head has two outputs. Multi-class datasets require code changes.
- **Bounding-box output:** the model predicts four values, but the shown inference functions use the OpenCV DNN network for boxes. The two workflows are not connected in the source.
- **Model file pairing:** the OpenCV configuration and weights must be a valid matching pair. Their exact provenance is not specified in the Python file.
- **Dataset selection:** the directory chooser does not update the hardcoded dataset paths.
- **Image/video validation:** the source does not robustly handle a cancelled file selection, unreadable image, invalid video, or end-of-video frame.
- **NMS result handling:** the code compares the NMS result to `0` and checks membership in it. OpenCV versions can return NMS indices in different array shapes; this should be normalized before relying on the result.
- **Training/test split:** the training routine creates a split but fits using the full `X`, `bb`, and `Y` arrays with a separate validation split. The held-out split is used for the later prediction metrics.
- **Reproducibility:** no random seed or fixed dependency versions are set.
- **Directory creation:** the code assumes `model/` exists before saving files.
- **Model architecture naming:** the function is named `createFRCNNModel`, but the layers shown are a compact CNN with bounding-box and class outputs; the source does not implement all standard Faster R-CNN components.

Treat reported metrics as results from this implementation and dataset, not as a guarantee of real-world weapon detection performance. Evaluate on a separate, representative test set before making any safety-critical claims.

---

## 8. Large files and GitHub

Datasets, videos, and trained model weights can be large. Avoid committing large files blindly.

A practical approach is to:

- Commit the Python source, README, and dependency file.
- Include a small sample image only if its license allows redistribution.
- Provide dataset download instructions and cite the original dataset page.
- Keep large model weights and datasets out of Git history, or use Git LFS when appropriate.
- Never upload private, restricted, or unlicensed data.

Example `.gitignore`:

```gitignore
.venv/
__pycache__/
*.py[cod]
.DS_Store

# Generated/preprocessed data
Dataset/
Videos/
testImages/
model/*.npy
model/*.hdf5
model/*.pckl
```

If you decide to distribute model assets, remove the relevant ignore entries and document their source, license, and download steps.

---

## 9. Credits and dataset information

Add the exact dataset name, creator, source URL, license, version, and date downloaded after choosing the dataset. The Python source alone does not identify a specific Kaggle dataset or establish its license.

Suggested citation format:

```text
Dataset: [Exact dataset title]
Creator: [Dataset creator]
Source: [Dataset URL]
License: [License shown on the dataset page]
Version/download date: [Version or date]
```

Do not claim that a dataset is included in this repository unless you actually include it.

---

## 10. Future improvements

Possible improvements to a future version include:

- Support multiple weapon classes using the actual XML class names.
- Validate dataset paths, image reads, and annotation coordinates.
- Separate preprocessing, training, inference, and GUI code into modules.
- Add a reproducible dependency lock file.
- Normalize OpenCV NMS outputs consistently.
- Add evaluation using a separate test dataset and object-detection metrics such as IoU and mean Average Precision.
- Save annotated output images and videos.
- Add clear error messages when model files or datasets are missing.

---

## License

Add a project license before publishing. Also verify the license of the dataset and pretrained model files separately; a dataset's license may differ from the project's license.
