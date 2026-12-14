# Computer Vision

## Labs, Practice and Semester Project

This repository contains my Computer Vision lab work, practical exercises, code implementations, and semester project.

# 📚 Labs and Practice

This section contains my Computer Vision lab tasks and practical implementations to develop an understanding of image processing and computer vision concepts.

# Contents

Lab exercises and practical tasks

Python programming practice

Image processing techniques

Code implementations

Experiments and assignments

# Person and Vehicle Detection using YOLO11n

## 1. Project Overview

This project uses a deep learning model to detect **people and vehicles** in images.

It is developed using YOLO11n (You Only Look Once), a lightweight object detection model from Ultralytics.

The model is fine-tuned using a custom Person and Vehicle dataset.

## 2. Technologies Used

- Python
- Google Colab
- YOLO11n
- Ultralytics
- PyTorch
- OpenCV
- Matplotlib
- Google Drive

## 3. Dataset

**Dataset Name:** YOLO Person Vehicle Detection Dataset (Annotated)

**Download Link:**

https://www.kaggle.com/datasets/haseebhsb/yolo-person-vehicle-detection-dataset-annotated

The dataset contains images and their corresponding YOLO-format annotations.

### Classes

| Class ID | Class Name |
|---|---|
| 0 | Person |
| 1 | Vehicle |

### Dataset Structure

```text
dataset/
├── images/
│   ├── train/
│   └── val/
│
├── labels/
│   ├── train/
│   └── val/
│
└── classes.txt
```

- **Training data:** Used to train the model.
- **Validation data:** Used to evaluate the model.
- **Labels:** Contain object class IDs and bounding-box coordinates.

## 4. Project Folder Structure

The project is stored in Google Drive.

```text
My Drive/
└── PersonVehicleProject/
    │
    ├── Person_Vehicle_Detection.ipynb
    │
    ├── dataset/
    │   └── archive.zip
    │
    └── training_runs/
        └── person_vehicle_detection/
            └── weights/
                ├── best.pt
                └── last.pt
```

**Important files:**

- `Person_Vehicle_Detection.ipynb`: Contains the project code.
- `archive.zip`: Original dataset backup.
- `best.pt`: Best trained model checkpoint.
- `last.pt`: Final training checkpoint.

## 5. How to Run the Project

### Step 1: Open Google Colab

Open:

https://colab.research.google.com/

Open your notebook from Google Drive:

`PersonVehicleProject/Person_Vehicle_Detection.ipynb`

### Step 2: Enable GPU

Go to:

Runtime → Change runtime type → T4 GPU (if available).

### Step 3: Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Step 4: Install Ultralytics

```python
!pip install ultralytics
```

### Step 5: Load the Trained Model

You do not need to train the model again if `best.pt` already exists.

```python
from ultralytics import YOLO

best_model = YOLO(
    "/content/drive/MyDrive/PersonVehicleProject/training_runs/person_vehicle_detection/weights/best.pt"
)

print("Model loaded successfully!")
```

### Step 6: Upload a Test Image

```python
from google.colab import files

uploaded = files.upload()
image_path = next(iter(uploaded.keys()))
```

### Step 7: Perform Object Detection

```python
results = best_model.predict(
    source=image_path,
    conf=0.25,
    save=True
)
```

### Step 8: Display the Result

```python
import matplotlib.pyplot as plt

result_image = results[0].plot()

plt.figure(figsize=(12, 8))
plt.imshow(result_image[:, :, ::-1])
plt.axis("off")
plt.title("Person and Vehicle Detection")
plt.show()
```

The model will display detected people and vehicles with bounding boxes and confidence scores.

## 6. Training the Model

To train the model again, the dataset must be extracted and its paths configured.

Install the required packages:

```python
!pip install ultralytics pyyaml
```

Load the pretrained YOLO11n model:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
```

Train the model:

```python
results = model.train(
    data=corrected_yaml,
    epochs=30,
    imgsz=640,
    batch=16,
    name="person_vehicle_detection",
    project="/content/drive/MyDrive/PersonVehicleProject/training_runs",
    exist_ok=True
)
```

The best model weights are saved in Google Drive.

**Note:** `corrected_yaml` must first be created using the dataset paths and class names described in the notebook.

## 7. Model Information

| Property | Value |
|---|---|
| Model | YOLO11n |
| Model Type | Object Detection |
| Model Variant | Nano |
| Framework | Ultralytics |
| Number of Classes | 2 |
| Epochs | 30 |
| Image Size | 640 × 640 |
| Batch Size | 16 |
| Parameters | 2,597,294 |
| GFLOPs | 6.4 |
| Weights File | best.pt |
| Weights Size | 5.23 MB |

## 8. Evaluation Results

The model was evaluated on 400 validation images containing 791 labeled objects.

| Metric | Result |
|---|---:|
| Precision | 89.03% |
| Recall | 76.70% |
| mAP50 | 86.94% |
| mAP50-95 | 64.66% |

### Class-wise Results

| Class | Precision | Recall | mAP50 |
|---|---:|---:|---:|
| Person | 90.2% | 72.9% | 87.8% |
| Vehicle | 87.9% | 80.5% | 86.1% |

## 9. Important Notes

1. The Google Colab runtime uses temporary storage. Files saved in `/content` may disappear when the session resets.
2. The notebook and trained model weights are stored permanently in Google Drive.
3. After a runtime reset, install Ultralytics, mount Google Drive, and load `best.pt` again.
4. You do not need to upload or extract the dataset again for prediction.
5. You do not need to train the model again unless you want to improve or update it.
6. Keep a backup of `best.pt` and the original dataset ZIP.
7. Check the dataset's license and usage terms before redistributing it.

## 10. Official Resources

- **Dataset:** https://www.kaggle.com/datasets/haseebhsb/yolo-person-vehicle-detection-dataset-annotated
- **Ultralytics GitHub:** https://github.com/ultralytics/ultralytics
- **Ultralytics Documentation:** https://docs.ultralytics.com/
- **Google Colab:** https://colab.research.google.com/

---

**Project:** Person and Vehicle Detection using YOLO11n  
**Environment:** Google Colab  
**Model Weights:** best.pt
