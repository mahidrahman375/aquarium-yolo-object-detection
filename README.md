# Aquarium Object Detection Using YOLO11s

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![YOLO11](https://img.shields.io/badge/Model-YOLO11s-purple)
![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-green)
![License](https://img.shields.io/badge/License-AGPL--3.0-blue)

An end-to-end computer vision pipeline for multi-class aquatic animal detection using **YOLO11s**, covering COCO annotation preprocessing, transfer learning, model evaluation, and video-based inference.

---

## Project Overview

This project implements a multi-class object detection system capable of detecting and localizing seven categories of aquatic and aquarium-associated animals using the YOLO11s object detection architecture.

The model was fine-tuned using pretrained YOLO11s weights on a COCO-annotated Aquarium dataset. The pipeline covers dataset inspection, COCO-to-YOLO annotation conversion, GPU-accelerated model training, independent test-set evaluation, class-wise performance analysis, image prediction, and video inference.

The primary objective is to explore the application of deep learning and computer vision techniques in aquatic animal recognition and automated visual monitoring.

## Objectives

- Develop a multi-class object detection system using YOLO11s.
- Convert COCO-format annotations into YOLO-compatible bounding box labels.
- Apply transfer learning using pretrained model weights.
- Implement data augmentation during model training.
- Evaluate detection performance on independent validation and test sets.
- Analyze class-wise detection performance and model limitations.
- Perform object detection on static images and video sequences.

## Dataset

The project uses an Aquarium object detection dataset containing **638 images and 4,815 annotated object instances** across seven object categories.

### Dataset Distribution

| Dataset Split | Images | Object Instances |
|:---|---:|---:|
| Training | 448 | 3,324 |
| Validation | 127 | 909 |
| Testing | 63 | 582 |
| **Total** | **638** | **4,815** |

### Object Categories

1. Fish
2. Jellyfish
3. Penguin
4. Puffin
5. Shark
6. Starfish
7. Stingray

The original annotations were provided in COCO JSON format and converted into YOLO format.

Bounding box coordinates were normalized using the image dimensions and represented as:

`class_id x_center y_center width height`

The conversion pipeline also handles category-name normalization, image matching, bounding-box clipping, and invalid annotation filtering.

For dataset attribution, licensing information, and directory requirements, see [DATASET.md](DATASET.md).

## Methodology

The complete pipeline consists of six major stages:

1. **Dataset Loading and Verification:** Identify dataset directories, annotation files, image folders, and video input.
2. **Annotation Conversion:** Convert COCO JSON annotations into normalized YOLO-format bounding box labels.
3. **Model Initialization:** Load pretrained YOLO11s weights and adapt the detection head to seven classes.
4. **Transfer Learning:** Fine-tune the model using GPU acceleration and data augmentation.
5. **Model Evaluation:** Evaluate validation and test performance using precision, recall, mAP@50, and mAP@50–95.
6. **Inference:** Generate object detection predictions on test images and video frames.

## Experimental Configuration

The model was trained using the following configuration:

| Parameter | Configuration |
|:---|:---|
| Architecture | YOLO11s |
| Pretrained Weights | `yolo11s.pt` |
| Training Epochs | 20 |
| Input Resolution | 640 × 640 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Initial Learning Rate | 0.001 |
| Final LR Factor | 0.01 |
| Weight Decay | 0.0005 |
| Learning Rate Scheduler | Cosine |
| Warm-up Epochs | 2 |
| Mixed Precision (AMP) | Enabled |
| Mosaic Augmentation | 1.0 |
| Close Mosaic | Last 5 Epochs |
| MixUp | Disabled |
| Horizontal Flip | 0.5 |
| Random Seed | 42 |
| GPU | NVIDIA Tesla T4 |

### Training Environment

| Component | Version / Environment |
|:---|:---|
| Platform | Kaggle Notebooks |
| Python | 3.13.15 |
| PyTorch | 2.11.0+cu128 |
| Ultralytics | 8.4.192 |
| CUDA | 12.8 |

## Experimental Results

### Overall Model Performance

The best checkpoint (`best.pt`) was evaluated on the validation and independent test splits.

| Evaluation Metric | Validation | Test |
|:---|---:|---:|
| Precision | 79.40% | **80.41%** |
| Recall | 71.50% | **73.66%** |
| mAP@50 | 77.10% | **80.15%** |
| mAP@50–95 | 48.60% | **49.94%** |

The model achieved a test **mAP@50 of 80.15%** and **mAP@50–95 of 49.94%** after 20 training epochs.

These metrics indicate promising baseline detection performance, although localization quality and generalization still leave room for improvement.

### Class-wise Test Performance

| Class | AP@50 | AP@50–95 |
|:---|---:|---:|
| Fish | 73.28% | 45.68% |
| Jellyfish | 88.57% | 55.88% |
| Penguin | 77.37% | 34.01% |
| Puffin | 52.72% | 28.89% |
| Shark | 85.07% | 62.00% |
| Starfish | **95.71%** | **62.08%** |
| Stingray | 88.31% | 61.07% |

**Key observations:**

- Starfish achieved the highest AP@50 at 95.71%.
- Puffin showed the lowest detection performance, with an AP@50 of 52.72%.
- Jellyfish and stingray also demonstrated relatively strong detection performance.
- Performance varies across classes, suggesting potential effects from class distribution, visual complexity, and object characteristics.

## Training Visualization

Training and validation performance were monitored throughout the 20-epoch experiment.

The following visualization illustrates the progression of training losses and validation mAP.

![Training Curves](assets/training_curves.png)

## Confusion Matrix

The test-set confusion matrix provides a class-level view of detection outcomes and classification errors.

![Test Confusion Matrix](assets/confusion_matrix.png)

## Sample Predictions

Representative predictions on unseen test images demonstrate the model's ability to localize aquatic animals and assign corresponding class labels.

![YOLO11s Test Predictions](assets/test_predictions.png)

## Video Demonstration

The trained model was evaluated on a separate test video containing **900 frames**.

Frame-by-frame object detection was performed using the trained YOLO11s model, generating an annotated output video.

**[View Annotated Detection Video](assets/detection_demo.mp4)**

The video inference pipeline uses a confidence threshold of 0.25 and an NMS IoU threshold of 0.50.

Note: This implementation performs frame-wise object detection and does not include persistent multi-object tracking.

## Technologies Used

| Technology | Purpose |
|:---|:---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Ultralytics YOLO11 | Object detection architecture |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| Pandas | Experimental data analysis |
| Matplotlib | Training and evaluation visualization |
| PyYAML | Dataset configuration |
| Kaggle | GPU-accelerated environment |

## Repository Structure

```text
aquarium-object-detection-yolo11/
│
├── notebooks/
│   └── aquarium_yolo11s_training.ipynb
│
├── assets/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── test_predictions.png
│   └── detection_demo.mp4
│
├── docs/
│   └── ENVIRONMENT.md
│
├── README.md
├── DATASET.md
├── MODEL_CARD.md
├── requirements.txt
├── CITATION.cff
├── .gitignore
└── LICENSE
```

## Installation

Clone the repository:

```bash
git clone https://github.com/mahidrahman375/aquarium-object-detection-yolo11.git

cd aquarium-object-detection-yolo11
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

For GPU-based execution, install a PyTorch build compatible with your CUDA environment.

## Reproducing the Experiment

To reproduce the experiment:

1. Clone this repository.
2. Download and prepare the original Aquarium COCO dataset.
3. Attach the dataset and `test.mp4` as Kaggle notebook inputs.
4. Open `notebooks/aquarium_yolo11s_training.ipynb`.
5. Configure dataset and video paths if necessary.
6. Enable GPU acceleration in Kaggle.
7. Execute the notebook cells sequentially.
8. Inspect the generated training curves, evaluation metrics, predictions, and annotated video.

The notebook automatically performs COCO-to-YOLO annotation conversion and generates the YOLO dataset configuration.

The experiment was originally conducted in a Kaggle GPU environment using an NVIDIA Tesla T4.

## Limitations

Despite achieving promising baseline results, several limitations remain:

- The dataset contains a relatively limited number of images.
- Class imbalance may influence detection performance.
- Training was restricted to 20 epochs.
- Puffin detection performance requires further improvement.
- Generalization to external underwater datasets has not been evaluated.
- Only one training run with a fixed random seed was conducted.
- Video inference does not include persistent object tracking.

## Future Research Directions

Several directions could extend this baseline into a more comprehensive computer vision study:

- **Class Imbalance:** Investigate sampling strategies and class-aware augmentation.
- **Model Comparison:** Compare YOLO11s against other YOLO variants and object detection architectures.
- **Attention Mechanisms:** Explore attention-based feature extraction for improved visual representation.
- **Small Object Detection:** Investigate improved feature extraction and multi-scale detection strategies.
- **Cross-Dataset Generalization:** Evaluate performance on independent underwater and aquatic animal datasets.
- **Multi-Object Tracking:** Extend frame-level detection to persistent object tracking.
- **Model Optimization:** Explore model pruning, quantization, and edge-device deployment.

## Potential Applications

- Automated aquarium monitoring
- Aquatic animal recognition
- Marine biodiversity monitoring
- Computer vision-assisted ecological research
- Underwater object detection
- Intelligent visual surveillance

## Acknowledgements

This project utilizes the Ultralytics YOLO framework and an Aquarium object detection dataset.

I acknowledge the contributions of the respective framework developers and dataset creators.

## Author

**Yeamin Rahman Mahid**

Computer Science and Engineering Student  
East West University, Dhaka, Bangladesh

**Research Interests:** Machine Learning, Deep Learning, Computer Vision, and Artificial Intelligence.

- GitHub: [@mahidrahman375](https://github.com/mahidrahman375)
- Portfolio: [mah idrahman375.github.io](https://mahidrahman375.github.io/)

## License

This project uses the Ultralytics YOLO11 framework and its pretrained and fine-tuned model weights.

Ultralytics states that its YOLO code, models, training pipelines, and resulting fine-tuned models are covered by AGPL-3.0 by default, unless an Enterprise License is obtained.

Accordingly, this project is intended to be distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**, subject to verification of the applicable dataset and third-party licensing terms.

- [Ultralytics Licensing](https://www.ultralytics.com/license)
- [GNU AGPL-3.0 License](https://www.gnu.org/licenses/agpl-3.0.html)

Third-party datasets and dependencies remain subject to their respective licenses.
