# Handwritten-Hijaiyah-Character-Recognition-using-SIFT-and-SVM
An Undergraduate Thesis Project in Machine Learning - State Islamic University (UIN) Sunan Gunung Djati

# 📝 Handwritten Hijaiyah Character Recognition using SIFT and SVM

**An Undergraduate Thesis Project in Machine Learning - State Islamic University (UIN) Sunan Gunung Djati**

## 📌 Project Overview
This repository contains the code implementation for my Machine Learning thesis focused on Optical Character Recognition (OCR). The objective of this project is to accurately classify handwritten Arabic (Hijaiyah) characters. Due to the high complexity, cursive nature, and shape similarities of Hijaiyah characters, the project utilizes a robust traditional Computer Vision pipeline instead of standard Deep Learning, demonstrating a strong understanding of algorithmic feature extraction.

## ⚙️ Methodology & Pipeline
The project workflow is divided into several rigorous data processing and machine learning stages:

1. **Data Augmentation:**
   Implemented customized image augmentation using the `imgaug` library (Affine transformations, rotation, scaling, and Gaussian noise) to increase dataset variance and prevent model overfitting.

2. **Feature Extraction (SIFT & BoVW):**
   * **SIFT (Scale-Invariant Feature Transform):** Extracted distinctive keypoints and descriptors from each image that are invariant to scaling and rotation.
   * **Bag of Visual Words (BoVW):** Clustered the extracted SIFT descriptors using `MiniBatchKMeans` to create a visual vocabulary.
   * **Spatial Pyramid Matching (SPM):** Applied SPM (up to level 2) to divide the images into spatial grids, ensuring that the spatial layout and structural information of the characters were retained in the final histograms.

3. **Classification (SVM):**
   Trained a Support Vector Machine (SVC) classifier. Implemented `GridSearchCV` to systematically fine-tune hyperparameters (C, Gamma, Kernel) and optimize the model's predictive accuracy.

## 💻 Tech Stack
* **Language:** Python
* **Computer Vision:** OpenCV (`cv2`), `imgaug`
* **Machine Learning:** Scikit-Learn (`SVC`, `GridSearchCV`, `MiniBatchKMeans`, `StandardScaler`)
* **Data Processing:** NumPy, Joblib

## 📂 Repository Contents
* **`Hijaiyah_Recognition_SIFT_SVM.ipynb`**: The main Jupyter Notebook/Google Colab file containing the complete end-to-end pipeline—from image augmentation, SIFT descriptor extraction, BoVW & SPM processing, to the final SVM classification and evaluation.

## 📈 Evaluation Metrics
The model was rigorously tested utilizing standardized metrics. *GridSearchCV* was configured to track:
* Accuracy
* F1-Score (Macro)
* Precision & Recall (Macro)

*(Note: The full image dataset is not included in this repository due to size and academic privacy constraints. This repository serves to demonstrate the algorithmic logic, data processing methodology, and code architecture).*
