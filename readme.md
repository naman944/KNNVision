# VisionKNN

K-Nearest Neighbors (KNN) implementation from scratch using NumPy on the CIFAR-10 dataset.This project focuses on understanding the fundamentals of machine learning, vectorization, and image classification without relying on high-level ML libraries like sklearn.

# Project Goals

- Implement KNN completely from scratch

- Understand distance metrics (L1 and L2)

- Learn NumPy vectorization

- Compare loop-based vs vectorized implementations

- Apply KNN on a real-world image dataset

- Perform hyperparameter tuning using cross-validation

- Visualize model performance

# Features

## KNN From Scratch

- No sklearn KNN implementation used

- Pure NumPy implementation

## Distance Metrics

### L1 Distance (Manhattan Distance)

d(x,y)=∑i∣xi−yi∣d(x,y)=∑i​∣xi​−yi​∣

### L2 Distance (Euclidean Distance)

d(x,y)=∑i(xi−yi)2d(x,y)=∑i​(xi​−yi​)2​

## Multiple Distance Computation Methods

- Two-loop implementation

- One-loop implementation

- Fully vectorized no-loop implementation

This project demonstrates how vectorization dramatically improves performance.

# Dataset

Dataset used:

- CIFAR-10

CIFAR-10 contains:

- 60,000 color images

- 10 classes

- image size: 32 × 32 × 3

Classes:

- airplane

- automobile

- bird

- cat

- deer

- dog

- frog

- horse

- ship

- truck

# Project Structure

```
VisionKNN/
│
├── notebook/
│   └── visualize.ipynb
│
├── src/
│   ├── knn.py
│   ├── metric.py
│   └── data_loader.py
│
├── README.md
├── requirement.txt
└── train.py
```

# Implemented Concepts

## Basic KNN Pipeline

- Train/test split

- Distance computation

- Majority voting

- Prediction

## Vectorization

Implemented:

- naive two-loop version

- partially vectorized one-loop version

- fully vectorized implementation

Vectorized Euclidean distance formula:

∥x−y∥2=x2+y2−2xy∥x−y∥2=x2+y2−2xy

# Cross Validation

Implemented 5-fold cross validation to select the best value of K.

Tested values:

Plain textANTLR4BashCC#CSSCoffeeScriptCMakeDartDjangoDockerEJSErlangGitGoGraphQLGroovyHTMLJavaJavaScriptJSONJSXKotlinLaTeXLessLuaMakefileMarkdownMATLABMarkupObjective-CPerlPHPPowerShell.propertiesProtocol BuffersPythonRRubySass (Sass)Sass (Scss)SchemeSQLShellSwiftSVGTSXTypeScriptWebAssemblyYAMLXML`   [1,3,5,7,9]   `

# Results

Example cross-validation accuracies:

KMean Accuracy 0.26530, 0.25050, 0.27370, 0.27490 , 0.276

Raw pixel KNN performs modestly on CIFAR-10 because:

- images are high-dimensional

- KNN does not learn features

- distance metrics become weaker in high dimensions

# Observations

- Vectorized implementation is significantly faster than loop-based implementations.

- KNN training is fast because it only stores data.

- Prediction is computationally expensive.

- Larger K values produce smoother decision boundaries.

- Small K values are more sensitive to noise.

# Visualization

Implemented:

- CIFAR-10 sample visualization

- Prediction visualization

- Cross-validation accuracy plots

# Future Improvements

- Weighted KNN

- PCA dimensionality reduction

- GPU acceleration

- Approximate nearest neighbors

- CNN comparison

- Feature extraction before KNN

# Tech Stack

- Python

- NumPy

- Matplotlib

- TensorFlow/Keras (for dataset loading)

# Learning Outcomes

This project helped in understanding:

- NumPy broadcasting

- Vectorization

- Computational complexity

- Distance metrics

- Hyperparameter tuning

- Image classification fundamentals

# How to Run

Install dependencies:

`   pip install -r requirements.txt   `

Run notebook:

`   jupyter notebook   `
