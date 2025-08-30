# Handwritten Character Recognition

This project is a solution for the Handwritten Character Recognition task as part of the CodeAlpha Machine Learning Internship.

## Objective

The goal is to build a deep learning model that can accurately recognize and classify handwritten digits from 0 to 9. This project serves as an introduction to computer vision and Convolutional Neural Networks (CNNs).

## Dataset

We used the **MNIST dataset**, which is a widely-used benchmark dataset in the field of machine learning and computer vision. It contains:

-   60,000 training images of handwritten digits.
-   10,000 testing images of handwritten digits.
-   Each image is a grayscale 28x28 pixel image.

## Model Architecture

A **Convolutional Neural Network (CNN)** was built using TensorFlow and Keras. The architecture is as follows:

1.  **Convolutional Layer 1:** 32 filters, 3x3 kernel, ReLU activation.
2.  **Max Pooling Layer 1:** 2x2 pooling size.
3.  **Convolutional Layer 2:** 64 filters, 3x3 kernel, ReLU activation.
4.  **Max Pooling Layer 2:** 2x2 pooling size.
5.  **Flatten Layer:** To convert the 2D feature maps into a 1D vector.
6.  **Dense Layer:** A fully connected layer with 128 neurons and ReLU activation.
7.  **Output Layer:** A dense layer with 10 neurons (one for each digit) and a softmax activation function to output probabilities.

## Results

The model was trained for 5 epochs and achieved an outstanding accuracy on the test set.

-   **Test Accuracy:** `98.71%`

This high accuracy demonstrates that the CNN was able to learn the distinguishing features of each digit effectively.

## How to Run

1.  **Install dependencies**:
    ```
    pip install -r requirements.txt
    ```
2.  **Run the script**:
    ```
    python main.py
    ```
    The script will automatically download the MNIST dataset, train the model, and print the final test accuracy.
