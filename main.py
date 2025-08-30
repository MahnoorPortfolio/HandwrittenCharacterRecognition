import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

def main():
    # 1. Load the MNIST dataset
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    print(f"Training data shape: {x_train.shape}")
    print(f"Test data shape: {x_test.shape}")

    # 2. Preprocess the data
    # Reshape data to fit the model (add a channel dimension)
    x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
    x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)

    # Normalize the pixel values from [0, 255] to [0, 1]
    x_train = x_train.astype('float32') / 255
    x_test = x_test.astype('float32') / 255

    # One-hot encode the labels
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    # 3. Build the Convolutional Neural Network (CNN) model
    model = Sequential([
        # Convolutional layer with 32 filters, a 3x3 kernel, and ReLU activation
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
        # Max pooling layer to reduce dimensionality
        MaxPooling2D(pool_size=(2, 2)),
        # Second convolutional layer
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        # Second max pooling layer
        MaxPooling2D(pool_size=(2, 2)),
        # Flatten the 2D arrays for the fully connected layers
        Flatten(),
        # Fully connected layer with 128 neurons
        Dense(128, activation='relu'),
        # Output layer with 10 neurons (one for each digit) and softmax activation
        Dense(10, activation='softmax')
    ])

    # 4. Compile the model
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    print("\nModel Summary:")
    model.summary()

    # 5. Train the model
    print("\n--- Training the model ---")
    model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1)

    # 6. Evaluate the model
    print("\n--- Evaluating the model ---")
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f'\nTest accuracy: {test_acc:.4f}')

if __name__ == '__main__':
    main()
