Fashion Image Classification using CNN

Project Overview

This project uses a Convolutional Neural Network (CNN) to classify clothing images into 10 different categories using the Fashion-MNIST dataset.

Dataset

- Dataset: Fashion-MNIST
- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Number of classes: 10
- Source: https://github.com/zalandoresearch/fashion-mnist

Technologies Used

- Python
- TensorFlow and Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Pillow
- Jupyter Notebook

Model Architecture

The CNN consists of:

- Convolutional layers
- Max Pooling layers
- Flatten layer
- Dense layer
- Dropout layer
- Softmax output layer

Model Performance

- Test Accuracy: 90.60%

Project Features

- Fashion image classification
- Image preprocessing
- CNN model training
- Model evaluation
- Confusion matrix visualization
- Classification report
- Image upload and prediction through Streamlit
- Prediction confidence display

Project Structure

Fashion_Image_Classification/
├── dataset/
├── notebooks/
├── models/
├── reports/
├── app/
├── README.md
├── requirements.txt
└── .gitignore

How to Run

1. Install the required dependencies.
2. Open the Jupyter Notebook and run the model development cells.
3. Run the Streamlit application using:

streamlit run app.py

4. Upload a clothing image to obtain a prediction.

Conclusion

This project demonstrates how deep learning and CNNs can be applied to fashion image classification. The trained model achieved 90.60% test accuracy on Fashion-MNIST.