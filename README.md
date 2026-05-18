Vehicle Type Classification System

A deep learning-based web application for classifying different types of vehicles using image recognition. This project uses a trained ResNet18 model with PyTorch and Flask to predict vehicle categories from uploaded images. The system supports classification of vehicles such as cars, trucks, bikes, buses, and ambulances.

Features
Vehicle image classification using Deep Learning
Flask-based web application
Upload and predict vehicle type instantly
Confidence score generation
Dataset visualization
Trained ResNet18 model integration
User-friendly interface
Vehicle Classes

The model can classify the following vehicle categories:

Car
Truck
Bike
Bus
Ambulance

Technologies Used
Python
Flask
PyTorch
Torchvision
HTML/CSS
PIL (Python Imaging Library)
Project Structure
VechileClassificationSystem/
│
├── dataset/
│   ├── train/
│   └── test/
│
├── templates/
│
├── uploads/
│
├── app.py
├── FINAL.ipynb
├── modal.ipynb
├── vehicle_classifier.pth
├── README.md
└── requirements.txt
Dataset

The project contains a dataset folder with training and testing images organized by vehicle classes.

Dataset Structure:

dataset/
│
├── train/
│   ├── car/
│   ├── truck/
│   ├── bike/
│   ├── bus/
│   └── ambulance/
│
└── test/
    ├── car/
    ├── truck/
    ├── bike/
    ├── bus/
    └── ambulance/
Installation

Clone the repository:

git clone https://github.com/Lathika-Kumar/VechileClassificationSystem.git

Move into the project directory:

cd VechileClassificationSystem

Install dependencies:

pip install -r requirements.txt
Run the Application

Start the Flask server:

python app.py

Open the browser and visit:

http://127.0.0.1:5000

Model Information
Model: ResNet18
Framework: PyTorch
Model File: vehicle_classifier.pth
Input Image Size: 224 x 224

Prediction Workflow
Upload a vehicle image
Image preprocessing and normalization
Model predicts vehicle category
Confidence score is displayed
Classification result is shown on the webpage

Future Enhancements
Add more vehicle categories
Improve model accuracy
Deploy application online
Add real-time camera detection
Implement object detection features
Author

Lathika Kumar
