Vehicle Type Classification System 🚗🚌🏍️

An intelligent deep learning-based web application designed to classify vehicle types from uploaded images using a trained Convolutional Neural Network (CNN) model built with PyTorch and Flask. The system performs real-time vehicle prediction with confidence analysis and supports multiple vehicle categories including cars, trucks, buses, bikes, and ambulances.

📌 Project Overview

The Vehicle Type Classification System leverages Deep Learning and Computer Vision techniques to automate vehicle recognition from image inputs. The application uses a pretrained ResNet18 architecture for feature extraction and classification, providing efficient and accurate predictions through a simple web interface.

This project demonstrates the practical implementation of:

Image Classification
Deep Learning
Transfer Learning
Flask Web Development
PyTorch Model Deployment
✨ Features
🔍 Vehicle image classification using Deep Learning
🧠 ResNet18-based trained model
🌐 Flask-powered web application
📤 Image upload functionality
📊 Confidence score prediction
⚡ Real-time classification results
📁 Organized dataset handling
🖥️ User-friendly interface
🚘 Supported Vehicle Classes

The model can classify the following vehicle categories:

Car
Truck
Bike
Bus
Ambulance

🛠️ Technologies Used
Technology	Purpose
Python	Core programming language
Flask	Backend web framework
PyTorch	Deep learning framework
Torchvision	Pretrained model utilities
PIL	Image processing
HTML/CSS	Frontend development
🧠 Deep Learning Model
Model Architecture: ResNet18
Framework: PyTorch
Model File: vehicle_classifier.pth
Image Size: 224 × 224
Prediction Type: Multi-class Image Classification

📂 Project Structure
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
📊 Dataset Structure

The dataset is organized into training and testing folders with separate directories for each vehicle class.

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
⚙️ Installation Guide
1️⃣ Clone the Repository
git clone https://github.com/Lathika-Kumar/VechileClassificationSystem.git
2️⃣ Navigate to Project Directory
cd VechileClassificationSystem
3️⃣ Install Required Dependencies
pip install -r requirements.txt
▶️ Running the Application

Start the Flask server:

python app.py

Open your browser and visit:

http://127.0.0.1:5000

🔄 Prediction Workflow
User uploads a vehicle image
Image preprocessing and normalization are applied
The trained ResNet18 model performs prediction
Confidence score is generated
Predicted vehicle type is displayed on the web interface

📈 Future Enhancements
Add additional vehicle categories
Improve model accuracy with larger datasets
Integrate real-time webcam detection
Deploy application using cloud platforms
Add object detection capabilities
Implement responsive frontend UI
👩‍💻 Authors

Lathika Kumar
Madhumitha Magesh
Nivetha Natrajan
Sangamithra Ramani

📜 License

This project is developed for educational and academic purposes.
