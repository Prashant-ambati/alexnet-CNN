---
title: AlexNet CNN Image Classifier
emoji: 🖼️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 3.50.2
app_file: app.py
pinned: false
license: mit
---

# AlexNet CNN Image Classifier

This is a demo of an AlexNet-based Convolutional Neural Network for image classification. The model is trained on the CIFAR-10 dataset and can classify images into 10 categories:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

## How to Use

1. Upload an image using the interface
2. Click the "Submit" button
3. View the model's predictions with confidence scores

## Model Architecture

This implementation uses a simplified version of the AlexNet architecture, adapted for the CIFAR-10 dataset. The original AlexNet was designed for the ImageNet dataset with 224×224 pixel images, while CIFAR-10 contains 32×32 pixel images.

## About the Model

- **Architecture**: Simplified AlexNet
- **Dataset**: CIFAR-10
- **Input Size**: 32×32×3 (RGB images)
- **Output**: 10 classes

## Technical Details

The model consists of convolutional layers followed by max pooling layers and fully connected layers. It uses ReLU activation functions and dropout for regularization.

## Citation

If you use this model in your research, please cite:

```
Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). 
ImageNet classification with deep convolutional neural networks. 
In Advances in neural information processing systems (pp. 1097-1105).
```