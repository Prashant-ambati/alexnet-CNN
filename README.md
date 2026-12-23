# AlexNet CNN Implementation with Web Interface

[Showcase](https://prashant-ambati.github.io/Prashant-ambati/showcases/alexnet-image-lab/) · **[Open live app](https://prashant-ambati.github.io/alexnet-CNN/)** · [App source](docs/demo.js) · No sign-in required

Choose a local image to run the simplified CIFAR-10 classifier directly in your browser.

The repository’s PyTorch checkpoint runs through four convolution layers and two dense layers in JavaScript. The initial geometric illustration is a test input. Scores are limited to ten classes. Images stay on this device.

Run locally with `python3 -m http.server 8000 --directory docs` and open http://localhost:8000.

This project implements a convolutional neural network (CNN) based on the AlexNet architecture for image classification, with an interactive web interface for demonstration. The implementation is inspired by the landmark paper "ImageNet Classification with Deep Convolutional Neural Networks" by Alex Krizhevsky, Ilya Sutskever, and Geoffrey E. Hinton (2012).

## Project Overview

The project includes:
- Implementation of the AlexNet architecture (adapted for smaller datasets)
- A simplified version with fewer parameters for faster training
- Training and evaluation on CIFAR-10 or MNIST datasets
- Visualization of training progress and model predictions
- Interactive web interface for image classification

## Requirements

- Python 3.6+
- PyTorch 1.7+
- torchvision
- Flask (for web interface)
- numpy
- matplotlib
- tqdm
- Pillow

Install the required packages using:
```
pip install -r requirements.txt
```

## Project Structure

- `main.py`: Main script to run training and testing
- `model.py`: CNN model definitions (AlexNet and SimplifiedAlexNet)
- `data_utils.py`: Utilities for loading and preprocessing datasets
- `train_utils.py`: Functions for training, evaluation, and visualization
- `app.py`: Flask web application for the interactive demo
- `templates/`: HTML templates for the web interface
- `static/`: Static files (CSS, JS, uploaded images)
- `requirements.txt`: Required Python packages

## Usage

### Training the Model

Train a simplified AlexNet on CIFAR-10:
```
python main.py
```

### Advanced Training Options

```
python main.py --dataset cifar10 --model simplified --batch-size 128 --epochs 20 --lr 0.01
```

### Command Line Arguments for Training

- `--dataset`: Dataset to use (cifar10 or mnist)
- `--model`: Model architecture (alexnet or simplified)
- `--batch-size`: Batch size for training
- `--epochs`: Number of epochs to train
- `--lr`: Learning rate
- `--momentum`: Momentum for SGD optimizer
- `--weight-decay`: Weight decay for regularization
- `--num-workers`: Number of workers for data loading
- `--save-dir`: Directory to save results
- `--no-cuda`: Disable CUDA training

### Running the Web Interface

After training the model, run the web application:
```
python app.py
```

Then open a web browser and navigate to `http://localhost:5000` to access the interactive demo.

## Web Interface Features

The web interface provides:
- Image upload for classification
- Real-time prediction with confidence scores
- Visualization of model architecture
- Display of model performance metrics
- Information about the AlexNet architecture and CIFAR-10 dataset

## Model Architecture

### AlexNet (Adapted)

The original AlexNet was designed for 224x224 images, but this implementation is adapted for 32x32 images (CIFAR-10/MNIST). The architecture includes:

- 5 convolutional layers with ReLU activations
- 3 max pooling layers
- 3 fully connected layers
- Dropout for regularization

### SimplifiedAlexNet

A more compact version with:
- 4 convolutional layers
- 3 max pooling layers
- 2 fully connected layers
- Fewer parameters for faster training

## Results

After training, the model will:
1. Display training and testing loss/accuracy curves
2. Save these plots to the specified directory
3. Save the trained model
4. Visualize predictions on test images

These results can also be viewed in the web interface.

## References

- Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. In Advances in neural information processing systems (pp. 1097-1105).
- CIFAR-10 dataset: https://www.cs.toronto.edu/~kriz/cifar.html
- MNIST dataset: http://yann.lecun.com/exdb/mnist/
## Browser workspace

Use the run library to save up to 12 reports in this browser and compare them side by side. Export a current run as CSV or JSON, or import a JSON report from this app. Reports include entered text and results. Review them before sharing. Uploaded image pixels are excluded.
