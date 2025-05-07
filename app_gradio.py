import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import gradio as gr
import matplotlib.pyplot as plt
import io
import base64

from model import AlexNet, SimplifiedAlexNet

# Global variables
MODEL = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# Load the model
def load_model(model_type='simplified', dataset='cifar10'):
    global MODEL
    
    # Set number of classes based on dataset
    num_classes = 10
    
    # Create the model
    if model_type == 'alexnet':
        MODEL = AlexNet(num_classes=num_classes)
    else:  # simplified
        MODEL = SimplifiedAlexNet(num_classes=num_classes)
    
    # Load model weights if available
    model_path = f'results/{dataset}_{model_type}_model.pth'
    if os.path.exists(model_path):
        MODEL.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"Loaded model from {model_path}")
    else:
        print(f"No saved model found at {model_path}, using untrained model")
    
    MODEL.to(DEVICE)
    MODEL.eval()

# Preprocess image for model input
def preprocess_image(image):
    # Define the same transforms used for testing
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    # Convert to RGB and transform the image
    image = Image.fromarray(image).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    
    return image_tensor

# Make prediction
def predict(image):
    # Preprocess the image
    image_tensor = preprocess_image(image)
    
    with torch.no_grad():
        image_tensor = image_tensor.to(DEVICE)
        outputs = MODEL(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        
        # Get predictions for all classes
        results = {}
        for i, class_name in enumerate(CLASSES):
            results[class_name] = float(probabilities[i].item())
        
        return results

# Create Gradio interface
def create_interface():
    # Create the interface
    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(),
        outputs=gr.Label(num_top_classes=3),
        title="AlexNet CNN Image Classifier",
        description="This demo showcases a Convolutional Neural Network based on the AlexNet architecture for image classification. Upload an image to see the model's predictions.",
        examples=[
            ["examples/airplane.jpg"],
            ["examples/automobile.jpg"],
            ["examples/bird.jpg"],
            ["examples/cat.jpg"],
            ["examples/deer.jpg"],
            ["examples/dog.jpg"],
            ["examples/frog.jpg"],
            ["examples/horse.jpg"],
            ["examples/ship.jpg"],
            ["examples/truck.jpg"],
        ],
        article=f"""
        <div>
            <h3>Model Information</h3>
            <p>This model is trained on the CIFAR-10 dataset and can classify images into 10 categories: 
            plane, car, bird, cat, deer, dog, frog, horse, ship, and truck.</p>
            
            <h3>Model Architecture</h3>
            <pre>{str(MODEL)}</pre>
            
            <h3>Model Parameters</h3>
            <ul>
                <li>Total parameters: {sum(p.numel() for p in MODEL.parameters()):,}</li>
                <li>Trainable parameters: {sum(p.numel() for p in MODEL.parameters() if p.requires_grad):,}</li>
            </ul>
        </div>
        """
    )
    return demo

# Main function
if __name__ == "__main__":
    # Make sure the model is loaded
    load_model()
    
    # Create results and examples directories if they don't exist
    os.makedirs('results', exist_ok=True)
    os.makedirs('examples', exist_ok=True)
    
    # Create the interface
    demo = create_interface()
    
    # Launch the interface
    demo.launch()