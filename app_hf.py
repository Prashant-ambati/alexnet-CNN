import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import gradio as gr
import matplotlib.pyplot as plt

# Import model definitions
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
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert('RGB')
    else:
        image = image.convert('RGB')
        
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    
    return image_tensor

# Make prediction
def predict(image):
    if image is None:
        return {class_name: 0.0 for class_name in CLASSES}
    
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
    # Make sure directories exist
    os.makedirs('results', exist_ok=True)
    
    # Load the model
    load_model()
    
    # Get model info
    model_info = f"""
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
    
    # Create the interface
    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil"),
        outputs=gr.Label(num_top_classes=3),
        title="AlexNet CNN Image Classifier",
        description="Upload an image to classify it into one of the CIFAR-10 categories.",
        article=model_info,
        examples=[
            ["examples/airplane.jpg"] if os.path.exists("examples/airplane.jpg") else None,
            ["examples/automobile.jpg"] if os.path.exists("examples/automobile.jpg") else None,
            ["examples/cat.jpg"] if os.path.exists("examples/cat.jpg") else None,
        ],
        allow_flagging="never"
    )
    return demo

# Create and launch the interface
demo = create_interface()
demo.launch()