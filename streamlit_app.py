import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import streamlit as st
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
        st.success(f"Loaded model from {model_path}")
    else:
        st.warning(f"No saved model found at {model_path}, using untrained model")
    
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
    image = image.convert('RGB')
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    
    return image_tensor

# Make prediction
def predict(image_tensor):
    with torch.no_grad():
        image_tensor = image_tensor.to(DEVICE)
        outputs = MODEL(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        
        # Get top 3 predictions
        top_probs, top_classes = torch.topk(probabilities, 3)
        
        results = []
        for i in range(3):
            results.append({
                'class': CLASSES[top_classes[i].item()],
                'probability': top_probs[i].item() * 100  # Convert to percentage
            })
        
        return results

# Generate model architecture visualization
def generate_model_summary():
    # Create a string representation of the model
    model_str = str(MODEL)
    
    # Count parameters
    total_params = sum(p.numel() for p in MODEL.parameters())
    trainable_params = sum(p.numel() for p in MODEL.parameters() if p.requires_grad)
    
    return model_str, total_params, trainable_params

# Main Streamlit app
def main():
    st.set_page_config(page_title="AlexNet CNN Demo - Image Classification", layout="wide")
    
    st.title("AlexNet CNN Image Classifier")
    st.write("This demo showcases a Convolutional Neural Network based on the AlexNet architecture for image classification.")
    st.write("Upload an image to see the model's predictions.")
    
    # Create columns for layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload an Image")
        uploaded_file = st.file_uploader("Select an image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
        
        st.info("The model can classify images into these categories: plane, car, bird, cat, deer, dog, frog, horse, ship, truck")
        
        if uploaded_file is not None:
            # Display the uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Make prediction when button is clicked
            if st.button("Classify Image"):
                with st.spinner("Classifying..."):
                    # Preprocess the image
                    image_tensor = preprocess_image(image)
                    
                    # Make prediction
                    predictions = predict(image_tensor)
                    
                    # Display results
                    st.subheader("Prediction Results:")
                    for i, pred in enumerate(predictions):
                        st.write(f"{i+1}. {pred['class']} - {pred['probability']:.2f}%")
                    
                    # Create a bar chart of predictions
                    fig, ax = plt.subplots()
                    classes = [p['class'] for p in predictions]
                    probs = [p['probability'] for p in predictions]
                    ax.barh(classes, probs)
                    ax.set_xlabel('Probability (%)')
                    ax.set_title('Top 3 Predictions')
                    st.pyplot(fig)
    
    with col2:
        st.subheader("Model Performance")
        
        # Check if results file exists
        results_path = 'results/cifar10_simplified_results.png'
        if os.path.exists(results_path):
            st.image(results_path, use_column_width=True)
        else:
            st.warning("No performance data available. Train the model with more epochs for actual performance data.")
        
        # Get model summary
        if MODEL is not None:
            model_str, total_params, trainable_params = generate_model_summary()
            
            st.subheader("Model Parameters:")
            st.write(f"Total parameters: {total_params:,}")
            st.write(f"Trainable parameters: {trainable_params:,}")
            
            st.subheader("Model Architecture:")
            st.code(model_str)

# Load model and run app
if __name__ == "__main__":
    # Make sure the model is loaded
    load_model()
    
    # Create results directory if it doesn't exist
    os.makedirs('results', exist_ok=True)
    
    # Run the app
    main()