import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from flask import Flask, render_template, request, jsonify, url_for, redirect, flash
from werkzeug.utils import secure_filename
import io
import base64
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from model import AlexNet, SimplifiedAlexNet

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'alexnet_demo_secret_key'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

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

# Check if file extension is allowed
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# Preprocess image for model input
def preprocess_image(image_path):
    # Define the same transforms used for testing
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    # Open and transform the image
    image = Image.open(image_path).convert('RGB')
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

# Generate performance plot if available
def generate_performance_plot():
    # Check if results file exists
    results_path = 'results/cifar10_simplified_results.png'
    placeholder_path = 'static/results/placeholder_results.png'
    
    if os.path.exists(results_path):
        return results_path
    elif os.path.exists(placeholder_path):
        return placeholder_path
    else:
        # If no placeholder exists, return None
        return None

# Routes
@app.route('/')
def index():
    # Load model if not loaded
    if MODEL is None:
        load_model()
    
    # Get model summary
    model_str, total_params, trainable_params = generate_model_summary()
    
    # Get performance plot if available
    performance_plot = generate_performance_plot()
    
    return render_template('index.html', 
                          model_summary=model_str,
                          total_params=total_params,
                          trainable_params=trainable_params,
                          performance_plot=performance_plot)

@app.route('/upload', methods=['POST'])
def upload_file():
    # Check if a file was uploaded
    if 'file' not in request.files:
        flash('No file part')
        return redirect(request.url)
    
    file = request.files['file']
    
    # Check if file is empty
    if file.filename == '':
        flash('No selected file')
        return redirect(request.url)
    
    # Check if file is allowed
    if file and allowed_file(file.filename):
        # Save the file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # Preprocess the image
        image_tensor = preprocess_image(file_path)
        
        # Make prediction
        predictions = predict(image_tensor)
        
        return render_template('result.html', 
                              image_path=url_for('static', filename=f'uploads/{filename}'),
                              predictions=predictions)
    
    flash('Invalid file type. Please upload a PNG, JPG, or JPEG image.')
    return redirect(url_for('index'))

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    # Make sure the model is loaded
    load_model()
    
    # Create results directory if it doesn't exist
    os.makedirs('results', exist_ok=True)
    
    # Get port from environment variable (for Render and other cloud platforms)
    port = int(os.environ.get('PORT', 5000))
    
    # Run the app - bind to all IPs (0.0.0.0) for cloud deployment
    app.run(host='0.0.0.0', port=port, debug=False)