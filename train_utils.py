import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train the model for one epoch.
    
    Args:
        model: The neural network model
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer for updating weights
        device: Device to run the training on (CPU or GPU)
        
    Returns:
        average_loss: Average loss for the epoch
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Use tqdm for a progress bar
    pbar = tqdm(train_loader, desc="Training")
    
    for inputs, targets in pbar:
        # Move data to device
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Zero the parameter gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': running_loss / (pbar.n + 1),
            'acc': 100. * correct / total
        })
    
    average_loss = running_loss / len(train_loader)
    accuracy = 100. * correct / total
    
    return average_loss, accuracy

def evaluate(model, test_loader, criterion, device):
    """
    Evaluate the model on the test set.
    
    Args:
        model: The neural network model
        test_loader: DataLoader for test data
        criterion: Loss function
        device: Device to run the evaluation on (CPU or GPU)
        
    Returns:
        average_loss: Average loss on test set
        accuracy: Classification accuracy on test set
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in tqdm(test_loader, desc="Testing"):
            # Move data to device
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    average_loss = running_loss / len(test_loader)
    accuracy = 100. * correct / total
    
    print(f'Test Loss: {average_loss:.4f} | Test Acc: {accuracy:.2f}%')
    
    return average_loss, accuracy

def plot_results(train_losses, train_accs, test_losses, test_accs, save_path=None):
    """
    Plot training and testing results.
    
    Args:
        train_losses: List of training losses
        train_accs: List of training accuracies
        test_losses: List of testing losses
        test_accs: List of testing accuracies
        save_path: Path to save the plot (optional)
    """
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Plot losses
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label='Training Loss')
    plt.plot(epochs, test_losses, 'r-', label='Testing Loss')
    plt.title('Training and Testing Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot accuracies
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'b-', label='Training Accuracy')
    plt.plot(epochs, test_accs, 'r-', label='Testing Accuracy')
    plt.title('Training and Testing Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    plt.show()

def visualize_predictions(model, test_loader, device, num_images=10, classes=None):
    """
    Visualize model predictions on test images.
    
    Args:
        model: The neural network model
        test_loader: DataLoader for test data
        device: Device to run the model on
        num_images: Number of images to visualize
        classes: List of class names
    """
    model.eval()
    
    # Get a batch of test images
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    
    # Make predictions
    with torch.no_grad():
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
    
    # Convert images for display
    images = images.cpu().numpy()
    
    # Plot the images
    fig = plt.figure(figsize=(15, 5))
    for i in range(min(num_images, len(images))):
        ax = fig.add_subplot(2, num_images//2 + num_images%2, i+1, xticks=[], yticks=[])
        
        # Transpose and normalize the image for display
        img = np.transpose(images[i], (1, 2, 0))
        mean = np.array([0.4914, 0.4822, 0.4465])
        std = np.array([0.2023, 0.1994, 0.2010])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        ax.imshow(img)
        
        # Set the title with prediction and ground truth
        if classes:
            title = f"Pred: {classes[predicted[i]]}\nTrue: {classes[labels[i]]}"
        else:
            title = f"Pred: {predicted[i]}\nTrue: {labels[i]}"
            
        # Color the title based on correctness
        color = "green" if predicted[i] == labels[i] else "red"
        ax.set_title(title, color=color)
    
    plt.tight_layout()
    plt.show()