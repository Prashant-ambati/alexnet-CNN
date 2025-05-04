import torch
import torch.nn as nn
from torchvision.models import AlexNet
from torchsummary import torchsummary
import argparse

from model import AlexNet as CustomAlexNet
from model import SimplifiedAlexNet

def main():
    parser = argparse.ArgumentParser(description='Visualize CNN model architecture')
    parser.add_argument('--model', type=str, default='simplified', 
                        choices=['alexnet', 'simplified', 'original'],
                        help='Model to visualize (alexnet, simplified, or original)')
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model
    if args.model == 'alexnet':
        model = CustomAlexNet(num_classes=10)
        input_size = (3, 32, 32)
    elif args.model == 'simplified':
        model = SimplifiedAlexNet(num_classes=10)
        input_size = (3, 32, 32)
    else:  # original
        model = AlexNet(num_classes=1000)
        input_size = (3, 224, 224)
    
    # Move model to device
    model = model.to(device)
    
    # Print model summary
    print(f"\nModel: {args.model}")
    torchsummary.summary(model, input_size=input_size)

if __name__ == '__main__':
    main()