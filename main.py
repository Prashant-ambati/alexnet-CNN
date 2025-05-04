import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import os
import time

from model import AlexNet, SimplifiedAlexNet
from data_utils import get_cifar10_loaders, get_mnist_loaders
from train_utils import train_one_epoch, evaluate, plot_results, visualize_predictions

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train AlexNet on CIFAR-10 or MNIST')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'mnist'],
                        help='Dataset to use (cifar10 or mnist)')
    parser.add_argument('--model', type=str, default='simplified', choices=['alexnet', 'simplified'],
                        help='Model architecture to use (alexnet or simplified)')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum for SGD optimizer')
    parser.add_argument('--weight-decay', type=float, default=5e-4, help='Weight decay')
    parser.add_argument('--num-workers', type=int, default=2, help='Number of workers for data loading')
    parser.add_argument('--save-dir', type=str, default='./results', help='Directory to save results')
    parser.add_argument('--no-cuda', action='store_true', help='Disable CUDA training')
    args = parser.parse_args()
    
    # Set device
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}")
    
    # Create save directory if it doesn't exist
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load dataset
    if args.dataset == 'cifar10':
        train_loader, test_loader = get_cifar10_loaders(
            batch_size=args.batch_size, 
            num_workers=args.num_workers
        )
        num_classes = 10
        input_channels = 3
        classes = ('plane', 'car', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck')
    else:  # mnist
        train_loader, test_loader = get_mnist_loaders(
            batch_size=args.batch_size, 
            num_workers=args.num_workers
        )
        num_classes = 10
        input_channels = 1
        classes = tuple(str(i) for i in range(10))
    
    # Create model
    if args.model == 'alexnet':
        model = AlexNet(num_classes=num_classes)
    else:  # simplified
        model = SimplifiedAlexNet(num_classes=num_classes)
    
    # Move model to device
    model = model.to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), 
        lr=args.lr,
        momentum=args.momentum, 
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.1, 
        patience=5
    )
    # Print message when learning rate changes
    print(f"Initial learning rate: {optimizer.param_groups[0]['lr']}")
    
    # Training loop
    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []
    
    start_time = time.time()
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train for one epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Evaluate on test set
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        test_losses.append(test_loss)
        test_accs.append(test_acc)
        
        # Update learning rate
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(test_loss)
        new_lr = optimizer.param_groups[0]['lr']
        
        # Print message if learning rate changed
        if new_lr != old_lr:
            print(f"Learning rate changed from {old_lr} to {new_lr}")
    
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.2f} seconds")
    
    # Plot and save results
    plot_path = os.path.join(args.save_dir, f"{args.dataset}_{args.model}_results.png")
    plot_results(train_losses, train_accs, test_losses, test_accs, save_path=plot_path)
    
    # Save model
    model_path = os.path.join(args.save_dir, f"{args.dataset}_{args.model}_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    
    # Visualize some predictions
    visualize_predictions(model, test_loader, device, num_images=10, classes=classes)

if __name__ == '__main__':
    main()