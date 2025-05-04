import matplotlib.pyplot as plt
import os

# Create directory if it doesn't exist
os.makedirs('static/results', exist_ok=True)

# Create a simple placeholder image
plt.figure(figsize=(12, 5))

# Plot empty graphs with message
plt.subplot(1, 2, 1)
plt.title('Training and Testing Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.text(0.5, 0.5, 'Run full training to generate plots', 
         horizontalalignment='center', verticalalignment='center',
         transform=plt.gca().transAxes)

plt.subplot(1, 2, 2)
plt.title('Training and Testing Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.text(0.5, 0.5, 'Run full training to generate plots', 
         horizontalalignment='center', verticalalignment='center',
         transform=plt.gca().transAxes)

plt.tight_layout()

# Save the placeholder
placeholder_path = 'static/results/placeholder_results.png'
plt.savefig(placeholder_path)
print(f"Created placeholder image at {placeholder_path}")