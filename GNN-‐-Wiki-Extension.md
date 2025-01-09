### Building a simple GNN

## Introduction

Now that we have explored why GNNs are valuable and where they are making an impact, let's dive into a hands-on example. Our goal is to implement a GNN with the CORA dataset in PyTorch, specifically using PyTorch Geometric (PyG). 

## Pre-requisites and Framework Overview

### PyTorch

PyTorch is a popular open-source machine-learning library developed by Meta. It provides:
- A flexible deep learning framework
- Dynamic computational graphs
- Efficient tensor computations
- Easy-to-use interface
- Extensive ecosystem of tools and libraries

### PyTorch Geometric (PyG)

PyTorch Geometric is a library built on top of PyTorch specifically for deep learning on graphs. Some of its features include:
- Essential tools for working with graph data
- Ready-to-use graoh neural network layers
- Common graph datasets
- Efficient graph operations

These frameworks make it possible to implement GNNs efficiently. PyG handles the complex parts of graph processing, letting us focus on building an training our model.

## Loading the Dataset

The **CORA** dataset is a citation graph where nodes represent documents, and edges, represent citation links Each document is classified into one of seven categories, making it a popular dataset for node classification tasks in GNNs.

First, let's make sure we have PyTorch Geometric Installed. We can use the following can to install our dependencies.

```python
pip install torch torchvision torchaudio
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv torch-geometric
pip install scikit-learn
```

Then, we can load the CORA dataset.

```python
import torch
import torch.nn.functional as F
import scipy
from torch_geometric.datasets import CitationFull
from torch_geometric.nn import GCNConv


dataset = CitationFull(root='data/CitationFull', name='Cora')
data = dataset[0] # Get our graph data
```

## Creating Data Splits

We split our nodes into training and testing sets using ```scikit-learn```'s ```train_test_split```.

```python
num_nodes = data.num_nodes
node_indices = np.arange(num_nodes)
train_indices, test_indices = train_test_split(node_indices, test_size=0.2, random_state=42)
```

## Creating Training and Testing Masks

### Understanding Masks

**What are Masks?**

Masks are boolean (True/False) arrays that help us:
- Split out data into training and testing sets
- Select specific nodes during training and evaluation
- Control which nodes participate in the loss calculation

**Why Do We Need Masks?**

Unline traditional machine-learning where we can easily separate data points, graphs are connected structures. Masks help us:
- Keep the graph structure intact while training
- Maintain the relationships between nodes

After splitting our data into training and testing sets, we need to create boolean masks to identify which nodes belong to which set. Let's break this down step by step:

```python
# First, create array of all node indices (e.g., [0, 1, 2, ..., N-1])
num_nodes = data.num_nodes
node_indices = np.arange(num_nodes)

# Split indices into training and testing sets
train_indices, test_indices = train_test_split(node_indices, test_size=0.2, random_state=42)

# Create boolean masks filled with False
train_mask = torch.zeros(num_nodes, dtype=torch.bool)  # [False, False, ..., False]
test_mask = torch.zeros(num_nodes, dtype=torch.bool)   # [False, False, ..., False]

# Set True for indices that belong to each split
train_mask[train_indices] = True  # e.g., [True, False, True, ...]
test_mask[test_indices] = True    # e.g., [False, True, False, ...]

# Add masks to our graph data object
data.train_mask = train_mask
data.test_mask = test_mask
```

### How Masks Work in Practice

Example usage:

```python
# During training: only use training nodes
loss = F.nll_loss(
    out[data.train_mask],  # Predictions for training nodes
    data.y[data.train_mask]  # True labels for training nodes
)

# During testing: only evaluate on test nodes
correct = pred[data.test_mask] == data.y[data.test_mask]
```

## Understanding the GNN Model Architecture

### Graph Convolutional Networks (GCN)

A GCN is a type of neural network designed to work with graph-structured data. GCNs work by:
- Aggregating information from neighboring nodes
- Applying learnable transformations to this information
- Updating node representations based on both their features and their neighbors


```python
class CustomGNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(CustomGNN, self).__init__()
        self.layer1 = GCNConv(input_dim, hidden_dim)
        self.layer2 = GCNConv(hidden_dim, output_dim)

    def forward(self, feature_data, edge_info):
        # First GCN layer
        x = self.layer1(feature_data, edge_info)
        x = F.relu(x)
        x = F.dropout(x, p = 0.5, training = self.training)

        #Second GCN layer
        x = self.layer2(x, edge_info)

        return F.log_softmax(x, dim=1)
```

### Breaking Down the Model

**Sequential Structure**

Our model data in sequence:
1. First GCN layer: Transforms input features
2. ReLU activation: Adds non-linearity
3. Dropout: Prevents overfitting
4. Second GCN layer: Produces final output
5. Log-softmax: Converts outputs to probabilities


```python
### Initialize the GNN model
model = SimpleGNN(dataset.num_features, hidden_channels=16, out_channels=dataset.num_classes)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
``` 

**Adam Optimizer**

The Adam optimizer:
- Combines benefits of two other optimizers (RMSprop and AdaGrad)
- Adaptively adjusts learning rates
- Parameters
    - lr = 0.01: Learning rate (how big steps to take)

This model architecture is relatively simple but effective for graph-based node classification tasks. The combination of GCN layers, activation functions, and regularization (dropout) helps the model learn meaningful patterns in the graph data.

## Training and Evaluation of the GNN Model

We are now ready to train our model.

```python
def train():
    model.train()  # Set model to training mode
    optimizer.zero_grad()  # Clear gradients
    
    # Forward pass: compute predictions
    out = model(data.x, data.edge_index)
    
    # Compute loss only on training nodes
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
    
    # Backward pass
    loss.backward()
    optimizer.step()
    
    return loss
```
Then, we define an evaluation function:

```python
def test():
    model.eval()  # Set model to evaluation mode
    with torch.no_grad():  # Disable gradient computation
        # Forward pass
        out = model(data.x, data.edge_index)
        
        # Get predicted classes
        pred = out.argmax(dim=1)
        
        # Compare predictions with true labels
        correct = pred[data.test_mask] == data.y[data.test_mask]
        
        # Calculate accuracy
        acc = int(correct.sum()) / int(data.test_mask.sum())
    return ACC
```

The training loop runs for 100 epochs, applies negative log-likelihood loss, and prints progress every 10 epochs.

```python
print("Starting training...")
for epoch in range(100):
    loss = train()
    if epoch % 10 == 0:  # Check progress every 10 epochs
        acc = test()
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Test Accuracy: {acc:.4f}')
```

**What to Look For During Training:**

1. Loss Values
    - Should generally decrease over time
    - Sudden spikes are okay, but the trend should be downward
    - Very low loss might indicate overfitting

2. Test Accuracy
    - Should increase over time
    - May plateau eventually
    - If it decreases while loss keeps decreasing, might be overfitting


**Expected Output Sample**
```python
Starting training...
Epoch: 000, Loss: 1.9453, Test Accuracy: 0.1234
Epoch: 010, Loss: 1.7654, Test Accuracy: 0.2345
Epoch: 020, Loss: 1.5432, Test Accuracy: 0.3456
...
Epoch: 090, Loss: 0.5432, Test Accuracy: 0.7890
```

This output helps you track
- If the loss is decreasing (model is learning)
- If test accuracy is improving (model is generalizing)
- How quickly the model is improving

### Common Training Issues and Solutions

- Low Accuracy
    - Try increasing hidden dimensions
    - Adjust learning rate
    - Train for more epochs
        
- Unstable Training
    - Decrease learning rate
    - Add batch normalization
    - Check data for issues

- Overfitting
    - Increase dropout rate
    - Add L2 regularization
    - Reduce model complexity

## Conclusion and Next Steps

Now that you have built your first Graph Neural Network, congratulations! You've learned how to:

- Load a citation network dataset (CORA)
- Create a simple GNN architecture with PyTorch Geometric
- Split data into training and testing sets
- Train a model on node classification
- Evaluate model performance

Feel free to experiment with the code and adapt it to your specific needs. Graph Neural Networks are a powerful tool, and this tutorial is just the beginning of what you can achieve with them! 


