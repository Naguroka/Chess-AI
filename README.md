# Chess AI

A deep learning based Chess AI implemented in Python using PyTorch. The engine uses a Residual Neural Network (ResNet) architecture to evaluate board states and determine optimal moves through extensive training data.

## Features

- Custom built ResNet architecture optimized for evaluating 8x8 spatial chess data
- Board state representation and generation using the `python-chess` library
- Pre trained model loading for fast inference
- Training pipeline for self play and dataset iteration

## Tech Stack

- Python
- PyTorch (neural networks)
- `python-chess` (move generation and board logic)
- NumPy

## Prerequisites

- Python 3.9+
- CUDA compatible GPU (for training and fast inference)

## Installation

1. Clone this repository:
```bash
git clone https://github.com/Naguroka/Chess-AI.git
cd Chess-AI
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Model Weights

The pre trained model weights (`.pt` files) are required to run the AI. Due to GitHub file size limits, they are not included in the repository. Place the checkpoint files in the `checkpoints/` directory before running inference.

## Usage

**Evaluate a position:**
```bash
python evaluate.py
```

**Train the model:**
```bash
python train.py
```

## Project Structure

```
Chess-AI/
  model.py          # ResNet architecture definition
  train.py          # Training loop
  evaluate.py       # Inference and gameplay logic
  requirements.txt  # Python packages
  checkpoints/      # Model weights (download required)
```
