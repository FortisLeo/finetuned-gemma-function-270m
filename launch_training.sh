#!/bin/bash

# Launch script for training FunctionGemma with DeepSpeed

# Load environment variables from .env if it exists
if [ -f .env ]; then
    echo "Loading environment variables from .env file..."
    export $(cat .env | grep -v '^#' | xargs)
fi

# Check if HF_TOKEN is set
if [ -z "$HF_TOKEN" ]; then
    echo "❌ Error: HF_TOKEN not set"
    echo ""
    echo "Please set your Hugging Face token:"
    echo "  1. Copy .env.example to .env:"
    echo "     cp .env.example .env"
    echo "  2. Edit .env and add your token"
    echo "  3. Run this script again"
    echo ""
    echo "Or set it directly:"
    echo "  export HF_TOKEN='your_token_here'"
    exit 1
fi

# Configuration
NUM_GPUS=8  # Change this based on your available GPUs
MASTER_PORT=29500

echo "=========================================="
echo "FunctionGemma 270M Training with DeepSpeed"
echo "=========================================="
echo "Number of GPUs: $NUM_GPUS"
echo "Master Port: $MASTER_PORT"
echo ""

# Check if deepspeed is installed
if ! command -v deepspeed &> /dev/null
then
    echo "❌ DeepSpeed not found. Installing..."
    pip install deepspeed
fi

# Launch training with DeepSpeed
deepspeed --num_gpus=$NUM_GPUS \
          --master_port=$MASTER_PORT \
          train.py

echo ""
echo "=========================================="
echo "Training completed!"
echo "=========================================="
