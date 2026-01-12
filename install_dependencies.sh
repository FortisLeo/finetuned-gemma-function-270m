#!/bin/bash

echo "=========================================="
echo "Installing FunctionGemma Dependencies"
echo "=========================================="
echo ""

# Exit on error
set -e

# 1. PyTorch with CUDA 13.0
echo "📦 Installing PyTorch with CUDA 13.0..."
pip uninstall -y torch torchvision torchaudio 2>/dev/null || true
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

# 2. Hugging Face Libraries
echo ""
echo "📦 Installing Hugging Face libraries..."
pip install transformers==4.57.1 trl==0.25.1 datasets==4.4.1 huggingface-hub

# 3. DeepSpeed
echo ""
echo "📦 Installing DeepSpeed..."
pip install deepspeed

# 4. Export Dependencies (Optional)
echo ""
read -p "Install export dependencies for mobile deployment? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "📦 Installing export dependencies..."
    pip uninstall -y tensorflow tensorflow-gpu 2>/dev/null || true
    pip install ai-edge-torch-nightly --force-reinstall
    pip install ai-edge-litert-nightly
    
    read -p "Install JAX with CUDA for faster export? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        pip install jax[cuda13_local] -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
    fi
fi

# 5. Additional Utilities
echo ""
echo "📦 Installing additional utilities..."
pip install matplotlib tqdm pyyaml numpy scipy

echo ""
echo "=========================================="
echo "✅ Installation Complete!"
echo "=========================================="
echo ""
echo "Verifying installation..."
python -c "import torch; print(f'✓ PyTorch {torch.__version__} (CUDA: {torch.cuda.is_available()})')"
python -c "import transformers; print(f'✓ Transformers {transformers.__version__}')"
python -c "import trl; print(f'✓ TRL {trl.__version__}')"
python -c "import datasets; print(f'✓ Datasets {datasets.__version__}')"
python -c "import deepspeed; print(f'✓ DeepSpeed {deepspeed.__version__}')"

echo ""
echo "🎉 Ready to train!"
echo ""
echo "Next steps:"
echo "  1. Setup environment: cp .env.example .env"
echo "  2. Add your HF token to .env"
echo "  3. Start training: ./launch_training.sh"
