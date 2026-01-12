#!/bin/bash

# Export trained model to LiteRT-LM format for mobile deployment

echo "=========================================="
echo "LiteRT-LM Export for FunctionGemma 270M"
echo "=========================================="
echo ""

# Check if trained model exists
if [ ! -d "mobile-actions-functiongemma" ]; then
    echo "❌ Error: Trained model not found at ./mobile-actions-functiongemma/"
    echo "   Please run training first: ./launch_training.sh"
    exit 1
fi

echo "✓ Found trained model"
echo ""
echo "Starting export process..."
echo "This may take 5-10 minutes..."
echo ""

# Run export with venv python
.venv/bin/python export_litertm.py

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ Export completed successfully!"
    echo "=========================================="
    echo ""
    echo "Output files:"
    ls -lh litertlm/
    echo ""
    echo "Model ready for mobile deployment:"
    echo "  📱 litertlm/mobile-actions_q8_ekv1024.litertlm"
else
    echo ""
    echo "❌ Export failed. Check error messages above."
    exit 1
fi
