#!/usr/bin/env python3
"""
Verify JAX CUDA installation and run LiteRT-LM export
"""

import sys

# Check JAX CUDA availability
print("=" * 60)
print("Checking JAX CUDA availability...")
print("=" * 60)

try:
    import jax
    print(f"✓ JAX version: {jax.__version__}")
    print(f"✓ JAX devices: {jax.devices()}")
    print(f"✓ Default backend: {jax.default_backend()}")
    
    # Check if CUDA is available
    cuda_available = any('gpu' in str(d).lower() or 'cuda' in str(d).lower() for d in jax.devices())
    
    if cuda_available:
        print("✓ JAX CUDA is properly configured!")
    else:
        print("⚠ Warning: JAX is using CPU backend")
        print("  This will work but will be slower for export")
        
except Exception as e:
    print(f"✗ Error checking JAX: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("Checking ai-edge-torch installation...")
print("=" * 60)

try:
    from ai_edge_torch.generative.examples.gemma3 import gemma3
    from ai_edge_torch.generative.utilities import converter
    print("✓ ai-edge-torch is installed")
except ImportError as e:
    print(f"✗ Error: {e}")
    print("\nPlease install: uv pip install ai-edge-torch-nightly")
    sys.exit(1)

print("\n" + "=" * 60)
print("All dependencies are ready!")
print("=" * 60)
print("\nYou can now run: python export_litertm.py")
