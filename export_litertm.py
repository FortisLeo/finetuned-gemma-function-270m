"""
Export FunctionGemma 270M fine-tuned model to LiteRT-LM format for mobile deployment
Uses ai-edge-torch with PyTorch backend (no JAX required)
"""

import os
import sys

print("=" * 70)
print("LiteRT-LM Export for FunctionGemma 270M")
print("=" * 70)
print()

# Check if model exists
checkpoint_dir = "mobile-actions-functiongemma"
if not os.path.exists(checkpoint_dir):
    print(f"❌ Error: Model directory not found: {checkpoint_dir}")
    print("   Please run training first!")
    sys.exit(1)

print(f"✓ Found model checkpoint: {checkpoint_dir}")

# Import ai-edge-torch with PyTorch backend
print("Loading ai-edge-torch libraries...")
try:
    from ai_edge_torch.generative.examples.gemma3 import gemma3
    from ai_edge_torch.generative.utilities import converter
    from ai_edge_torch.generative.utilities.export_config import ExportConfig
    from ai_edge_torch.generative.layers import kv_cache
    print("✓ ai-edge-torch loaded successfully")
except ImportError as e:
    print(f"❌ Error importing ai-edge-torch: {e}")
    print("   Install with: uv pip install ai-edge-torch-nightly ai-edge-litert-nightly")
    sys.exit(1)

# Metadata for FunctionGemma
llm_metadata = r"""start_token: {
    token_ids: {
        ids: [ 2 ]
    }
}
stop_tokens: {
    token_str: "<end_of_turn>"
}
stop_tokens: {
    token_str: "<start_function_response>"
}
llm_model_type: {
    function_gemma: {}
}
"""

# Create output directory
litertlm_output_dir = 'litertlm/'
os.makedirs(litertlm_output_dir, exist_ok=True)
print(f"✓ Output directory: {litertlm_output_dir}")

# Create the LLM metadata file
metadata_path = os.path.join(litertlm_output_dir, 'base_llm_metadata.textproto')
with open(metadata_path, 'w') as f:
    f.write(llm_metadata)
print(f"✓ Created metadata file")

# Import the weights and build the PyTorch model
print()
print("Building PyTorch model from checkpoint...")
print("(This may take a few minutes...)")
try:
    pytorch_model = gemma3.build_model_270m(checkpoint_dir)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    sys.exit(1)

# Check for tokenizer.model (SentencePiece format required for LiteRT)
tokenizer_model_path = os.path.join(checkpoint_dir, 'tokenizer.model')
if not os.path.exists(tokenizer_model_path):
    print()
    print("⚠ tokenizer.model not found in checkpoint")
    print("  Downloading from base model (google/functiongemma-270m-it)...")
    try:
        from huggingface_hub import hf_hub_download
        tokenizer_model_path = hf_hub_download(
            repo_id="google/functiongemma-270m-it",
            filename="tokenizer.model",
            local_dir=checkpoint_dir,
            local_dir_use_symlinks=False
        )
        print(f"✓ Downloaded tokenizer.model")
    except Exception as e:
        print(f"❌ Error downloading tokenizer: {e}")
        print("   Please ensure you have accepted the model license at:")
        print("   https://huggingface.co/google/functiongemma-270m-it")
        sys.exit(1)
else:
    print("✓ Found tokenizer.model")

# Setup the export configurations
print()
print("Configuring export settings...")
export_config = ExportConfig()
export_config.kvcache_layout = kv_cache.KV_LAYOUT_TRANSPOSED
export_config.mask_as_input = True
print("✓ Export config ready")

# Convert to LiteRT-LM Format
print()
print("=" * 70)
print("Converting to LiteRT-LM format...")
print("This will take 5-10 minutes. Please wait...")
print("=" * 70)
print()

try:
    converter.convert_to_litert(
        pytorch_model,
        output_path=litertlm_output_dir,
        output_name_prefix="mobile-actions",
        prefill_seq_len=256,
        kv_cache_max_len=1024,
        quantize="dynamic_int8",  # INT8 quantization for mobile
        export_config=export_config,
        tokenizer_model_path=tokenizer_model_path,  # Use the downloaded/found tokenizer
        base_llm_metadata_path=metadata_path,
        output_format="litertlm",
    )
    
    print()
    print("=" * 70)
    print("✅ Export completed successfully!")
    print("=" * 70)
    print()
    
    # Show output file
    output_file = os.path.join(litertlm_output_dir, "mobile-actions_q8_ekv1024.litertlm")
    if os.path.exists(output_file):
        file_size = os.path.getsize(output_file) / (1024 * 1024)  # MB
        print(f"📱 Mobile model: {output_file}")
        print(f"   Size: {file_size:.1f} MB")
        print()
        print("Ready for deployment on mobile devices!")
    
except Exception as e:
    print()
    print("=" * 70)
    print(f"❌ Export failed: {e}")
    print("=" * 70)
    import traceback
    traceback.print_exc()
    sys.exit(1)
