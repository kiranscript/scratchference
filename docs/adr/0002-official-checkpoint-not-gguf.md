# Load the official NVFP4/MXFP8 checkpoint, not a GGUF

The engine reads the official safetensors checkpoint and decodes the expert weights itself: NVFP4 with FP8 scales per 16 values, and MXFP8 with power-of-two scales per 32 values. That's about ten lines of PyTorch for each format. This is the precision the model was released in, so there's no extra quantization loss to rule out when output looks wrong, and the tensor names match the reference. Community GGUFs are smaller, but their K-quant and IQ formats are much more work to decode, and their tensor names differ from the reference.
