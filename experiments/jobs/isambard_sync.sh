uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install triton
uv pip install -U vllm[flashinfer]==0.15.1 ray[default] --torch-backend=auto --extra-index-url https://wheels.vllm.ai/0.15.1/vllm
python -c "import torch; print(torch.cuda.is_available()); print(torch.__version__)"
python -c "import vllm; print(vllm.__version__)"