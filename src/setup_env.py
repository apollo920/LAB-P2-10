import subprocess
import sys
import torch


def check_gpu():
    if not torch.cuda.is_available():
        print("AVISO: Nenhuma GPU detectada. O laboratório foi projetado para rodar com CUDA.")
        return None
    device = torch.cuda.get_device_name(0)
    vram_total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    print(f"GPU: {device}")
    print(f"VRAM total: {vram_total:.0f} MB")
    return device


def install_packages():
    packages = [
        "torch>=2.1.0",
        "transformers>=4.40.0",
        "bitsandbytes>=0.43.0",
        "accelerate>=0.29.0",
        "flash-attn>=2.5.0",
        "sentencepiece>=0.1.99",
        "psutil>=5.9.0",
    ]
    for pkg in packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])
    print("Dependências instaladas com sucesso.")


if __name__ == "__main__":
    install_packages()
    check_gpu()