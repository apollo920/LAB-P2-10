import time
import torch
from model_loader import load_model_quantized, generate_synthetic_medical_context, tokenize_context


def generate_with_optimizations(model, input_ids, max_new_tokens: int = 100):
    model.config.use_cache = True
    torch.cuda.reset_peak_memory_stats()

    start = time.time()

    with torch.no_grad():
        output = model.generate(
            input_ids.to(model.device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    elapsed = time.time() - start
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)

    return output, elapsed, peak_vram


def run_optimized_benchmark():
    print("=" * 60)
    print("BENCHMARK OTIMIZADO — KV Cache + FlashAttention-2")
    print("=" * 60)

    model, tokenizer, vram_load = load_model_quantized(use_flash_attention=True)

    context_text = generate_synthetic_medical_context(target_tokens=12000)
    tokens = tokenize_context(tokenizer, context_text, max_length=4096)
    input_ids = tokens["input_ids"]

    print(f"\nIniciando geração de 100 tokens COM cache e FlashAttention-2...")
    output, elapsed, peak_vram = generate_with_optimizations(model, input_ids)

    tokens_generated = output.shape[1] - input_ids.shape[1]

    print("\n--- RESULTADOS OTIMIZADOS ---")
    print(f"VRAM carregamento do modelo:  {vram_load:.2f} MB")
    print(f"Pico de VRAM durante geração: {peak_vram:.2f} MB")
    print(f"Tempo total de geração:       {elapsed:.2f}s")
    print(f"Tokens gerados:               {tokens_generated}")
    print(f"Tokens/segundo:               {tokens_generated / elapsed:.2f}")

    results = {
        "vram_load_mb": round(vram_load, 2),
        "peak_vram_mb": round(peak_vram, 2),
        "elapsed_seconds": round(elapsed, 2),
        "tokens_generated": tokens_generated,
        "tokens_per_second": round(tokens_generated / elapsed, 2),
        "use_cache": True,
        "flash_attention": True,
    }

    return results


if __name__ == "__main__":
    results = run_optimized_benchmark()
    print("\nResultados salvos:", results)