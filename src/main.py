import json
import torch


def compare_results(baseline: dict, optimized: dict):
    vram_reduction = baseline["peak_vram_mb"] - optimized["peak_vram_mb"]
    speedup = baseline["elapsed_seconds"] / optimized["elapsed_seconds"]

    print("\n" + "=" * 60)
    print("COMPARATIVO: BASELINE vs OTIMIZADO")
    print("=" * 60)
    print(f"{'Métrica':<35} {'Baseline':>12} {'Otimizado':>12}")
    print("-" * 60)
    print(f"{'VRAM carregamento (MB)':<35} {baseline['vram_load_mb']:>12.2f} {optimized['vram_load_mb']:>12.2f}")
    print(f"{'Pico VRAM geração (MB)':<35} {baseline['peak_vram_mb']:>12.2f} {optimized['peak_vram_mb']:>12.2f}")
    print(f"{'Tempo de geração (s)':<35} {baseline['elapsed_seconds']:>12.2f} {optimized['elapsed_seconds']:>12.2f}")
    print(f"{'Tokens/segundo':<35} {baseline['tokens_per_second']:>12.2f} {optimized['tokens_per_second']:>12.2f}")
    print("-" * 60)
    print(f"Redução de VRAM durante geração: {vram_reduction:.2f} MB")
    print(f"Speedup de tempo: {speedup:.2f}x")

    return {
        "baseline": baseline,
        "optimized": optimized,
        "vram_reduction_mb": round(vram_reduction, 2),
        "speedup_x": round(speedup, 2),
    }


def save_report(report: dict, path: str = "benchmark_report.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nRelatório salvo em: {path}")


def main():
    from benchmark_baseline import run_baseline_benchmark
    from benchmark_optimized import run_optimized_benchmark

    torch.cuda.empty_cache()
    baseline_results = run_baseline_benchmark()

    torch.cuda.empty_cache()
    optimized_results = run_optimized_benchmark()

    report = compare_results(baseline_results, optimized_results)
    save_report(report)


if __name__ == "__main__":
    main()