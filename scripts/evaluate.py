import argparse
import os
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
try:
    from tabulate import tabulate
except ImportError:
    tabulate = None

from flowgen.data import PDEBenchDataset
from flowgen.models import LightweightUNet, ConditionalVAE
from flowgen.metrics import (
    compute_field_metrics,
    compute_physics_metrics,
    compute_uncertainty_metrics,
)
from flowgen.utils import set_seed, get_device, load_config, load_checkpoint


def load_model_from_checkpoint(m_entry, device):
    cfg = load_config(m_entry["config"])
    m_cfg = cfg["model"]
    m_type = m_cfg.get("type", "unet").lower()

    if m_type == "unet":
        model = LightweightUNet(
            in_channels=m_cfg.get("in_channels", 2),
            out_channels=m_cfg.get("out_channels", 2),
            base_channels=m_cfg.get("base_channels", 32),
            channel_multipliers=m_cfg.get("channel_multipliers", [1, 2, 4]),
            scale_factor=m_cfg.get("scale_factor", 4),
            residual_learning=m_cfg.get("residual_learning", True),
        )
    else:
        model = ConditionalVAE(
            in_channels=m_cfg.get("in_channels", 2),
            out_channels=m_cfg.get("out_channels", 2),
            latent_channels=m_cfg.get("latent_channels", 16),
            base_channels=m_cfg.get("base_channels", 32),
            scale_factor=m_cfg.get("scale_factor", 4),
            learned_prior=m_cfg.get("learned_prior", True),
            residual_learning=m_cfg.get("residual_learning", True),
        )

    load_checkpoint(model=model, path=m_entry["checkpoint"], device=device)
    model.to(device)
    model.eval()
    return model, m_type


def evaluate_bicubic_on_dataset(loader, device, scale_factor=4):
    all_field_metrics = []
    all_physics_metrics = []

    for lr_batch, hr_batch in loader:
        lr_batch = lr_batch.to(device)
        hr_batch = hr_batch.to(device)
        with torch.no_grad():
            pred = F.interpolate(lr_batch, scale_factor=scale_factor, mode="bicubic", align_corners=False)

        all_field_metrics.append(compute_field_metrics(pred, hr_batch))
        all_physics_metrics.append(compute_physics_metrics(pred, hr_batch))

    avg_field = {k: float(torch.tensor([m[k] for m in all_field_metrics]).mean().item()) for k in all_field_metrics[0]}
    avg_phys = {k: float(torch.tensor([m[k] for m in all_physics_metrics]).mean().item()) for k in all_physics_metrics[0]}
    return {**avg_field, **avg_phys}


def evaluate_model_on_dataset(model, m_type, loader, device, num_samples_mc=16, alpha=0.05):
    all_field_metrics = []
    all_physics_metrics = []
    all_unc_metrics = []

    for lr_batch, hr_batch in loader:
        lr_batch = lr_batch.to(device)
        hr_batch = hr_batch.to(device)

        with torch.no_grad():
            if m_type == "cvae":
                mc_out = model.sample(lr_batch, num_samples=num_samples_mc)
                pred = mc_out["mean"]
                unc_eval = compute_uncertainty_metrics(mc_out["samples"], hr_batch, alpha=alpha)
                all_unc_metrics.append(unc_eval)
            else:
                pred = model(lr_batch)

        f_metrics = compute_field_metrics(pred, hr_batch)
        p_metrics = compute_physics_metrics(pred, hr_batch)

        all_field_metrics.append(f_metrics)
        all_physics_metrics.append(p_metrics)

    avg_field = {k: float(torch.tensor([m[k] for m in all_field_metrics]).mean().item()) for k in all_field_metrics[0]}
    avg_phys = {k: float(torch.tensor([m[k] for m in all_physics_metrics]).mean().item()) for k in all_physics_metrics[0]}

    res = {**avg_field, **avg_phys}
    if all_unc_metrics:
        avg_unc = {k: float(torch.tensor([m[k] for m in all_unc_metrics]).mean().item()) for k in all_unc_metrics[0]}
        res.update(avg_unc)

    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/eval_bench.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(42)
    device = get_device(cfg.get("device", "auto"))

    data_path = cfg["data_path"]
    scale_factor = cfg.get("scale_factor", 4)
    batch_size = cfg.get("batch_size", 16)
    num_samples_mc = cfg.get("num_samples_mc", 16)
    alpha = cfg.get("alpha_coverage", 0.05)
    output_dir = cfg.get("output_dir", "outputs/benchmark_results")
    os.makedirs(output_dir, exist_ok=True)

    train_ds = PDEBenchDataset(
        file_path=data_path,
        split="train",
        scale_factor=scale_factor,
        normalize=True,
    )
    test_ds = PDEBenchDataset(
        file_path=data_path,
        split="test",
        scale_factor=scale_factor,
        normalize=True,
        stats=train_ds.normalization_stats,
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    results = {}
    table_rows = []

    print("Evaluating Bicubic Interpolation...")
    bic_results = evaluate_bicubic_on_dataset(test_loader, device, scale_factor=scale_factor)
    results["Bicubic Baseline"] = bic_results
    table_rows.append([
        "Bicubic Baseline",
        f"{bic_results['rmse']:.4f}",
        f"{bic_results['rel_l2']:.4f}",
        f"{bic_results['psnr']:.2f}",
        f"{bic_results['ssim']:.3f}",
        f"{bic_results['vorticity_correlation']:.3f}",
        f"{bic_results['enstrophy_rel_err']:.4f}",
        f"{bic_results['spectrum_rel_l2']:.4f}",
        "-",
        "-",
        "-",
    ])

    for m_entry in cfg["models"]:
        name = m_entry["name"]
        ckpt = m_entry["checkpoint"]
        if not os.path.exists(ckpt):
            print(f"Skipping {name}: checkpoint {ckpt} not found.")
            continue

        print(f"Evaluating {name}...")
        model, m_type = load_model_from_checkpoint(m_entry, device)
        m_results = evaluate_model_on_dataset(
            model=model,
            m_type=m_type,
            loader=test_loader,
            device=device,
            num_samples_mc=num_samples_mc,
            alpha=alpha,
        )
        results[name] = m_results

        table_rows.append([
            name,
            f"{m_results['rmse']:.4f}",
            f"{m_results['rel_l2']:.4f}",
            f"{m_results['psnr']:.2f}",
            f"{m_results['ssim']:.3f}",
            f"{m_results['vorticity_correlation']:.3f}",
            f"{m_results['enstrophy_rel_err']:.4f}",
            f"{m_results['spectrum_rel_l2']:.4f}",
            f"{m_results.get('picp', '-'):.3f}" if 'picp' in m_results else "-",
            f"{m_results.get('mpiw', '-'):.3f}" if 'mpiw' in m_results else "-",
            f"{m_results.get('error_spread_correlation', '-'):.3f}" if 'error_spread_correlation' in m_results else "-",
        ])

    headers = [
        "Model", "RMSE", "Rel L2", "PSNR (dB)", "SSIM",
        "Vort Corr", "Enstrophy RelErr", "Spec Rel L2",
        "PICP (95%)", "MPIW", "Spread-Err Corr"
    ]

    if tabulate is not None:
        table_txt = tabulate(table_rows, headers=headers, tablefmt="github")
    else:
        header_line = "| " + " | ".join(headers) + " |"
        sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
        rows_lines = ["| " + " | ".join(str(c) for c in r) + " |" for r in table_rows]
        table_txt = "\n".join([header_line, sep_line] + rows_lines)

    print("\n" + table_txt + "\n")

    report_path = os.path.join(output_dir, "benchmark_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Fluid Dynamics Spatial Super-Resolution Benchmark\n\n")
        f.write(f"Dataset: `{data_path}` (Scale factor: {scale_factor}x)\n\n")
        f.write("## Quantitative Results\n\n")
        f.write(table_txt + "\n\n")

    json_path = os.path.join(output_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {report_path} and {json_path}")


if __name__ == "__main__":
    main()
