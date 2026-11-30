import argparse
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

from flowgen.data import PDEBenchDataset
from flowgen.metrics import compute_kinetic_energy_spectrum
from flowgen.utils import (
    set_seed,
    get_device,
    load_config,
    plot_reconstruction_sample,
    plot_vorticity_comparison,
    plot_energy_spectrum,
    plot_uncertainty_calibration,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import load_model_from_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/eval_bench.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs/figures")
    parser.add_argument("--sample_idx", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(42)
    device = get_device(cfg.get("device", "auto"))
    os.makedirs(args.output_dir, exist_ok=True)
    scale_factor = cfg.get("scale_factor", 4)

    train_ds = PDEBenchDataset(
        file_path=cfg["data_path"],
        split="train",
        scale_factor=scale_factor,
        normalize=True,
    )
    test_ds = PDEBenchDataset(
        file_path=cfg["data_path"],
        split="test",
        scale_factor=scale_factor,
        normalize=True,
        stats=train_ds.normalization_stats,
    )
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    lr_sample, hr_sample = test_ds[args.sample_idx]
    lr_t = lr_sample.unsqueeze(0).to(device)
    hr_t = hr_sample.unsqueeze(0).to(device)

    all_hr = torch.cat([hr_b for _, hr_b in test_loader], dim=0).to(device)
    all_lr = torch.cat([lr_b for lr_b, _ in test_loader], dim=0).to(device)

    spectra = {}
    k_bins, target_spec = compute_kinetic_energy_spectrum(all_hr)
    spectra["Target HR"] = target_spec

    lr_up_all = torch.nn.functional.interpolate(all_lr, scale_factor=scale_factor, mode="bicubic", align_corners=False)
    _, lr_spec = compute_kinetic_energy_spectrum(lr_up_all)
    spectra["Bicubic LR"] = lr_spec

    for m_entry in cfg["models"]:
        name = m_entry["name"]
        ckpt = m_entry["checkpoint"]
        if not os.path.exists(ckpt):
            continue

        model, m_type = load_model_from_checkpoint(m_entry, device)

        with torch.no_grad():
            if m_type == "cvae":
                mc_out = model.sample(lr_t, num_samples=16)
                pred_sample = mc_out["mean"]
                unc_sample = mc_out["std"]

                mc_all = model.sample(all_lr, num_samples=16)
                pred_all = mc_all["mean"]
                unc_all = mc_all["std"]
            else:
                pred_sample = model(lr_t)
                unc_sample = None
                pred_all = model(all_lr)
                unc_all = None

        safe_name = name.lower().replace(" ", "_").replace("+", "plus").replace("/", "_")
        plot_reconstruction_sample(
            lr=lr_sample,
            hr=hr_sample,
            pred=pred_sample.squeeze(0),
            uncertainty=unc_sample.squeeze(0) if unc_sample is not None else None,
            save_path=os.path.join(args.output_dir, f"recon_{safe_name}.png"),
        )

        plot_vorticity_comparison(
            hr=hr_sample,
            pred=pred_sample.squeeze(0),
            save_path=os.path.join(args.output_dir, f"vorticity_{safe_name}.png"),
        )

        _, pred_spec = compute_kinetic_energy_spectrum(pred_all)
        spectra[name] = pred_spec

        if m_type == "cvae" and unc_all is not None:
            err = torch.abs(all_hr - pred_all).detach().cpu().numpy()
            std_np = unc_all.detach().cpu().numpy()
            plot_uncertainty_calibration(
                pred_std=std_np,
                abs_err=err,
                save_path=os.path.join(args.output_dir, f"calibration_{safe_name}.png"),
            )

    plot_energy_spectrum(
        k_bins=k_bins,
        spectra_dict=spectra,
        save_path=os.path.join(args.output_dir, "energy_spectra_comparison.png"),
    )
    print(f"Physics evaluation figures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
