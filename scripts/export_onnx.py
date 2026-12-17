import argparse
import json
import os
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from flowgen.data import PDEBenchDataset
from flowgen.models import LightweightUNet, ConditionalVAE
from flowgen.utils import load_config, load_checkpoint


class CVAEInferenceWrapper(nn.Module):
    """ONNX-friendly wrapper for ConditionalVAE taking (x_lr, eps) -> pred."""

    def __init__(self, cvae: ConditionalVAE):
        super().__init__()
        self.cvae = cvae

    def forward(self, x_lr: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        x_lr_up = self.cvae._upsample_lr(x_lr)
        cond_feats = self.cvae.encode_condition(x_lr_up)
        _, _, c3_feat = cond_feats
        prior_mu, prior_logvar = self.cvae.encode_prior(c3_feat)
        std = torch.exp(0.5 * prior_logvar)
        z = prior_mu + eps * std
        return self.cvae.decode(z, cond_feats, x_lr_up)


def build_model(cfg_path: str, ckpt_path: str) -> tuple[nn.Module, str, dict]:
    cfg = load_config(cfg_path)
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
    elif m_type == "cvae":
        model = ConditionalVAE(
            in_channels=m_cfg.get("in_channels", 2),
            out_channels=m_cfg.get("out_channels", 2),
            latent_channels=m_cfg.get("latent_channels", 16),
            base_channels=m_cfg.get("base_channels", 32),
            scale_factor=m_cfg.get("scale_factor", 4),
            learned_prior=m_cfg.get("learned_prior", True),
            residual_learning=m_cfg.get("residual_learning", True),
        )
    else:
        raise ValueError(f"Unknown model type: {m_type}")

    load_checkpoint(model=model, path=ckpt_path, device=torch.device("cpu"))
    model.eval()
    return model, m_type, m_cfg


def export_model_to_onnx(
    name: str,
    cfg_path: str,
    ckpt_path: str,
    out_path: str,
) -> None:
    model, m_type, m_cfg = build_model(cfg_path, ckpt_path)
    in_c = m_cfg.get("in_channels", 2)
    latent_c = m_cfg.get("latent_channels", 16)

    dummy_lr = torch.randn(1, in_c, 16, 16)
    test_lr_32 = torch.randn(2, in_c, 32, 32)

    if m_type == "unet":
        export_mod = model
        inputs = (dummy_lr,)
        input_names = ["x_lr"]
        dynamic_axes = {
            "x_lr": {0: "batch", 2: "height", 3: "width"},
            "pred": {0: "batch", 2: "out_height", 3: "out_width"},
        }
        with torch.no_grad():
            pt_out_16 = export_mod(dummy_lr).numpy()
            pt_out_32 = export_mod(test_lr_32).numpy()
    else:
        export_mod = CVAEInferenceWrapper(model)
        dummy_eps = torch.randn(1, latent_c, 16, 16)
        test_eps_32 = torch.randn(2, latent_c, 32, 32)
        inputs = (dummy_lr, dummy_eps)
        input_names = ["x_lr", "eps"]
        dynamic_axes = {
            "x_lr": {0: "batch", 2: "height", 3: "width"},
            "eps": {0: "batch", 2: "height", 3: "width"},
            "pred": {0: "batch", 2: "out_height", 3: "out_width"},
        }
        with torch.no_grad():
            pt_out_16 = export_mod(dummy_lr, dummy_eps).numpy()
            pt_out_32 = export_mod(test_lr_32, test_eps_32).numpy()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.onnx.export(
        export_mod,
        inputs,
        out_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=input_names,
        output_names=["pred"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )

    # Ensure single self-contained file (no external data)
    onnx_model = onnx.load(out_path)
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, out_path, save_as_external_data=False)

    # Verify with onnxruntime on both 16x16 and 32x32
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    if m_type == "unet":
        ort_16 = sess.run(None, {"x_lr": dummy_lr.numpy()})[0]
        ort_32 = sess.run(None, {"x_lr": test_lr_32.numpy()})[0]
    else:
        ort_16 = sess.run(None, {"x_lr": dummy_lr.numpy(), "eps": dummy_eps.numpy()})[0]
        ort_32 = sess.run(None, {"x_lr": test_lr_32.numpy(), "eps": test_eps_32.numpy()})[0]

    diff_16 = float(np.max(np.abs(pt_out_16 - ort_16)))
    diff_32 = float(np.max(np.abs(pt_out_32 - ort_32)))
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[{name}] -> {out_path} ({size_mb:.2f} MB) | max_diff_16={diff_16:.2e}, max_diff_32={diff_32:.2e}")


def export_samples(out_json_path: str) -> None:
    samples = []
    sources = [
        ("Synthetic Kolmogorov (64x64)", "data/synthetic_kolmogorov.h5", [0, 5]),
        ("Real PDEArena NS-2D (128x128)", "data/pdearena_ns2d_sample.h5", [0, 14]),
    ]

    for label, path, indices in sources:
        if not os.path.exists(path):
            print(f"Skipping sample export for {path} (not found).")
            continue
        train_ds = PDEBenchDataset(file_path=path, split="train", scale_factor=4, normalize=True)
        test_ds = PDEBenchDataset(
            file_path=path,
            split="test",
            scale_factor=4,
            normalize=True,
            stats=train_ds.normalization_stats,
        )
        for idx in indices:
            if idx >= len(test_ds):
                continue
            lr, hr = test_ds[idx]
            samples.append({
                "id": f"{'synth' if 'synthetic' in path else 'pdearena'}_{idx}",
                "label": f"{label} — Test #{idx}",
                "lr_shape": list(lr.shape),
                "hr_shape": list(hr.shape),
                "lr": np.round(lr.numpy(), 4).flatten().tolist(),
                "hr": np.round(hr.numpy(), 4).flatten().tolist(),
            })

    os.makedirs(os.path.dirname(out_json_path), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump({"samples": samples}, f)
    size_mb = os.path.getsize(out_json_path) / (1024 * 1024)
    print(f"Exported {len(samples)} samples -> {out_json_path} ({size_mb:.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Export FlowSR models to ONNX and sample fields for GitHub Pages.")
    parser.add_argument("--out-dir", type=str, default="docs")
    args = parser.parse_args()

    models = [
        ("unet_baseline", "configs/unet_baseline.yaml", "outputs/unet_baseline/best_checkpoint.pt"),
        ("cvae_baseline", "configs/cvae_baseline.yaml", "outputs/cvae_baseline/best_checkpoint.pt"),
        ("cvae_physics_tuned_real", "configs/cvae_physics_tuned_real.yaml", "outputs/cvae_physics_tuned_real/best_checkpoint.pt"),
    ]

    for name, cfg_path, ckpt_path in models:
        if not os.path.exists(ckpt_path):
            print(f"Skipping {name}: {ckpt_path} not found.")
            continue
        export_model_to_onnx(
            name=name,
            cfg_path=cfg_path,
            ckpt_path=ckpt_path,
            out_path=os.path.join(args.out_dir, "models", f"{name}.onnx"),
        )

    export_samples(os.path.join(args.out_dir, "samples", "samples.json"))


if __name__ == "__main__":
    main()
