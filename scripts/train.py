import argparse
import os
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from flowgen.models import LightweightUNet, ConditionalVAE
from flowgen.data import PDEBenchDataset
from flowgen.losses import CompositeLoss
from flowgen.metrics import compute_field_metrics, compute_physics_metrics
from flowgen.utils import set_seed, get_device, load_config, save_checkpoint, plot_reconstruction_sample


def build_model(cfg):
    m_cfg = cfg["model"]
    m_type = m_cfg.get("type", "unet").lower()

    if m_type == "unet":
        return LightweightUNet(
            in_channels=m_cfg.get("in_channels", 2),
            out_channels=m_cfg.get("out_channels", 2),
            base_channels=m_cfg.get("base_channels", 32),
            channel_multipliers=m_cfg.get("channel_multipliers", [1, 2, 4]),
            scale_factor=m_cfg.get("scale_factor", 4),
            residual_learning=m_cfg.get("residual_learning", True),
        )
    elif m_type == "cvae":
        return ConditionalVAE(
            in_channels=m_cfg.get("in_channels", 2),
            out_channels=m_cfg.get("out_channels", 2),
            latent_channels=m_cfg.get("latent_channels", 16),
            base_channels=m_cfg.get("base_channels", 32),
            scale_factor=m_cfg.get("scale_factor", 4),
            learned_prior=m_cfg.get("learned_prior", True),
            residual_learning=m_cfg.get("residual_learning", True),
        )
    raise ValueError(f"Unknown model type: {m_type}")


def build_loss(cfg):
    l_cfg = cfg.get("loss", {})
    return CompositeLoss(
        recon_weight=l_cfg.get("recon_weight", 1.0),
        kl_weight=l_cfg.get("kl_weight", 0.0),
        vorticity_weight=l_cfg.get("vorticity_weight", 0.0),
        divergence_weight=l_cfg.get("divergence_weight", 0.0),
        spectral_weight=l_cfg.get("spectral_weight", 0.0),
        gradient_weight=l_cfg.get("gradient_weight", 0.0),
        recon_type=l_cfg.get("recon_type", "l1"),
    )


def train_one_epoch(model, loader, criterion, optimizer, device, is_cvae, beta):
    model.train()
    total_loss = 0.0
    loss_breakdown = {}

    for lr_batch, hr_batch in loader:
        lr_batch = lr_batch.to(device)
        hr_batch = hr_batch.to(device)

        optimizer.zero_grad()

        if is_cvae:
            out = model(lr_batch, hr_batch)
            recon = out["recon"]
            losses = criterion(
                pred=recon,
                target=hr_batch,
                post_mu=out.get("post_mu"),
                post_logvar=out.get("post_logvar"),
                prior_mu=out.get("prior_mu"),
                prior_logvar=out.get("prior_logvar"),
                beta=beta,
            )
        else:
            recon = model(lr_batch)
            losses = criterion(pred=recon, target=hr_batch)

        loss = losses["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        for k, v in losses.items():
            loss_breakdown[k] = loss_breakdown.get(k, 0.0) + v.item()

    n = len(loader)
    return total_loss / n, {k: v / n for k, v in loss_breakdown.items()}


@torch.no_grad()
def evaluate(model, loader, criterion, device, is_cvae):
    model.eval()
    total_loss = 0.0
    field_metrics_sum = {}
    physics_metrics_sum = {}
    n = len(loader)

    for lr_batch, hr_batch in loader:
        lr_batch = lr_batch.to(device)
        hr_batch = hr_batch.to(device)

        if is_cvae:
            sample_out = model.sample(lr_batch, num_samples=8)
            recon = sample_out["mean"]
            losses = criterion(pred=recon, target=hr_batch)
        else:
            recon = model(lr_batch)
            losses = criterion(pred=recon, target=hr_batch)

        total_loss += losses["total"].item()

        f_metrics = compute_field_metrics(recon, hr_batch)
        p_metrics = compute_physics_metrics(recon, hr_batch)

        for k, v in f_metrics.items():
            field_metrics_sum[k] = field_metrics_sum.get(k, 0.0) + v
        for k, v in p_metrics.items():
            physics_metrics_sum[k] = physics_metrics_sum.get(k, 0.0) + v

    res = {k: v / n for k, v in field_metrics_sum.items()}
    res.update({k: v / n for k, v in physics_metrics_sum.items()})
    res["val_loss"] = total_loss / n
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    t_cfg = cfg["training"]
    d_cfg = cfg["data"]

    set_seed(t_cfg.get("seed", 42))
    device = get_device(t_cfg.get("device", "auto"))

    os.makedirs(t_cfg["save_dir"], exist_ok=True)

    train_ds = PDEBenchDataset(
        file_path=d_cfg["data_path"],
        split="train",
        split_ratios=tuple(d_cfg.get("split_ratios", [0.7, 0.15, 0.15])),
        scale_factor=d_cfg.get("scale_factor", 4),
        degradation_mode=d_cfg.get("degradation_mode", "bicubic"),
        normalize=d_cfg.get("normalize", True),
    )
    val_ds = PDEBenchDataset(
        file_path=d_cfg["data_path"],
        split="val",
        split_ratios=tuple(d_cfg.get("split_ratios", [0.7, 0.15, 0.15])),
        scale_factor=d_cfg.get("scale_factor", 4),
        degradation_mode=d_cfg.get("degradation_mode", "bicubic"),
        normalize=d_cfg.get("normalize", True),
        stats=train_ds.normalization_stats,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=d_cfg.get("batch_size", 16),
        shuffle=True,
        num_workers=d_cfg.get("num_workers", 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=d_cfg.get("batch_size", 16),
        shuffle=False,
        num_workers=d_cfg.get("num_workers", 0),
    )

    model = build_model(cfg).to(device)
    is_cvae = isinstance(model, ConditionalVAE)

    criterion = build_loss(cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg.get("lr", 1e-3)),
        weight_decay=float(t_cfg.get("weight_decay", 1e-5)),
    )

    epochs = args.epochs if args.epochs is not None else t_cfg.get("epochs", 30)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=float(t_cfg.get("min_lr", 1e-5)),
    )

    best_val_loss = float("inf")
    history = []
    kl_warmup = cfg.get("loss", {}).get("kl_warmup_epochs", 1)

    for epoch in range(1, epochs + 1):
        beta = min(1.0, epoch / max(1, kl_warmup)) if is_cvae else 1.0

        train_loss, train_details = train_one_epoch(
            model, train_loader, criterion, optimizer, device, is_cvae, beta
        )
        scheduler.step()

        val_metrics = evaluate(model, val_loader, criterion, device, is_cvae)

        log_entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["val_loss"],
            "val_rmse": val_metrics["rmse"],
            "val_psnr": val_metrics["psnr"],
            "val_ssim": val_metrics["ssim"],
            "val_vort_corr": val_metrics["vorticity_correlation"],
            "val_enstrophy_rel_err": val_metrics["enstrophy_rel_err"],
        }
        history.append(log_entry)

        if epoch % t_cfg.get("log_interval", 5) == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoch [{epoch:03d}/{epochs:03d}] "
                f"Train: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | "
                f"RMSE: {val_metrics['rmse']:.4f} | "
                f"PSNR: {val_metrics['psnr']:.2f}dB | "
                f"VortCorr: {val_metrics['vorticity_correlation']:.3f}"
            )

        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=val_metrics,
                path=os.path.join(t_cfg["save_dir"], "best_checkpoint.pt"),
            )

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epochs,
        metrics=val_metrics,
        path=os.path.join(t_cfg["save_dir"], "latest_checkpoint.pt"),
    )

    with open(os.path.join(t_cfg["save_dir"], "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    sample_lr, sample_hr = val_ds[0]
    sample_lr_t = sample_lr.unsqueeze(0).to(device)
    with torch.no_grad():
        if is_cvae:
            s_out = model.sample(sample_lr_t, num_samples=16)
            pred_sample = s_out["mean"].squeeze(0)
            unc_sample = s_out["std"].squeeze(0)
        else:
            pred_sample = model(sample_lr_t).squeeze(0)
            unc_sample = None

    plot_reconstruction_sample(
        lr=sample_lr,
        hr=sample_hr,
        pred=pred_sample,
        save_path=os.path.join(t_cfg["save_dir"], "sample_reconstruction.png"),
        uncertainty=unc_sample,
    )


if __name__ == "__main__":
    main()
