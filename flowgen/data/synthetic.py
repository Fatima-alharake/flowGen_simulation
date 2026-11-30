import h5py
import numpy as np


def _navier_stokes_step(omega_hat, kx, ky, k_sq, dealias, nu, dt):
    def rhs(w_hat):
        psi_hat = w_hat / k_sq
        psi_hat[0, 0] = 0.0

        u = np.real(np.fft.ifft2(1j * ky * psi_hat))
        v = np.real(np.fft.ifft2(-1j * kx * psi_hat))
        dw_dx = np.real(np.fft.ifft2(1j * kx * w_hat))
        dw_dy = np.real(np.fft.ifft2(1j * ky * w_hat))

        adv_hat = np.fft.fft2(u * dw_dx + v * dw_dy) * dealias
        return -adv_hat - nu * k_sq * w_hat

    k1 = rhs(omega_hat)
    k2 = rhs(omega_hat + dt * k1)
    return omega_hat + 0.5 * dt * (k1 + k2)


def generate_divergence_free_field(
    grid_size: int = 128,
    nu: float = 5e-4,
    n_steps: int = 120,
    dt: float = 0.005,
    rng: np.random.Generator = None,
):
    if rng is None:
        rng = np.random.default_rng()

    kx_1d = np.fft.fftfreq(grid_size, d=1.0 / grid_size)
    ky_1d = np.fft.fftfreq(grid_size, d=1.0 / grid_size)
    kx, ky = np.meshgrid(kx_1d, ky_1d, indexing="ij")
    k_sq = kx**2 + ky**2
    k_sq[0, 0] = 1.0

    k_max = grid_size // 2
    dealias = ((np.abs(kx) < (2.0 / 3.0) * k_max) & (np.abs(ky) < (2.0 / 3.0) * k_max)).astype(np.float64)

    init_amp = np.exp(-k_sq / 16.0)
    phase = rng.uniform(0, 2 * np.pi, size=(grid_size, grid_size))
    omega_init = np.real(np.fft.ifft2(init_amp * (np.cos(phase) + 1j * np.sin(phase)) * dealias))
    omega_init = omega_init / (omega_init.std() + 1e-7) * 3.0
    omega_hat = np.fft.fft2(omega_init)

    for _ in range(n_steps):
        omega_hat = _navier_stokes_step(omega_hat, kx, ky, k_sq, dealias, nu, dt)

    psi_hat = omega_hat / k_sq
    psi_hat[0, 0] = 0.0
    u = np.real(np.fft.ifft2(1j * ky * psi_hat))
    v = np.real(np.fft.ifft2(-1j * kx * psi_hat))

    u = (u - u.mean()) / (u.std() + 1e-7)
    v = (v - v.mean()) / (v.std() + 1e-7)
    return np.stack([u, v], axis=0).astype(np.float32)


def generate_synthetic_kolmogorov(
    output_path: str,
    num_samples: int = 500,
    grid_size: int = 128,
    spectrum_decay: float = 3.0,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    data = np.zeros((num_samples, 2, grid_size, grid_size), dtype=np.float32)

    for i in range(num_samples):
        data[i] = generate_divergence_free_field(
            grid_size=grid_size,
            rng=rng,
        )

    with h5py.File(output_path, "w") as f:
        f.create_dataset("data", data=data, compression="gzip")
        f.attrs["grid_size"] = grid_size
        f.attrs["num_samples"] = num_samples
        f.attrs["channels"] = ["u", "v"]

    return data
