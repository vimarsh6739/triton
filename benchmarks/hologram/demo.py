"""Design one phase mask for a 40 mm alien and a 60 mm QR code."""

import argparse
from pathlib import Path

import numpy as np
import qrcode
import zxingcpp
from scipy.special import fresnel

from render import write_sweep


SIDE = 80
PITCH = 15e-6           # square phase elements, metres
WAVELENGTH = 532e-9     # coherent green light, normal incidence
SCREEN_WIDTH = 1.1e-3   # same physical crop at every depth
PLANES_MM = (40, 60)
DEFAULT_MESSAGE = "TAKE ME TO YOUR GPU"


def targets(message):
    alien = [
        "0001000001000",
        "0000100010000",
        "0001111111000",
        "0011111111100",
        "0110011100110",
        "1110011100111",
        "1111111111111",
        "0101111111010",
        "0101000001010",
        "0001100011000",
        "0000000000000",
    ]
    qr = qrcode.QRCode(version=1, error_correction=qrcode.constants.ERROR_CORRECT_M, border=4)
    qr.add_data(message)
    qr.make(fit=False)
    bright = 1 - np.array(qr.get_matrix(), dtype=np.float32)
    near = np.zeros_like(bright)
    sprite = np.array([[float(bit) for bit in line] for line in alien])
    near[3:25, 1:27] = np.repeat(np.repeat(sprite, 2, axis=0), 2, axis=1)
    return np.stack([near, bright])


def fresnel_axis(samples, depth_mm):
    """Integral of the 1D Fresnel kernel over each finite-width mask element."""
    source = (np.arange(SIDE) - (SIDE - 1) / 2) * PITCH
    screen = ((np.arange(samples) + 0.5) / samples - 0.5) * SCREEN_WIDTH
    offset = source[None, :] - screen[:, None]
    scale = np.sqrt(2 / (WAVELENGTH * depth_mm * 1e-3))
    sin_lo, cos_lo = fresnel((offset - PITCH / 2) * scale)
    sin_hi, cos_hi = fresnel((offset + PITCH / 2) * scale)
    # A common phase factor cancels when computing intensity.
    return ((cos_hi - cos_lo) + 1j * (sin_hi - sin_lo)) / np.sqrt(2)


def design(patterns, phase_gradient=None):
    import torch
    if phase_gradient is None:
        from propagate import phase_gradient

    # Four samples across each target pixel. Each transfer row maps the mask to
    # one screen point. Separable Fresnel propagation gives us these rows exactly
    # within the model, and lets us independently render the final mask below.
    size = patterns.shape[-1] * 4
    axes = torch.tensor(np.stack([fresnel_axis(size, z) for z in PLANES_MM]),
                        device="cuda", dtype=torch.complex64)
    transfer = (axes[:, :, None, :, None] * axes[:, None, :, None, :]).reshape(-1, SIDE * SIDE)
    real = transfer.real.contiguous()
    imag = transfer.imag.contiguous()
    del transfer

    refs = torch.tensor(patterns, device="cuda").repeat_interleave(4, 1).repeat_interleave(4, 2)
    refs *= 0.28 / refs.mean(dim=(1, 2), keepdim=True)
    weights = torch.ones_like(refs)
    weights[1] = 3.0  # prioritize QR module contrast
    weights = weights.flatten() / refs.numel()
    refs = refs.flatten()
    phase = (2 * np.pi * torch.rand(SIDE * SIDE, generator=torch.Generator().manual_seed(42))).cuda()
    optimizer = torch.optim.Adam([phase], lr=0.14)
    for _ in range(360):
        phase.grad = phase_gradient(phase, real, imag, refs, weights)
        optimizer.step()
    return phase.reshape(SIDE, SIDE).cpu().numpy()


def project(phase, samples, depth_mm):
    axis = fresnel_axis(samples, depth_mm)
    field = axis @ np.exp(1j * phase.astype(np.float64)) @ axis.T
    return np.abs(field) ** 2


def scan(pixels):
    code = zxingcpp.read_barcode(pixels, formats=zxingcpp.BarcodeFormat.QRCode)
    return code.text if code is not None and code.valid else None


def main(argv=None, phase_gradient=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("hologram-result"))
    parser.add_argument("--mask", type=Path, help="replay a saved phase.npy on the CPU")
    parser.add_argument("--message", default=DEFAULT_MESSAGE, help="message for a version 1-M QR code")
    args = parser.parse_args(argv)
    try:
        patterns = targets(args.message)
    except qrcode.exceptions.DataOverflowError:
        parser.error("message is too long for a version 1-M QR code (try up to 20 uppercase letters)")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mask:
        phase = np.load(args.mask, allow_pickle=False)
        if phase.shape != (SIDE, SIDE):
            parser.error(f"expected a {SIDE} × {SIDE} mask")
    else:
        phase = design(patterns, phase_gradient)
        np.save(args.output / "phase.npy", phase)

    # Six evaluation samples per target pixel, all between the training samples.
    depths = np.arange(PLANES_MM[0], PLANES_MM[1] + 1)
    images = [project(phase, 6 * patterns.shape[-1], depth) for depth in depths]
    frames = [np.rint(255 * np.clip(2.5 * im, 0, 1)).astype(np.uint8) for im in images]
    write_sweep(args.output, phase, depths, frames)

    reference = patterns.repeat(6, axis=1).repeat(6, axis=2)
    for depth, im in zip(PLANES_MM, (images[0], images[-1])):
        scores = [np.corrcoef(im.ravel(), ref.ravel())[0, 1] for ref in reference]
        print(f"{depth} mm correlations: alien {scores[0]:.3f}, QR {scores[1]:.3f}")
    decoded = [scan(frames[i]) for i in (0, len(frames) // 2, -1)]
    print("ZXing at 40, 50, 60 mm:", decoded)
    if decoded != [None, None, args.message]:
        raise RuntimeError("The reconstructed depth reveal failed its QR check.")


if __name__ == "__main__":
    main()
