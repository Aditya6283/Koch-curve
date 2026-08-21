"""Analysis: box-counting dimension, length growth, snowflake area, benchmark."""

import torch
import numpy as np
import matplotlib.pyplot as plt
import time

from koch import koch_curve, koch_snowflake, device, SIN60


def rasterise(points, res, bounds):
    """Draw the polyline into a res x res occupancy grid.

    Segments are densely sampled so short segments are not missed.
    """
    x_min, x_max, y_min, y_max = bounds

    p0 = points[:-1]
    p1 = points[1:]

    # sample along each segment
    t = torch.linspace(0, 1, 4, device=points.device).view(1, -1, 1)
    samples = p0.unsqueeze(1) * (1 - t) + p1.unsqueeze(1) * t
    samples = samples.reshape(-1, 2)

    xi = ((samples[:, 0] - x_min) / (x_max - x_min) * (res - 1)).long()
    yi = ((samples[:, 1] - y_min) / (y_max - y_min) * (res - 1)).long()

    valid = (xi >= 0) & (xi < res) & (yi >= 0) & (yi < res)
    flat = yi[valid] * res + xi[valid]

    grid = torch.zeros(res * res, dtype=torch.float32, device=points.device)
    grid.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
    return (grid.reshape(res, res) > 0)


# ---------------------------------------------------------------------
# 1. Box-counting dimension
# ---------------------------------------------------------------------
def box_count(occupied, sizes):
    counts = []
    for s in sizes:
        h, w = occupied.shape
        H, W = h // s, w // s
        trimmed = occupied[:H * s, :W * s]
        blocks = trimmed.reshape(H, s, W, s).any(dim=1).any(dim=2)
        counts.append(blocks.sum().item())
    return np.array(counts, dtype=float)


def dimension_analysis(levels=8, res=2048):
    curve = koch_curve(levels, device)
    occupied = rasterise(curve, res, (0.0, 1.0, -0.1, 0.4))

    sizes = np.array([2, 4, 8, 16, 32, 64, 128])
    counts = box_count(occupied, sizes)

    log_inv_eps = np.log(res / sizes)
    log_counts = np.log(counts)
    slope, intercept = np.polyfit(log_inv_eps, log_counts, 1)

    theoretical = np.log(4) / np.log(3)
    print(f"Measured dimension:     {slope:.4f}")
    print(f"Theoretical log4/log3:  {theoretical:.4f}")
    print(f"Relative error:         {abs(slope-theoretical)/theoretical*100:.2f}%")

    plt.figure(figsize=(7, 5))
    plt.plot(log_inv_eps, log_counts, 'o-', label=f'measured, slope={slope:.3f}')
    plt.plot(log_inv_eps, theoretical * log_inv_eps + intercept, '--',
             label=f'theoretical, slope={theoretical:.3f}')
    plt.xlabel('log(1/epsilon)')
    plt.ylabel('log N(epsilon)')
    plt.title('Box-counting dimension of the Koch curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig("dimension.png", dpi=150)
    plt.show()
    return slope


# ---------------------------------------------------------------------
# 2. Length growth: measured vs (4/3)^n
# ---------------------------------------------------------------------
def length_growth(max_level=10):
    measured, theoretical = [], []
    for n in range(max_level + 1):
        pts = koch_curve(n, device)
        seg = pts[1:] - pts[:-1]
        measured.append(torch.norm(seg, dim=1).sum().item())
        theoretical.append((4 / 3) ** n)
        print(f"level {n:2d}: measured={measured[-1]:.6f}  "
              f"theoretical={theoretical[-1]:.6f}")

    plt.figure(figsize=(7, 5))
    plt.semilogy(range(max_level + 1), measured, 'o-', label='measured')
    plt.semilogy(range(max_level + 1), theoretical, '--', label='(4/3)^n')
    plt.xlabel('level')
    plt.ylabel('total length')
    plt.title('Koch curve length diverges')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("length.png", dpi=150)
    plt.show()


# ---------------------------------------------------------------------
# 3. Snowflake area converges to 8/5 of the initial triangle
# ---------------------------------------------------------------------
def snowflake_area(max_level=8):
    """Shoelace formula on the closed polygon."""
    areas = []
    for n in range(max_level + 1):
        pts = koch_snowflake(n, device).cpu().numpy()
        x, y = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:]))
        areas.append(area)

    base = areas[0]
    ratios = [a / base for a in areas]
    for n, r in enumerate(ratios):
        print(f"level {n}: area/base = {r:.6f}")
    print(f"Theoretical limit: {8/5:.6f}")

    plt.figure(figsize=(7, 5))
    plt.plot(range(max_level + 1), ratios, 'o-', label='measured')
    plt.axhline(8 / 5, linestyle='--', color='gray', label='8/5')
    plt.xlabel('level')
    plt.ylabel('area / initial triangle area')
    plt.title('Snowflake area converges while perimeter diverges')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("area.png", dpi=150)
    plt.show()


# ---------------------------------------------------------------------
# 4. Scaling benchmark
# ---------------------------------------------------------------------
def benchmark(max_level=12):
    levels, times = [], []
    for n in range(4, max_level + 1):
        start = time.time()
        _ = koch_curve(n, device)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t = time.time() - start
        levels.append(4 ** n)
        times.append(t)
        print(f"level={n:2d}  segments={4**n:>12,}  time={t:.4f}s")

    plt.figure(figsize=(7, 5))
    plt.loglog(levels, times, 'o-')
    plt.xlabel('number of segments')
    plt.ylabel('time (s)')
    plt.title(f'Scaling on {device.type}')
    plt.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig("benchmark.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    dimension_analysis()
    length_growth()
    snowflake_area()
    benchmark()