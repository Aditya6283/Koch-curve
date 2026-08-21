"""
The Koch Curve
Fractals for the Classroom, Part One, Section 3.6

Each subdivision replaces every segment with four segments of one third the
length, the middle third displaced into an equilateral bump. All segments at
a given level are subdivided simultaneously as tensor operations; the only
Python loop runs over levels, which is inherently sequential.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

COS60 = 0.5
SIN60 = 0.8660254037844386   # sqrt(3)/2


def koch_step(points):
    """One subdivision: N+1 vertices (N segments) -> 4N+1 vertices.

    Every segment is processed in parallel. No loop over segments.
    """
    p0 = points[:-1]                  # segment starts, shape (N, 2)
    p1 = points[1:]                   # segment ends,   shape (N, 2)
    d = (p1 - p0) / 3.0               # one third of each segment vector

    a = p0                            # start
    b = p0 + d                        # one third along
    c = p0 + 2.0 * d                  # two thirds along

    # Rotate d by +60 degrees to place the peak of the bump
    rot = torch.stack([
        d[:, 0] * COS60 - d[:, 1] * SIN60,
        d[:, 0] * SIN60 + d[:, 1] * COS60,
    ], dim=1)
    peak = b + rot

    # Interleave a, b, peak, c for every segment, then append the final point
    out = torch.stack([a, b, peak, c], dim=1).reshape(-1, 2)
    return torch.cat([out, points[-1:]], dim=0)


def koch_curve(levels, device):
    """Generate the Koch curve on the unit interval."""
    points = torch.tensor([[0.0, 0.0], [1.0, 0.0]],
                          dtype=torch.float32, device=device)
    for _ in range(levels):
        points = koch_step(points)
    return points


def koch_snowflake(levels, device):
    """Three Koch curves on the sides of an equilateral triangle."""
    triangle = torch.tensor([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.5, -SIN60],
        [0.0, 0.0],
    ], dtype=torch.float32, device=device)

    points = triangle
    for _ in range(levels):
        points = koch_step(points)
    return points


if __name__ == "__main__":
    LEVELS = 6

    print(f"Device: {device}")

    start = time.time()
    curve = koch_curve(LEVELS, device)
    flake = koch_snowflake(LEVELS, device)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    print(f"Level {LEVELS}: {len(curve)-1:,} segments in {time.time()-start:.4f}s")
    print(f"Total length: {(4/3)**LEVELS:.4f} (theoretical)")

    fig, axes = plt.subplots(2, 1, figsize=(10, 10))

    c = curve.cpu().numpy()
    axes[0].plot(c[:, 0], c[:, 1], linewidth=0.6, color='#1D4ED8')
    axes[0].set_aspect('equal')
    axes[0].axis('off')
    axes[0].set_title(f'Koch curve, level {LEVELS}')

    f = flake.cpu().numpy()
    axes[1].plot(f[:, 0], f[:, 1], linewidth=0.6, color='#1D4ED8')
    axes[1].set_aspect('equal')
    axes[1].axis('off')
    axes[1].set_title(f'Koch snowflake, level {LEVELS}')

    plt.tight_layout()
    plt.savefig("koch.png", dpi=150, bbox_inches='tight')
    plt.show()