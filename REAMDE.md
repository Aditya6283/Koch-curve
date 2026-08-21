cat > README.md <<'EOF'
# The Koch Curve

COMP3710 Pattern Recognition — Lab 1, Part 3
Fractal from *Fractals for the Classroom, Part One*, Section 3.6.

## Construction

Each subdivision replaces every segment with four segments of one third the
length, the middle third displaced into an equilateral bump (a 60 degree
rotation of the third-vector).

    segments:  4^n
    length:    (4/3)^n  ->  infinity
    dimension: log(4)/log(3) ~= 1.2619

The curve is continuous everywhere and differentiable nowhere.

## Parallelism

All segments at a given level are subdivided simultaneously:

- `points[:-1]` / `points[1:]` pair every vertex with its successor,
  forming all segments without a loop
- the third-vector, rotation, and three interior points are computed for
  every segment in single tensor operations
- `torch.stack(...).reshape(-1, 2)` performs the interleaving of four new
  vertices per segment as a shape operation rather than index arithmetic

The only Python loop runs over levels, which is inherently sequential since
level n+1 depends on level n. At level 10 this subdivides over one million
segments in a single pass.

## Results

- Box-counting dimension measured against theoretical log(4)/log(3)
- Length growth verified against (4/3)^n
- Snowflake area converges to 8/5 of the initial triangle while its
  perimeter diverges — finite area, infinite boundary
- Scaling benchmark across segment counts

## Files

- `koch.py`        — curve and snowflake construction
- `analysis.py`    — dimension, length, area, benchmark
- `AI_prompts.md`  — AI usage log (required by the lab sheet)

## Running

    python koch.py
    python analysis.py
EOF