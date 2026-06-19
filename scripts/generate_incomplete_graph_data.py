from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path

from PIL import Image, ImageDraw


CANVAS_SIZE = (768, 768)
NODE_RADIUS = 18
PALETTE = {
    "background": (250, 249, 245),
    "edge": (30, 36, 44),
    "node_fill": (240, 244, 249),
    "node_outline": (35, 48, 68),
    "missing": (195, 57, 47),
    "grid": (230, 226, 218),
}


@dataclass
class SampleRecord:
    image: str
    num_nodes: int
    full_edges: list[list[int]]
    missing_edges: list[list[int]]
    missing_nodes: list[int]
    prompt: str
    target_summary: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic incomplete graph images.")
    parser.add_argument("--count", type=int, default=24, help="Number of images to generate.")
    parser.add_argument(
        "--output-dir",
        default=str(Path("synthetic_data") / "incomplete_graphs"),
        help="Directory to place generated images and metadata.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    return parser.parse_args()


def build_points(num_nodes: int, rng: random.Random) -> list[tuple[int, int]]:
    width, height = CANVAS_SIZE
    cx, cy = width // 2, height // 2
    base_radius = min(width, height) * 0.33
    points: list[tuple[int, int]] = []
    for i in range(num_nodes):
        angle = (2 * math.pi * i / num_nodes) + rng.uniform(-0.18, 0.18)
        radius = base_radius + rng.uniform(-90, 75)
        x = int(cx + radius * math.cos(angle))
        y = int(cy + radius * math.sin(angle))
        x = max(90, min(width - 90, x))
        y = max(90, min(height - 90, y))
        points.append((x, y))
    return points


def build_edges(num_nodes: int, rng: random.Random) -> list[tuple[int, int]]:
    edges = {(i, (i + 1) % num_nodes) for i in range(num_nodes)}
    extra_edges = rng.randint(num_nodes // 2, num_nodes)
    while len(edges) < num_nodes + extra_edges:
        a, b = sorted(rng.sample(range(num_nodes), 2))
        if abs(a - b) <= 1 or (a == 0 and b == num_nodes - 1):
            continue
        edges.add((a, b))
    return sorted(edges)


def choose_missing_items(
    num_nodes: int, edges: list[tuple[int, int]], rng: random.Random
) -> tuple[list[tuple[int, int]], list[int]]:
    missing_edge_count = max(1, min(len(edges) // 4, rng.randint(1, 3)))
    missing_edges = sorted(rng.sample(edges, missing_edge_count))
    removable_nodes = [idx for idx in range(num_nodes) if idx not in {0, num_nodes - 1}]
    missing_nodes = sorted(rng.sample(removable_nodes, rng.randint(0, min(2, len(removable_nodes)))))
    return missing_edges, missing_nodes


def draw_grid(draw: ImageDraw.ImageDraw) -> None:
    width, height = CANVAS_SIZE
    for x in range(64, width, 64):
        draw.line((x, 32, x, height - 32), fill=PALETTE["grid"], width=1)
    for y in range(64, height, 64):
        draw.line((32, y, width - 32, y), fill=PALETTE["grid"], width=1)


def draw_edge(
    draw: ImageDraw.ImageDraw,
    p1: tuple[int, int],
    p2: tuple[int, int],
    missing: bool,
) -> None:
    if not missing:
        draw.line((p1, p2), fill=PALETTE["edge"], width=5)
        return

    mx1 = int(p1[0] * 0.45 + p2[0] * 0.55)
    my1 = int(p1[1] * 0.45 + p2[1] * 0.55)
    mx2 = int(p1[0] * 0.55 + p2[0] * 0.45)
    my2 = int(p1[1] * 0.55 + p2[1] * 0.45)
    draw.line((p1, (mx1, my1)), fill=PALETTE["edge"], width=5)
    draw.line(((mx2, my2), p2), fill=PALETTE["edge"], width=5)
    draw.line(((mx1, my1), (mx2, my2)), fill=PALETTE["missing"], width=3)
    gap_box = (
        min(mx1, mx2) - 10,
        min(my1, my2) - 10,
        max(mx1, mx2) + 10,
        max(my1, my2) + 10,
    )
    draw.rectangle(gap_box, outline=PALETTE["missing"], width=2)


def draw_node(draw: ImageDraw.ImageDraw, idx: int, point: tuple[int, int], missing: bool) -> None:
    x, y = point
    box = (x - NODE_RADIUS, y - NODE_RADIUS, x + NODE_RADIUS, y + NODE_RADIUS)
    if missing:
        draw.ellipse(box, outline=PALETTE["missing"], width=4)
        draw.line((x - 12, y - 12, x + 12, y + 12), fill=PALETTE["missing"], width=3)
        draw.line((x - 12, y + 12, x + 12, y - 12), fill=PALETTE["missing"], width=3)
    else:
        draw.ellipse(box, fill=PALETTE["node_fill"], outline=PALETTE["node_outline"], width=4)
    draw.text((x + 20, y - 12), f"N{idx}", fill=PALETTE["node_outline"])


def make_summary(missing_edges: list[tuple[int, int]], missing_nodes: list[int]) -> str:
    pieces: list[str] = []
    if missing_edges:
        pieces.append(
            "missing edges: " + ", ".join(f"N{a}-N{b}" for a, b in missing_edges)
        )
    if missing_nodes:
        pieces.append("missing nodes: " + ", ".join(f"N{idx}" for idx in missing_nodes))
    if not pieces:
        pieces.append("no missing structure")
    return "; ".join(pieces)


def generate_sample(sample_id: int, output_dir: Path, rng: random.Random) -> SampleRecord:
    num_nodes = rng.randint(5, 9)
    points = build_points(num_nodes, rng)
    edges = build_edges(num_nodes, rng)
    missing_edges, missing_nodes = choose_missing_items(num_nodes, edges, rng)

    image = Image.new("RGB", CANVAS_SIZE, PALETTE["background"])
    draw = ImageDraw.Draw(image)
    draw_grid(draw)
    draw.rounded_rectangle((24, 24, 744, 744), radius=26, outline=(210, 205, 198), width=3)
    draw.text((40, 36), f"Incomplete Graph Sample {sample_id:03d}", fill=PALETTE["node_outline"])

    for edge in edges:
        draw_edge(draw, points[edge[0]], points[edge[1]], edge in missing_edges)

    for idx, point in enumerate(points):
        draw_node(draw, idx, point, idx in missing_nodes)

    prompt = "Identify the missing nodes and broken links in this incomplete graph."
    summary = make_summary(missing_edges, missing_nodes)

    image_name = f"graph_{sample_id:03d}.png"
    image.save(output_dir / image_name)
    return SampleRecord(
        image=image_name,
        num_nodes=num_nodes,
        full_edges=[[a, b] for a, b in edges],
        missing_edges=[[a, b] for a, b in missing_edges],
        missing_nodes=missing_nodes,
        prompt=prompt,
        target_summary=summary,
    )


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[SampleRecord] = []
    for sample_id in range(args.count):
        records.append(generate_sample(sample_id, output_dir, rng))

    metadata_path = output_dir / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(asdict(record), ensure_ascii=True) + "\n")

    print(f"Generated {len(records)} samples in {output_dir}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
