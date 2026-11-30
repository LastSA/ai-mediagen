
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

BASE = Path(__file__).resolve().parent.parent
INPUT = BASE / "prompts" / "P001_spec.json"
OUTPUT = BASE / "outputs" / "P001_reference.svg"


def project(position):
    x, y, z = position
    angle = math.radians(30)

    screen_x = (x - y) * math.cos(angle)
    screen_y = (x + y) * math.sin(angle) - z

    return screen_x, screen_y


def main():
    spec = json.loads(INPUT.read_text(encoding="utf-8"))

    nodes = {
        node["id"]: project(node["position"])
        for node in spec["nodes"]
    }

    # Fit the projected geometry inside a 900 x 600 canvas
    width, height = 900, 600
    margin = 100

    xs = [point[0] for point in nodes.values()]
    ys = [point[1] for point in nodes.values()]

    min_x, min_y = min(xs), min(ys)
    range_x = max(xs) - min_x
    range_y = max(ys) - min_y

    scale = min(
        (width - 2 * margin) / max(range_x, 1),
        (height - 2 * margin) / max(range_y, 1),
    )

    def canvas_point(node_id):
        x, y = nodes[node_id]
        return (
            margin + (x - min_x) * scale,
            margin + (y - min_y) * scale,
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    for segment in spec["segments"]:
        x1, y1 = canvas_point(segment["from"])
        x2, y2 = canvas_point(segment["to"])

        parts.append(
            f'<line data-segment-id="{escape(segment["id"])}" '
            f'x1="{x1}" y1="{y1}" '
            f'x2="{x2}" y2="{y2}" '
            'stroke="black" stroke-width="5" '
            'stroke-linecap="round"/>'
        )

    for node_id in nodes:
        x, y = canvas_point(node_id)

        parts.append(
            f'<circle cx="{x}" cy="{y}" r="6" fill="#287ab6"/>'
        )
        parts.append(
            f'<text x="{x + 12}" y="{y - 12}" '
            f'font-size="18" fill="black">{escape(node_id)}</text>'
        )

    parts.append("</svg>")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(parts), encoding="utf-8")

    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
