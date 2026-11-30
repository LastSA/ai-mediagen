
import json
import math
import sys
from pathlib import Path


def validate_spec(path):
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)

    nodes = {node["id"]: node["position"] for node in spec["nodes"]}
    errors = []

    # 1. Check segment endpoints and lengths
    for segment in spec["segments"]:
        start_id = segment["from"]
        end_id = segment["to"]

        if start_id not in nodes or end_id not in nodes:
            errors.append(f"{segment['id']}: references a missing node")
            continue

        start = nodes[start_id]
        end = nodes[end_id]

        length = math.dist(start, end)

        if length == 0:
            errors.append(f"{segment['id']}: zero-length segment")

    # 2. Check that each elbow connects two segments at 90 degrees
    for fitting in spec["fittings"]:
        if fitting["type"] != "90_degree_elbow":
            continue

        node_id = fitting["node"]
        if node_id not in nodes:
            errors.append(f"{fitting['id']}: references a missing node")
            continue

        connected = [
            segment for segment in spec["segments"]
            if node_id in (segment["from"], segment["to"])
        ]

        if len(connected) != 2:
            errors.append(
                f"{fitting['id']}: elbow must connect exactly two segments"
            )
            continue

        vectors = []
        for segment in connected:
            other_id = (
                segment["to"]
                if segment["from"] == node_id
                else segment["from"]
            )

            if other_id not in nodes:
                errors.append(f"{fitting['id']}: missing neighboring node")
                break

            vectors.append([
                nodes[other_id][i] - nodes[node_id][i]
                for i in range(3)
            ])

        if len(vectors) != 2:
            continue

        dot_product = sum(a * b for a, b in zip(*vectors))
        magnitude_product = math.prod(
            math.sqrt(sum(x * x for x in vector))
            for vector in vectors
        )

        if magnitude_product == 0:
            errors.append(f"{fitting['id']}: invalid zero-length connection")
            continue

        cosine = max(-1.0, min(1.0, dot_product / magnitude_product))
        angle = math.degrees(math.acos(cosine))

        if not math.isclose(angle, 90, abs_tol=0.01):
            errors.append(
                f"{fitting['id']}: expected 90 degrees, found {angle:.2f}"
            )

    return errors


if __name__ == "__main__":
    spec_path = Path(sys.argv[1])
    errors = validate_spec(spec_path)

    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print(f" - {error}")
        sys.exit(1)

    print("VALIDATION PASSED")
