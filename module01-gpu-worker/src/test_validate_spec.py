
import copy
import json
import tempfile
import unittest
from pathlib import Path

from validate_spec import validate_spec


BASE_DIR = Path(__file__).resolve().parent.parent
SPEC_FILE = BASE_DIR / "prompts" / "P001_spec.json"


class TestPipingValidation(unittest.TestCase):

    def test_valid_elbow(self):
        errors = validate_spec(SPEC_FILE)
        self.assertEqual(errors, [])

    def test_invalid_elbow(self):
        with SPEC_FILE.open(encoding="utf-8") as file:
            spec = copy.deepcopy(json.load(file))

        # Deliberately change the angle from 90° to 135°
        for node in spec["nodes"]:
            if node["id"] == "N3":
                node["position"] = [1500, 0, 500]

        with tempfile.TemporaryDirectory() as directory:
            invalid_file = Path(directory) / "invalid.json"
            invalid_file.write_text(json.dumps(spec), encoding="utf-8")

            errors = validate_spec(invalid_file)

        self.assertTrue(
            any("135.00" in error for error in errors),
            f"Expected a 135-degree elbow error, got: {errors}"
        )


if __name__ == "__main__":
    unittest.main()
