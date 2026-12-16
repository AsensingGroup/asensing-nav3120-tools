"""Contract tests between the analysis report and its JSON schema."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fae.analyze import analyze_gga
from fae.nmea import GgaEpoch, GgaParseResult, checksum
from tests.schema_contract import assert_matches_schema

SCHEMA_PATH = ROOT / "docs" / "schemas" / "analyze-output.schema.json"
FIXTURES = ROOT / "tests" / "fixtures"

STATUS_VALUES = {"ok", "all_epochs_rejected", "no_gga_found"}
INTERVAL_SOURCES = {"explicit", "inferred", "unavailable"}
SCHEMA_DIR = ROOT / "docs" / "schemas"
SCHEMA_NAMES = (
    "accuracy", "analyze", "compare", "diagnose", "ephemeris", "eval", "export", "plot",
    "probe", "report", "rtcm", "signal", "split-rtcm",
)


def load_schema() -> dict:
    """Return the report schema."""
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


class SchemaFilesTest(unittest.TestCase):
    """Every published schema is well formed and free of removed formats."""

    def load(self, name: str) -> dict:
        path = SCHEMA_DIR / f"{name}-output.schema.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_schema_set_is_exactly_the_kept_schemas(self) -> None:
        found = sorted(path.name for path in SCHEMA_DIR.glob("*.schema.json"))
        self.assertEqual(found, sorted(f"{name}-output.schema.json" for name in SCHEMA_NAMES))

    def test_schemas_declare_identity_and_closed_objects(self) -> None:
        for name in SCHEMA_NAMES:
            with self.subTest(schema=name):
                schema = self.load(name)
                self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
                self.assertTrue(schema["$id"].endswith(f"/docs/schemas/{name}-output.schema.json"))
                self.assertEqual(schema["type"], "object")
                self.assertTrue(schema["title"])
                if name == "eval":
                    self.assertEqual(schema["$defs"]["version"], {"const": "1.0"})
                    for part in ("device", "comparison"):
                        self.assertIs(schema["$defs"][part]["additionalProperties"], False)
                    continue
                self.assertIs(schema["additionalProperties"], False)
                self.assertLessEqual(set(schema["required"]), set(schema["properties"]))
                self.assertIn("schema_version", schema["required"])

    def test_schemas_declare_nav3120_repository_id(self) -> None:
        for name in SCHEMA_NAMES:
            with self.subTest(schema=name):
                schema = self.load(name)
                self.assertEqual(
                    schema["$id"],
                    f"https://github.com/AsensingGroup/asensing-nav3120-tools/docs/schemas/{name}-output.schema.json",
                )

    def test_enumerations_match_supported_values(self) -> None:
        accuracy = self.load("accuracy")["properties"]
        self.assertEqual(accuracy["mode"]["enum"], ["rtk", "ppp", "ort", None])
        self.assertEqual(accuracy["input_format"]["enum"], ["auto", "nmea", "rtcm_4074"])
        diagnose = self.load("diagnose")
        self.assertEqual(diagnose["$defs"]["origin"]["enum"], ["field_log"])
        self.assertEqual(list(diagnose["properties"]["rule_summary"]["properties"]), ["D01", "D02", "S01", "E01", "Q01"])
        probe = self.load("probe")["properties"]
        self.assertEqual(probe["positioning_sources"]["items"]["enum"], ["nmea_gga", "rtcm_4074_receiver"])
        self.assertEqual(probe["detected_formats"]["items"]["enum"], ["rtcm3", "rinex", "nmea"])

    def test_split_rtcm_schema_has_only_base_and_rover(self) -> None:
        schema = self.load("split-rtcm")
        self.assertEqual(schema["properties"]["mode_requested"]["enum"], ["auto", "msm4"])
        self.assertEqual(schema["properties"]["mode_detected"]["enum"], ["msm4"])
        outputs = schema["properties"]["outputs"]
        self.assertEqual(outputs["required"], ["base", "rover"])
        self.assertEqual(sorted(outputs["properties"]), ["base", "rover"])
        self.assertNotIn("malformed_wrappers", schema["properties"])

    def test_analyze_output_satisfies_full_schema(self) -> None:
        for name in ("gga_basic.nmea", "gga_gap.nmea", "gga_rejected.nmea"):
            with self.subTest(fixture=name):
                assert_matches_schema(self, analyze_gga(FIXTURES / name), self.load("analyze"))


class SchemaContractTest(unittest.TestCase):
    """The report must satisfy the published schema without extra fields."""

    def setUp(self) -> None:
        self.schema = load_schema()

    def assert_matches_object_schema(self, payload: dict, schema: dict) -> None:
        """Check required and additionalProperties for one object level."""
        properties = schema["properties"]
        for name in schema.get("required", []):
            self.assertIn(name, payload, f"missing required field: {name}")
        if schema.get("additionalProperties") is False:
            self.assertEqual(
                sorted(payload),
                sorted(properties),
                "report fields and schema properties differ",
            )

    def test_basic_report_matches_schema(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea")
        self.assert_matches_object_schema(report, self.schema)
        for section in ("input", "coverage", "quality", "sampling"):
            self.assert_matches_object_schema(
                report[section], self.schema["properties"][section]
            )

    def test_metrics_match_schema_with_present_and_missing_values(self) -> None:
        schema = self.schema["properties"]["metrics"]
        path = FIXTURES / "gga_basic.nmea"
        parsed = GgaParseResult(
            gga_sentences=1, epochs=[GgaEpoch(1.0, 4, 18, 0.8, -1.0)]
        )
        with patch("fae.analyze.parse_gga_file", return_value=parsed):
            populated = analyze_gga(path)["metrics"]

        json_types = {"integer": (int,), "number": (int, float), "null": (type(None),)}
        self.assertIn("metrics", self.schema["required"])
        for metrics in (populated, analyze_gga(path)["metrics"]):
            self.assert_matches_object_schema(metrics, schema)
            self.assertCountEqual(schema["required"], metrics)
            for name, summary in metrics.items():
                summary_schema = schema["properties"][name]
                self.assert_matches_object_schema(summary, summary_schema)
                self.assertCountEqual(summary_schema["required"], summary)
                for field, value in summary.items():
                    field_schema = summary_schema["properties"][field]
                    types = field_schema["type"]
                    if isinstance(types, str):
                        types = [types]
                    with self.subTest(metric=name, field=field, value=value):
                        self.assertTrue(any(type(value) in json_types[kind] for kind in types))
                        if "minimum" in field_schema:
                            self.assertGreaterEqual(value, field_schema["minimum"])

    def test_gap_items_match_schema(self) -> None:
        report = analyze_gga(FIXTURES / "gga_gap.nmea")
        item_schema = self.schema["properties"]["gaps"]["items"]
        self.assertTrue(report["gaps"])
        for gap in report["gaps"]:
            self.assert_matches_object_schema(gap, item_schema)

    def test_status_and_source_values(self) -> None:
        for name in ("gga_basic.nmea", "gga_rejected.nmea"):
            report = analyze_gga(FIXTURES / name)
            self.assertIn(report["status"], STATUS_VALUES)
            self.assertIn(report["sampling"]["interval_source"], INTERVAL_SOURCES)

    def test_documented_enums_exist_in_schema(self) -> None:
        self.assertEqual(
            set(self.schema["properties"]["status"]["enum"]), STATUS_VALUES
        )
        self.assertEqual(
            set(self.schema["properties"]["sampling"]["properties"]["interval_source"]["enum"]),
            INTERVAL_SOURCES,
        )

    def test_quality_counts_cover_documented_codes(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea")
        counts = report["quality"]["quality_counts"]
        self.assertEqual(sorted(counts, key=int), [str(code) for code in range(9)])

    def test_agstd_section_matches_schema_with_and_without_sentences(self) -> None:
        schema = self.schema["properties"]["agstd"]
        self.assertIn("agstd", self.schema["required"])
        self.assertEqual(schema["type"], ["object", "null"])
        self.assertIsNone(analyze_gga(FIXTURES / "gga_basic.nmea")["agstd"])

        payload = "AGSTD,105622.00,1,1,2,1.5,0,0,0,0,0.4,1.0" + ",0" * 12
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.nmea"
            path.write_text(f"${payload}*{checksum(payload)}\n", encoding="utf-8")
            agstd = analyze_gga(path)["agstd"]
        self.assert_matches_object_schema(agstd, schema)
        self.assertCountEqual(schema["required"], agstd)
        for name in ("hor_std_m", "alt_std_m", "vel_3d_std_mps", "track_angle_std_deg"):
            self.assert_matches_object_schema(agstd[name], schema["properties"][name])
            self.assertCountEqual(schema["properties"][name]["required"], agstd[name])
        self.assertTrue(set(schema["properties"]["std_ind_counts"]["required"]) <= set(agstd["std_ind_counts"]))

    def test_limitations_are_strings(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea")
        self.assertTrue(report["limitations"])
        for item in report["limitations"]:
            self.assertIsInstance(item, str)


if __name__ == "__main__":
    unittest.main()
