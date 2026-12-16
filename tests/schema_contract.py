"""Standard-library checks for the keywords used in output contract tests."""

from datetime import date
from unittest import TestCase

_TYPES = {
    "array": (list,), "boolean": (bool,), "integer": (int,), "null": (type(None),),
    "number": (int, float), "object": (dict,), "string": (str,),
}


def assert_matches_schema(
    test: TestCase, value: object, schema: dict, root: dict | None = None
) -> None:
    """Check the supported JSON Schema keywords for a serialized output."""
    if root is None:
        root = schema

    def check(item: object, part: dict) -> None:
        assert_matches_schema(test, item, part, root)

    if "$ref" in schema:
        name = schema["$ref"].split("/")[-1]
        check(value, root["$defs"][name])
    if "const" in schema:
        test.assertEqual(value, schema["const"])
    if "enum" in schema:
        test.assertIn(value, schema["enum"])
    if "type" in schema:
        kinds = schema["type"]
        if isinstance(kinds, str):
            kinds = [kinds]
        test.assertTrue(any(type(value) in _TYPES[kind] for kind in kinds), value)
    if isinstance(value, dict):
        test.assertLessEqual(set(schema.get("required", [])), value.keys())
        properties = schema.get("properties", {})
        for name, item in value.items():
            item_schema = properties.get(name, schema.get("additionalProperties", {}))
            test.assertIsNot(item_schema, False, name)
            check(item, item_schema)
    if isinstance(value, list):
        test.assertGreaterEqual(len(value), schema.get("minItems", 0))
        test.assertLessEqual(len(value), schema.get("maxItems", len(value)))
        if schema.get("uniqueItems"):
            for index, item in enumerate(value):
                test.assertNotIn(item, value[:index])
        prefix = schema.get("prefixItems", [])
        for item, item_schema in zip(value, prefix):
            check(item, item_schema)
        for item in value[len(prefix):]:
            check(item, schema.get("items", {}))
    if type(value) in (int, float):
        if "minimum" in schema:
            test.assertGreaterEqual(value, schema["minimum"])
        if "exclusiveMinimum" in schema:
            test.assertGreater(value, schema["exclusiveMinimum"])
        if "maximum" in schema:
            test.assertLessEqual(value, schema["maximum"])
    if isinstance(value, str):
        test.assertGreaterEqual(len(value), schema.get("minLength", 0))
        if "pattern" in schema:
            test.assertRegex(value, schema["pattern"])
        if schema.get("format") == "date":
            try:
                parsed = date.fromisoformat(value)
            except ValueError:
                test.fail(f"Invalid ISO date: {value}")
            test.assertEqual(value, parsed.isoformat())
    for part in schema.get("allOf", []):
        check(value, part)
    if "if" in schema:
        try:
            check(value, schema["if"])
        except AssertionError:
            check(value, schema.get("else", {}))
        else:
            check(value, schema.get("then", {}))
