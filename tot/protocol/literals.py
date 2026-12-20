from __future__ import annotations

import json
import math
import re
import struct
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

LITERAL_CONTRACT_VERSION = "literal_contract_v2"

_NUMERIC_LITERAL_RE = re.compile(
    r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)"
    r"(?:[eE][-+]?\d+)?%?"
)

_MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sept": 9,
    "sep": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
_MONTH_NAME = "|".join(sorted(_MONTHS, key=lambda name: (-len(name), name)))
_ISO_DATE_RE = re.compile(
    r"(?<![\w+-])(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b"
)
_MONTH_D_Y_RE = re.compile(
    rf"\b(?P<mon>{_MONTH_NAME})\.?\s+(?:the\s+)?"
    r"(?P<d>\d{1,2})(?:st|nd|rd|th)?(?:\s*,\s*|\s+(?:of\s+)?)(?P<y>\d{4})\b",
    re.I,
)
_D_MONTH_Y_RE = re.compile(
    r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?"
    rf"(?P<mon>{_MONTH_NAME})\.?(?:\s*,\s*|\s+)"
    r"(?P<y>\d{4})\b",
    re.I,
)
_NUMERIC_DATE_RE = re.compile(
    r"(?<![\w/+.-])(?P<a>\d{1,2})(?P<first_sep>[/-])(?P<b>\d{1,2})"
    r"(?P<second_sep>[/-])(?P<y>\d{4})(?![\w/-])"
)
_MONTH_YEAR_PATTERNS = (
    re.compile(r"(?<![\w/+.-])(?P<y>\d{4})-(?P<m>\d{1,2})(?![\w/-])"),
    re.compile(r"(?<![\w/+.-])(?P<m>\d{1,2})[/-](?P<y>\d{4})(?![\w/-])"),
    re.compile(rf"\b(?P<mon>{_MONTH_NAME})\.?(?:\s*,\s*|\s+(?:of\s+)?)(?P<y>\d{{4}})\b", re.I),
)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_CURRENT_INTENT_RE = re.compile(
    r"\b(?:current|currently|present|presently|now|today)\b",
    re.I,
)
_CURRENT_SINCE_INTENT_RE = re.compile(
    r"\b(?:has|have)\s+been\b[^?]*\bsince\b",
    re.I,
)
_CURRENT_MEMBERSHIP_INTENT_RE = re.compile(
    r"(?:"
    r"\b(?:is|are)\b[^?]*\bon\s+(?:the\s+)?[^?]*\b(?:team|roster)\b"
    r"|\bwho\s+(?:is|are)\b[^?]*\bon\b"
    r")",
    re.I,
)
_CURRENT_RESIDENCE_INTENT_RE = re.compile(
    r"(?:"
    r"\bwhere\b[^?]*\b(?:does|do)\b(?:(?!\b(?:not|never|to)\b)[^?])+\b(?:live|reside)\b"
    r"|\b(?:what|which)\b[^?]*\b(?:city|place|location|country|state)\b[^?]*"
    r"\b(?:does|do)\b(?:(?!\b(?:not|never|to)\b)[^?])+\b(?:live|reside)\b"
    r"|\b(?:city|place|location)\s+of\s+residence\b"
    r"|\bwhere\b[^?]*\b(?:lives|resides)\b"
    r"|\b(?:lives|resides)\s+where\b"
    r"|\bwhere\b(?:(?!\b(?:did|was|were|will|would|could|should|not|never|to)\b)[^?])+\blive\b"
    r"|\b(?:is|are)\s+(?:also\s+)?(?:the\s+)?residence\s+of\b"
    r"|\bwhere\b[^?]*\b(?:does|do)\b(?:(?!\b(?:not|never|to)\b)[^?])+"
    r"\bmake\s+(?:their|his|her|its)\s+home\b"
    r"|\bhome\s+of\b"
    r"|\b(?:is|are)\s+home\s+to\b"
    r")",
    re.I,
)
_CURRENT_TEAM_INTENT_RE = re.compile(
    r"(?:"
    r"\bwho\s+does\b[^?]*\bplay\s+(?:for|4)\b"
    r"|\bwhat\s+team\s+is\b[^?]*\bon\b"
    r"|\b(?:team|club)\b(?:(?!\b(?:not|never)\b)[^?])+\bplays\s+(?:for|on|4)\b"
    r"|\b(?:has|includes)\s+(?:(?!\b(?:not|never)\b)[^?])+"
    r"\bon\s+(?:its|their|the|it's)\s+roster\b"
    # A positive present-tense membership, not "does not play" or
    # "does ... want to play". Historical dates are handled by the caller.
    r"|\b(?:what|which)\s+(?:(?:sports|football)\s+)?(?:team|club)\s+(?:does|do)\s+"
    r"(?:(?!\b(?:not|never|to)\b)[^?])+\bplay\s+(?:for|on|4)\b"
    r")",
    re.I,
)
_CURRENT_RELATIONSHIP_INTENT_RE = re.compile(
    r"\bwho\s+is\b[^?]*\bmarried\s+to\b",
    re.I,
)
_CURRENT_OFFICE_INTENT_RE = re.compile(
    r"(?:"
    r"\bwho\s+(?:is|are)\s+(?:the\s+)?(?:new\s+)?"
    r"(?:president|governor|king|queen|judge|judges|justice|justices|senator|senators)\b"
    r"|\bwhat\s+is\s+(?:the\s+)?(?:new\s+)?(?:president|governor|king|queen)(?:'s)?\b"
    r")",
    re.I,
)
_CURRENT_ROLE_INTENT_RE = re.compile(
    r"(?:\bwho\s+(?:is|are)\s+(?:the\s+)?[^?]*\b"
    r"(?:kicker|coach|manager|captain|player|member|leader|owner)\b"
    r"|\b(?:is|are)\s+(?:an?\s+)?members?\s+of\b)",
    re.I,
)
_PUBLIC_ENTITY_ID_RE = re.compile(
    r"^(?:(?:ns:)?(?:m|g)\.[A-Za-z0-9_.$-]+|(?:wd:|kqa:)?Q\d+)$",
    re.I,
)
_QUANTITY_RE = re.compile(
    r"^\s*(?P<amount>[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+))"
    r"\s*(?P<unit>.*?)\s*$",
    re.I,
)
_URL_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?:https?://|www\.)?[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?"
    r"\.[A-Za-z]{2,}(?::\d+)?(?:/[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]*)?",
    re.I,
)

@dataclass(frozen=True)
class UnitSpec:
    canonical: str
    dimension: str
    scale: Decimal = Decimal("1")
    offset: Decimal = Decimal("0")
    aliases: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TemporalValue:
    lexical: str
    datatype: str = ""
    precision: str = ""
    timezone: str = ""
    source: str = ""


@dataclass(frozen=True)
class CanonicalLiteral:
    kind: str
    public: Any
    execution: Any
    datatype: str = ""
    unit: str = ""
    source: str = ""


def _unit(
    canonical: str,
    dimension: str,
    scale: str = "1",
    offset: str = "0",
    *aliases: str,
) -> UnitSpec:
    return UnitSpec(
        canonical=canonical,
        dimension=dimension,
        scale=Decimal(scale),
        offset=Decimal(offset),
        aliases=tuple(dict.fromkeys((canonical, *aliases))),
    )


# Sole unit ontology for public grounding and backend execution.
_UNIT_SPECS = (
    _unit("1", "dimensionless"),
    _unit("millimetre", "length_m", "0.001", "0", "millimeter", "millimeters", "millimetres"),
    _unit("centimetre", "length_m", "0.01", "0", "centimeter", "centimeters", "centimetres"),
    _unit("metre", "length_m", "1", "0", "meter", "meters", "metres"),
    _unit("kilometre", "length_m", "1000", "0", "kilometer", "kilometers", "kilometres"),
    _unit("inch", "length_m", "0.0254", "0", "inches"),
    _unit("foot", "length_m", "0.3048", "0", "feet"),
    _unit("mile", "length_m", "1609.344", "0", "miles"),
    _unit("picometre", "length_m", "1e-12", "0", "picometer", "picometers", "picometres"),
    _unit("astronomical unit", "length_m", "149597870700", "0", "astronomical units"),
    _unit("solar radius", "length_m", "695700000", "0", "solar radii"),
    _unit("square foot", "area_m2", "0.09290304", "0", "square feet"),
    _unit("square metre", "area_m2", "1", "0", "square meter", "square meters", "square metres"),
    _unit("hectare", "area_m2", "10000", "0", "hectares"),
    _unit("acre", "area_m2", "4046.8564224", "0", "acres"),
    _unit("square kilometre", "area_m2", "1000000", "0", "square kilometer", "square kilometers", "square kilometres"),
    _unit("square mile", "area_m2", "2589988.110336", "0", "square miles"),
    _unit("square versta", "area_m2", "1138062.24", "0", "square verstas"),
    _unit("second", "duration_s", "1", "0", "seconds"),
    _unit("minute", "duration_s", "60", "0", "minutes"),
    _unit("hour", "duration_s", "3600", "0", "hours"),
    _unit("day", "duration_s", "86400", "0", "days"),
    _unit("week", "duration_s", "604800", "0", "weeks"),
    _unit("annum", "duration_s", "31557600", "0", "year", "years", "years old"),
    _unit("atomic mass unit", "mass_kg", "1.66053906660e-27", "0", "atomic mass units"),
    _unit("pound", "mass_kg", "0.45359237", "0", "pounds", "lb", "lbs"),
    _unit("kilogram", "mass_kg", "1", "0", "kilograms", "kg"),
    _unit("tonne", "mass_kg", "1000", "0", "tonnes"),
    _unit("yottagram", "mass_kg", "1e21", "0", "yottagrams"),
    _unit("solar mass", "mass_kg", "1.98847e30", "0", "solar masses"),
    _unit("gram per mole", "molar_mass_kg_per_mol", "0.001", "0", "grams per mole"),
    _unit("degree celsius", "temperature_k", "1", "273.15", "degrees celsius", "celsius"),
    _unit("degree fahrenheit", "temperature_k", "0.5555555555555555555555555556", "255.3722222222222222222222222", "degrees fahrenheit", "fahrenheit"),
    _unit("kelvin", "temperature_k", "1", "0", "kelvins"),
    _unit("cubic metre", "volume_m3", "1", "0", "cubic meter", "cubic meters", "cubic metres"),
    _unit("cubic hectometre", "volume_m3", "1e6", "0", "cubic hectometer", "cubic hectometers", "cubic hectometres"),
    _unit("cubic kilometre", "volume_m3", "1e9", "0", "cubic kilometer", "cubic kilometers", "cubic kilometres"),
    _unit("litre", "volume_m3", "0.001", "0", "liter", "liters", "litres"),
    _unit("millimeter of mercury", "pressure_pa", "133.322387415", "0", "millimetre of mercury", "millimeters of mercury"),
    _unit("hectopascal", "pressure_pa", "100", "0", "hectopascals"),
    _unit("gram per cubic centimetre", "density_kg_per_m3", "1000", "0", "gram per cubic centimeter", "grams per cubic centimetre"),
    _unit("kilogram per cubic metre", "density_kg_per_m3", "1", "0", "kilogram per cubic meter", "kilograms per cubic metre"),
    _unit("electronvolt", "molar_energy_kj_per_mol", "96.4853321233", "0", "electronvolts"),
    _unit("kilojoule per mole", "molar_energy_kj_per_mol", "1", "0", "kilojoules per mole"),
    _unit("gram per 100 gram of solvent", "mass_fraction_g_per_kg", "10", "0", "grams per 100 grams of solvent"),
    _unit("gram per kilogram", "mass_fraction_g_per_kg", "1", "0", "grams per kilogram"),
    _unit("cubic metre per ton", "specific_volume_l_per_kg", "1", "0", "cubic meter per ton"),
    _unit("litre per kilogram", "specific_volume_l_per_kg", "1", "0", "liter per kilogram", "litres per kilogram", "liters per kilogram"),
    _unit("united states dollar", "currency_usd", "1", "0", "united states dollars", "us dollar", "us dollars", "usd", "$"),
    _unit("percent", "dimensionless", "0.01", "0", "percentage", "percentages", "%"),
)
_UNIT_BY_ALIAS = {
    re.sub(r"\s+", " ", alias.strip().casefold()): spec
    for spec in _UNIT_SPECS
    for alias in spec.aliases
}
_UNIT_ALIASES = {
    spec.canonical: frozenset(
        re.sub(r"\s+", " ", alias.strip().casefold()) for alias in spec.aliases
    )
    for spec in _UNIT_SPECS
}


@dataclass(frozen=True)
class PublicValueProjection:
    """Exact public rendering and authority emitted for one backend value.

    A backend may supply a label resolver while constructing an observation,
    but the resulting evidence contains only values that are rendered in that
    observation. Consumers never invoke the resolver themselves.
    """

    display_values: Tuple[str, ...] = ()
    evidence_atoms: Tuple[str, ...] = ()
    entity_labels: Optional[Mapping[str, str]] = None
    units: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.entity_labels is None:
            object.__setattr__(self, "entity_labels", {})


def normalize_quantity_unit(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip().casefold())
    spec = _UNIT_BY_ALIAS.get(text)
    return spec.canonical if spec is not None else text


def units_equivalent(left: Any, right: Any) -> bool:
    left_unit = normalize_quantity_unit(left)
    right_unit = normalize_quantity_unit(right)
    return bool(left_unit and left_unit == right_unit)


def _public_unit_aliases(value: Any) -> frozenset[str]:
    """Return deterministic lexical aliases for one public unit name.

    Known measurement units come from ``_UNIT_SPECS``. KQA Pro also uses
    ordinary count nouns as units (for example ``daughter``). Those do not
    have a physical conversion, but singular/plural spelling remains a safe
    public equivalence when the numeric amount is unchanged.
    """

    expected = normalize_quantity_unit(value)
    if not expected:
        return frozenset()
    known = _UNIT_ALIASES.get(expected)
    if known is not None:
        return frozenset(known)
    if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+)*", expected):
        return frozenset({expected})
    words = expected.split(" ")
    tail = words[-1]
    if re.search(r"[^aeiou]y$", tail):
        plural = tail[:-1] + "ies"
    elif re.search(r"(?:s|x|z|ch|sh)$", tail):
        plural = tail + "es"
    else:
        plural = tail + "s"
    return frozenset({expected, " ".join((*words[:-1], plural))})


def unit_literal_in_text(value: Any, text: Any) -> bool:
    expected = normalize_quantity_unit(value)
    if not expected:
        return False
    normalized_text = re.sub(r"\s+", " ", str(text or "").casefold())
    aliases = _public_unit_aliases(expected)
    return any(
        re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized_text)
        for alias in aliases
    )


def surface_literal_in_text(value: Any, text: Any) -> bool:
    """Match a public noun phrase with deterministic singular/plural aliases."""

    expected = re.sub(r"\s+", " ", str(value or "").strip().casefold())
    if not expected:
        return False
    normalized_text = re.sub(r"\s+", " ", str(text or "").casefold())
    aliases = _public_unit_aliases(expected)
    return any(
        re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized_text)
        for alias in aliases
    )


def is_literal_datatype(value: Any) -> bool:
    """Return whether a public schema range denotes an RDF literal value.

    A domain namespace is not a datatype declaration: Freebase's
    measurement_unit domain also contains entity/CVT classes whose numeric
    and date properties have their own primitive ranges.
    """

    return public_datatype_family(value) in {"numeric", "temporal", "text", "boolean", "quantity"}


def is_catalog_field_datatype(value: Any) -> bool:
    """Return whether a datatype belongs in the legacy field navigation tree.

    ``type.enumeration`` is lexical at execution time, but the established
    relation-surface protocol exposes enumeration properties with ordinary
    relations.  Keeping that presentation classification stable prevents a
    scalar execution fix from renumbering unrelated catalog pages.
    """

    normalized = str(value or "").strip().casefold()
    for prefix in ("fb:", "ns:", "http://rdf.freebase.com/ns/"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    return normalized != "type.enumeration" and is_literal_datatype(normalized)


def canonical_quantity(value: Any, unit: Any = None) -> Tuple[str, Decimal, str]:
    if isinstance(value, Mapping):
        raw_amount = value.get("value")
        raw_unit = value.get("unit") or "1"
    else:
        raw_amount = value
        raw_unit = unit or "1"
        if unit is None:
            parsed = _QUANTITY_RE.fullmatch(str(value or ""))
            if parsed is not None:
                raw_amount = parsed.group("amount")
                raw_unit = parsed.group("unit") or "1"
    amount = parse_numeric_decimal(raw_amount)
    if amount is None:
        raise ValueError(f"invalid_quantity_value:{raw_amount}")
    unit_text = re.sub(r"\s+", " ", str(raw_unit or "1").strip())
    spec = _UNIT_BY_ALIAS.get(unit_text.casefold())
    if spec is None:
        return f"unit:{unit_text.casefold()}", amount, unit_text
    return spec.dimension, amount * spec.scale + spec.offset, spec.canonical


def parse_quantity_literal(value: Any) -> Optional[Tuple[Decimal, str]]:
    if isinstance(value, Mapping):
        raw_amount = value.get("value")
        raw_unit = value.get("unit") or "1"
    else:
        match = _QUANTITY_RE.fullmatch(str(value or ""))
        if not match:
            return None
        raw_amount = match.group("amount")
        raw_unit = match.group("unit") or "1"
    amount = parse_numeric_decimal(raw_amount)
    if amount is None:
        return None
    return amount, normalize_quantity_unit(raw_unit)


def quantity_literal_in_text(value: Any, text: Any) -> bool:
    parsed = parse_quantity_literal(value)
    if parsed is None:
        return False
    expected_amount, expected_unit = parsed
    numeric_match = any(
        parse_numeric_decimal(candidate) == expected_amount
        for candidate in extract_numeric_literals(text)
    )
    if not numeric_match:
        return False
    if expected_unit in {"", "1"}:
        return True
    normalized_text = re.sub(r"\s+", " ", str(text or "").casefold())
    aliases = _public_unit_aliases(expected_unit)
    return any(
        re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized_text)
        for alias in aliases
    )


def temporal_literal_in_text(
    value: Any, text: Any, datatype: Any = "", *, boundary: str = "",
) -> bool:
    """Match a declared public temporal literal against question text.

    This is driven by the expected datatype. It recognizes historic years
    such as 1800 without making the general date parser reinterpret every
    four-digit identifier as time. Interval endpoints are derived evidence,
    not scalar dates: only an explicit boundary requirement may use them.
    """

    expected = canonical_temporal(value, datatype)
    if expected is None:
        return False
    source = str(text or "")
    if boundary not in {"", "start", "end"}:
        raise ValueError("temporal_boundary_invalid")
    rank = {"year": 1, "month": 2, "date": 3, "datetime": 4}
    # A proposed day can match either calendar reading of a slash date.
    # Inferring a single date or deriving interval bounds still needs an unambiguous mention.
    for mention in extract_question_time_mentions(
        source, include_ambiguous_slash_dates=not boundary and expected.precision == "date",
    ):
        observed = mention.get(boundary or "start", "")
        if not boundary:
            precision = mention.get("source")
            if precision == "year":
                observed = observed[:4]
            elif precision == "month":
                observed = observed[:7]
        parsed = canonical_temporal(observed)
        if (parsed is not None and rank[expected.precision] <= rank[parsed.precision]
                and temporal_equivalent(expected.lexical, parsed.lexical, expected_datatype=datatype)):
            return True
    if expected.precision == "year":
        # A declared year may be written without canonical zero padding.
        # Match whole signed tokens, not pieces of identifiers, dates, grouped
        # numbers or decimals. The canonical temporal owner decides equality.
        return any(
            temporal_equivalent(expected.lexical, token.group(0), expected_datatype=datatype)
            for token in re.finditer(r"(?<![\w+.,:/-])[+-]?\d+(?![\w+:/-]|[.,]\d)", source)
        )
    # Exact lexical evidence also supports explicit timestamps.
    # Token boundaries prevent matching a positive date inside a
    # signed date or an identifier; no missing precision is invented here.
    return bool(re.search(
        rf"(?<![\w+-]){re.escape(expected.lexical)}(?![\w+-])", source, re.I,
    ))


_TEMPORAL_LEXICAL_RE = re.compile(
    r"^(?P<year>[+-]?\d{1,})"
    r"(?:-(?P<month>\d{2})(?:-(?P<day>\d{2}))?)?"
    r"(?P<time>T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?"
    r"(?P<timezone>Z|[+-]\d{2}:\d{2})?$",
    re.I,
)
_GYEAR_TIMEZONE_RE = re.compile(
    r"^(?P<year>[+-]?\d{1,})(?P<timezone>Z|[+-]\d{2}:\d{2})$",
    re.I,
)


def _strip_typed_literal(value: Any) -> Tuple[str, str]:
    text = str(value or "").strip()
    datatype = ""
    if "^^" in text:
        text, datatype = text.split("^^", 1)
        text = text.strip()
        datatype = datatype.strip().strip("<>")
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1]
    return text.strip(), datatype


def canonical_temporal(
    value: Any,
    datatype: Any = "",
    *,
    source: str = "",
) -> Optional[TemporalValue]:
    lexical, inline_datatype = _strip_typed_literal(value)
    # pyodbc commonly materializes an RDF dateTime using SQL's space
    # separator. Canonicalize that lexical variant here so every consumer
    # shares the same temporal semantics.
    if re.fullmatch(
        r"[+-]?\d{1,}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?",
        lexical,
        flags=re.I,
    ):
        lexical = re.sub(r"\s+", "T", lexical, count=1)
    declared = str(datatype or inline_datatype or "").strip()
    year_timezone = _GYEAR_TIMEZONE_RE.fullmatch(lexical)
    declared_folded = declared.casefold()
    if year_timezone and (
        "gyear" in declared_folded
        or not re.search(r"-\d{2}-\d{2}", lexical)
    ):
        year = int(year_timezone.group("year"))
        year_text = f"{year:04d}" if year >= 0 else f"-{abs(year):04d}"
        return TemporalValue(
            lexical=year_text,
            datatype=declared,
            precision="year",
            timezone=year_timezone.group("timezone") or "",
            source=str(source or ""),
        )
    match = _TEMPORAL_LEXICAL_RE.fullmatch(lexical)
    if not match:
        return None
    year = int(match.group("year"))
    year_text = f"{year:04d}" if year >= 0 else f"-{abs(year):04d}"
    month = match.group("month") or ""
    day = match.group("day") or ""
    time_part = match.group("time") or ""
    timezone = match.group("timezone") or ""
    if time_part:
        precision = "datetime"
        canonical = f"{year_text}-{month}-{day}{time_part}"
    elif day:
        precision = "date"
        canonical = f"{year_text}-{month}-{day}"
    elif month:
        precision = "month"
        canonical = f"{year_text}-{month}"
    else:
        precision = "year"
        canonical = year_text
    return TemporalValue(
        lexical=canonical,
        datatype=declared,
        precision=precision,
        timezone=timezone,
        source=str(source or ""),
    )


def temporal_equivalent(
    expected: Any,
    observed: Any,
    *,
    expected_datatype: Any = "",
    observed_datatype: Any = "",
) -> bool:
    left = canonical_temporal(expected, expected_datatype)
    right = canonical_temporal(observed, observed_datatype)
    if left is None or right is None:
        return False
    rank = {"year": 1, "month": 2, "date": 3, "datetime": 4}
    common = min(rank[left.precision], rank[right.precision])
    left_parts = left.lexical.replace("T", "-").split("-")
    right_parts = right.lexical.replace("T", "-").split("-")
    return left_parts[:common] == right_parts[:common]


def canonical_url(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(r'^(https?)"//', r"\1://", text, flags=re.I)
    if not text or re.search(r"\s", text):
        return ""
    candidate = text if re.match(r"^[a-z][a-z0-9+.-]*://", text, re.I) else f"http://{text}"
    try:
        parsed = urlsplit(candidate)
        host = str(parsed.hostname or "").casefold()
        port = f":{parsed.port}" if parsed.port else ""
    except ValueError:
        return ""
    if not host or not re.fullmatch(
        r"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}",
        host,
    ):
        return ""
    if host.startswith("www."):
        host = host[4:]
    return urlunsplit(("http", host + port, parsed.path.rstrip("/"), parsed.query, ""))


def extract_url_literals(text: Any) -> Tuple[str, ...]:
    output: List[str] = []
    source = re.sub(
        r'\b(https?)"//',
        r"\1://",
        str(text or ""),
        flags=re.I,
    )
    for match in _URL_CANDIDATE_RE.finditer(source):
        candidate = match.group(0).rstrip(".,;:!?)]}")
        canonical = canonical_url(candidate)
        if canonical and canonical not in output:
            output.append(canonical)
    return tuple(output)


def url_literal_in_text(value: Any, text: Any) -> bool:
    expected = canonical_url(value)
    return bool(expected and expected in extract_url_literals(text))


def literal_equivalent(left: Any, right: Any, *, datatype: Any = "") -> bool:
    declared = str(datatype or "").strip().casefold()
    if declared == "quantity":
        try:
            left_dim, left_value, _ = canonical_quantity(left)
            right_dim, right_value, _ = canonical_quantity(right)
        except ValueError:
            return False
        return left_dim == right_dim and left_value == right_value
    if any(token in declared for token in ("date", "time", "year")):
        return temporal_equivalent(
            left,
            right,
            expected_datatype=datatype,
            observed_datatype=datatype,
        )
    if declared in {"url", "uri", "xsd:anyuri", "anyuri"}:
        left_url = canonical_url(left)
        return bool(left_url and left_url == canonical_url(right))
    return str(left) == str(right)


def project_public_value(
    value: Any,
    *,
    label_resolver: Optional[Callable[[str], Any]] = None,
    boolean_style: str = "true_false",
) -> PublicValueProjection:
    """Project a typed value to display text and matching evidence atoms.

    This function is backend-agnostic. Entity labels may be resolved only by
    the observation producer and become authority because both the label and
    identifier are included in the rendered text.
    """

    display: List[str] = []
    evidence: List[str] = []
    labels: Dict[str, str] = {}
    units: List[str] = []

    def add(target: List[str], raw: Any) -> None:
        text = "" if raw is None else str(raw).strip()
        if text and text not in target:
            target.append(text)

    def resolve_label(identifier: str) -> str:
        if not callable(label_resolver):
            return ""
        try:
            resolved = str(label_resolver(identifier) or "").strip()
        except Exception:
            return ""
        return "" if resolved == identifier else resolved

    def visit(raw: Any) -> None:
        if raw is None:
            return
        if isinstance(raw, bool):
            true_false = str(boolean_style or "").strip().lower() == "true_false"
            rendered = (
                "true" if raw else "false"
            ) if true_false else (
                "yes" if raw else "no"
            )
            add(display, rendered)
            add(evidence, rendered)
            return
        if isinstance(raw, Mapping):
            value_type = str(raw.get("type") or "").strip().casefold()
            if "value" in raw and (value_type == "quantity" or "unit" in raw):
                amount = str(raw.get("value") or "").strip()
                unit = str(raw.get("unit") or "1").strip()
                rendered = amount if unit in {"", "1"} else f"{amount} {unit}".strip()
                add(display, rendered)
                add(evidence, amount)
                if unit not in {"", "1"}:
                    add(evidence, unit)
                    add(units, unit)
                add(evidence, rendered)
                return

            raw_id = next(
                (
                    str(raw.get(key) or "").strip()
                    for key in ("id", "mid", "entity_id")
                    if str(raw.get(key) or "").strip()
                ),
                "",
            )
            raw_name = str(raw.get("name") or raw.get("label") or "").strip()
            if raw_id or raw_name:
                label = raw_name or (resolve_label(raw_id) if raw_id else "")
                rendered = f"{label} ({raw_id})" if label and raw_id else label or raw_id
                add(display, rendered)
                add(evidence, raw_id)
                add(evidence, label)
                add(evidence, rendered)
                if raw_id and label:
                    labels[raw_id] = label
                return
            if "value" in raw:
                visit(raw.get("value"))
                return
            rendered = json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str)
            add(display, rendered)
            add(evidence, rendered)
            return
        if isinstance(raw, (list, tuple, set, frozenset)):
            for item in raw:
                visit(item)
            return

        text = str(raw).strip()
        if not text:
            return
        normalized_id = text[3:] if text.startswith("ns:") else text
        if _PUBLIC_ENTITY_ID_RE.fullmatch(text):
            label = resolve_label(normalized_id)
            rendered = f"{label} ({normalized_id})" if label else normalized_id
            add(display, rendered)
            add(evidence, normalized_id)
            add(evidence, label)
            add(evidence, rendered)
            if label:
                labels[normalized_id] = label
            return
        add(display, text)
        add(evidence, text)

    visit(value)
    return PublicValueProjection(
        display_values=tuple(display),
        evidence_atoms=tuple(evidence),
        entity_labels=dict(labels),
        units=tuple(units),
    )


def _valid_date(year: int, month: int, day: int) -> Optional[str]:
    try:
        return date(int(year), int(month), int(day)).isoformat()
    except (TypeError, ValueError):
        return None


def extract_question_time_mentions(
    question: Any, *, include_ambiguous_slash_dates: bool = False,
) -> List[Dict[str, str]]:
    """Parse calendar mentions with their source precision and optional slash-date alternatives."""

    text = str(question or "")
    mentions: List[Dict[str, str]] = []
    occupied: List[Tuple[int, int]] = []

    def add(start_i: int, end_i: int, start: str, end: str, source: str) -> None:
        if not start or not end:
            return
        mentions.append({"start": start, "end": end, "source": source})
        occupied.append((start_i, end_i))

    for match in _ISO_DATE_RE.finditer(text):
        parsed = _valid_date(
            int(match.group("y")), int(match.group("m")), int(match.group("d"))
        )
        if parsed:
            add(match.start(), match.end(), parsed, parsed, "date")

    for pattern in (_MONTH_D_Y_RE, _D_MONTH_Y_RE):
        for match in pattern.finditer(text):
            month = _MONTHS.get(str(match.group("mon")).lower().rstrip("."))
            parsed = _valid_date(
                int(match.group("y")), int(month or 0), int(match.group("d"))
            )
            if parsed:
                add(match.start(), match.end(), parsed, parsed, "date")

    for match in _NUMERIC_DATE_RE.finditer(text):
        first = int(match.group("a"))
        second = int(match.group("b"))
        year = int(match.group("y"))
        readings = (_valid_date(year, first, second), _valid_date(year, second, first))
        candidates = sorted({reading for reading in readings if reading is not None})
        if len(candidates) > 1 and not (
            include_ambiguous_slash_dates and match.group("first_sep") == match.group("second_sep") == "/"
        ):
            continue
        for parsed in candidates:
            add(match.start(), match.end(), parsed, parsed, "date")

    def inside_existing(span: Tuple[int, int]) -> bool:
        start_i, end_i = span
        return any(start_i >= old_start and end_i <= old_end for old_start, old_end in occupied)

    for pattern in _MONTH_YEAR_PATTERNS:
        for match in pattern.finditer(text):
            if inside_existing(match.span()):
                continue
            year = int(match.group("y"))
            groups = match.groupdict()
            month = int(groups.get("m") or _MONTHS.get(str(groups.get("mon") or "").lower(), 0))
            start = _valid_date(year, month, 1)
            if start:
                end = _valid_date(year, month, monthrange(year, month)[1])
                add(match.start(), match.end(), start, end, "month")

    for match in _YEAR_RE.finditer(text):
        if inside_existing((match.start(), match.end())):
            continue
        year = int(match.group(1))
        add(
            match.start(),
            match.end(),
            f"{year:04d}-01-01",
            f"{year:04d}-12-31",
            "year",
        )

    seen = set()
    output: List[Dict[str, str]] = []
    for item in mentions:
        key = (item["start"], item["end"], item["source"])
        if key not in seen:
            seen.add(key)
            output.append(item)
    return output


def question_has_current_intent(question: Any) -> bool:
    text = str(question or "")
    if not text.strip():
        return False
    from tot.question_understanding import question_reading
    reading = question_reading(text)
    if reading is not None:
        # Semantic interpretation comes from the shared question-only owner;
        # concrete dates still come from literal parsing / the public snapshot.
        return reading['reading']['time']['mode'] == 'current'
    if bool(
        _CURRENT_INTENT_RE.search(text)
        or _CURRENT_SINCE_INTENT_RE.search(text)
        or _CURRENT_MEMBERSHIP_INTENT_RE.search(text)
    ):
        return True
    # An explicit historic date takes precedence over inferred present-tense
    # wording. This keeps the inference question-only without reclassifying
    # dated membership or office questions as dataset-snapshot queries.
    # A comma-delimited founding clause dates the team, not the membership.
    # Keep all other dates (including "play for in YEAR") conservative.
    temporal_scope_text = re.sub(
        r",\s*(?:founded|established|formed)\s+in\s+\d{4}\s*,",
        " ", text, flags=re.I,
    )
    if extract_question_time_mentions(temporal_scope_text):
        return False
    return any(
        pattern.search(temporal_scope_text)
        for pattern in (
            _CURRENT_RESIDENCE_INTENT_RE,
            _CURRENT_TEAM_INTENT_RE,
            _CURRENT_RELATIONSHIP_INTENT_RE,
            _CURRENT_OFFICE_INTENT_RE,
            _CURRENT_ROLE_INTENT_RE,
        )
    )


NUMERIC_FIELD_CASTS = ("xsd:integer", "xsd:decimal", "xsd:float", "xsd:double")


def numeric_token_datatype(value: Any) -> str:
    """Datatype of a bare SPARQL numeric token; no lexical cleanup."""
    text = str(value).strip()
    if re.fullmatch(r"[+-]?[0-9]+", text):
        return "xsd:integer"
    if re.fullmatch(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)", text):
        return "xsd:decimal"
    if re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][+-]?[0-9]+", text):
        return "xsd:double"
    return ""


def _ieee_numeric(value: Decimal, datatype: str) -> Decimal:
    number = float(value)
    if datatype == "xsd:float":
        try:
            number = struct.unpack("!f", struct.pack("!f", number))[0]
        except OverflowError:
            number = math.copysign(math.inf, number)
    return Decimal.from_float(number)


def cast_numeric_literal(value: Any, source_datatype: str, target_datatype: str) -> Optional[Decimal]:
    """Strict parsing/folding of authored constants, never stored field values.

    Field execution belongs to FBGraphFuncs and uses the approved engine
    semantics. This pure helper validates numeric action constants and rejects
    unsupported constant folds; it is not the engine's field-cast evaluator.
    In particular, string '1.5' cannot become an integer, while a typed decimal
    1.5 can (truncation toward zero). No grouping commas or units are removed.
    Rules: https://www.w3.org/TR/xpath-functions-31/#casting-to-numerics
    """
    if target_datatype not in NUMERIC_FIELD_CASTS:
        raise ValueError("numeric_field_cast_unsupported")
    local = re.split(r"[#:/]", str(source_datatype or "").strip().casefold())[-1].removeprefix("type.")
    text = str(value).strip(" \t\r\n")
    numeric = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
    floating = numeric + r"(?:[eE][+-]?[0-9]+)?"
    source_kind = public_datatype_family(source_datatype)
    try:
        if local in {"string", "normalizedstring", "token", "untypedatomic"}:
            pattern = r"[+-]?[0-9]+" if target_datatype == "xsd:integer" else numeric if target_datatype == "xsd:decimal" else floating
            if not re.fullmatch(pattern, text):
                if target_datatype not in {"xsd:float", "xsd:double"} or text not in {"INF", "-INF", "NaN"}:
                    return None
            parsed = Decimal(text)
        elif source_kind == "boolean":
            if text not in {"true", "false", "1", "0"}:
                return None
            parsed = Decimal(int(text in {"true", "1"}))
        elif source_kind == "numeric":
            source_float = local in {"float", "double"}
            pattern = floating if source_float else numeric if local == "decimal" else r"[+-]?[0-9]+"
            if not re.fullmatch(pattern, text) and not (source_float and text in {"INF", "-INF", "NaN"}):
                return None
            parsed = Decimal(text)
            if source_float:
                parsed = _ieee_numeric(parsed, "xsd:" + local)
        else:
            return None
        if target_datatype in {"xsd:float", "xsd:double"}:
            return _ieee_numeric(parsed, target_datatype)
        if not parsed.is_finite():
            return None
        return Decimal(int(parsed)) if target_datatype == "xsd:integer" else parsed
    except (InvalidOperation, ValueError, OverflowError):
        return None


def numeric_datatype_kind(datatype: Any) -> str:
    declared = str(datatype or "").strip().lower()
    if not declared or any(token in declared for token in ("datetime", "date", "gyear", "time")):
        return ""
    if "double" in declared:
        return "double"
    if "float" in declared:
        return "float"
    if "decimal" in declared:
        return "decimal"
    if any(token in declared for token in ("integer", "int", "number", "numeric")):
        return "integer"
    return ""


def public_datatype_family(datatype: Any) -> str:
    """Classify disclosed datatype names, without inferring or converting values.

    Exact local names matter here: the permissive numeric value helpers must
    not turn an unknown schema name containing ``int`` into a numeric type.
    Resource references are not RDF string/URI literals.
    """
    local = re.split(r"[#:/]", str(datatype or "").strip().casefold())[-1].removeprefix("type.")
    if local in {"double", "float", "decimal", "integer", "int", "number", "numeric",
                 "long", "short", "byte", "nonnegativeinteger", "positiveinteger",
                 "nonpositiveinteger", "negativeinteger", "unsignedlong", "unsignedint",
                 "unsignedshort", "unsignedbyte"}:
        return "numeric"
    if local in {"date", "datetime", "gyear", "gyearmonth", "year", "time"}:
        return "temporal"
    if local == "quantity":
        return "quantity"
    if local in {"text", "string", "rawstring", "langstring", "normalizedstring", "token",
                 "enumeration", "key", "uri", "url", "anyuri"}:
        return "text"
    if local in {"boolean", "bool"}:
        return "boolean"
    if local in {"entity", "entity_reference", "entity_name", "class_name", "class_name_set", "object", "resource"}:
        return "resource"
    return ""


def public_datatypes_compatible(requested: Any, disclosed: Any) -> bool:
    """Shared public name compatibility; literal conversion stays elsewhere."""
    def local_name(value: Any) -> str:
        return re.split(r"[#:/]", str(value or "").strip().casefold())[-1].removeprefix("type.")

    expected, observed = local_name(requested), local_name(disclosed)
    if expected and expected == observed:
        return True
    if public_datatype_family(requested) == public_datatype_family(disclosed) in {"numeric", "resource"}:
        return True
    # Preserve the existing schema-binding aliases (a time-of-day is not a
    # calendar date, and an arbitrary URI is not an ordinary string alias).
    return any(expected in aliases and observed in aliases for aliases in (
        {"date", "datetime", "gyear", "gyearmonth", "year"},
        {"text", "string", "rawstring"},
    ))


def parse_numeric_decimal(value: Any) -> Optional[Decimal]:
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    if "^^" in text:
        text = text.split("^^", 1)[0].strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
    text = text.replace(",", "")
    if text.endswith("%"):
        text = text[:-1].strip()
    try:
        parsed = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def numeric_tolerance(value: Any, datatype: Any = "type.float") -> Decimal:
    parsed = parse_numeric_decimal(value) or Decimal(0)
    magnitude = abs(parsed)
    if numeric_datatype_kind(datatype) == "double":
        return max(magnitude * Decimal("1e-12"), Decimal("1e-12"))
    return max(magnitude * Decimal("1e-6"), Decimal("1e-9"))


def typed_numeric_equivalent(expected: Any, observed: Any, datatype: Any) -> bool:
    kind = numeric_datatype_kind(datatype)
    if not kind:
        return False
    left = parse_numeric_decimal(expected)
    right = parse_numeric_decimal(observed)
    if left is None or right is None:
        return False
    if kind == "integer":
        return left == left.to_integral_value() and right == right.to_integral_value() and left == right
    if kind == "decimal":
        return left == right
    tolerance = max(numeric_tolerance(left, datatype), numeric_tolerance(right, datatype))
    return abs(left - right) <= tolerance


def extract_numeric_literals(text: Any) -> List[str]:
    return [match.group(0) for match in _NUMERIC_LITERAL_RE.finditer(str(text or ""))]


def question_numeric_derivations(text: str) -> List[Dict[str, Any]]:
    """Typed cardinals/decimal magnitudes with the exact supporting span.

    This is not string or name normalization. Unsupported number grammar is
    left unproved; separate values such as 'two and three' are not summed.
    """
    small = {word: value for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
    small.update({word: value * 10 for value, word in enumerate(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)})
    scales = {"hundred": 100, "thousand": 1000, "million": 1000000, "billion": 1000000000, "trillion": 1000000000000}
    word = "(?:" + "|".join((*small, *scales)) + ")"
    pattern = re.compile(r"\b" + word + r"(?:(?:[ -]+(?:and[ -]+)?)" + word + r")*\b", re.I)
    results = []
    for match in pattern.finditer(text):
        total, group, previous, last_scale = 0, 0, None, float("inf")
        valid = True
        for token in re.split(r"[ -]+", match.group().lower()):
            if token == "and":
                if group < 100 and total < 1000:
                    valid = False
                    break
                continue
            if token in small:
                value = small[token]
                if previous in small and not (small[previous] >= 20 and small[previous] % 10 == 0 and 0 < value < 10):
                    valid = False
                    break
                group += value
            elif token == "hundred":
                if not 0 < group < 10:
                    valid = False
                    break
                group *= 100
            else:
                scale = scales[token]
                if not group or scale >= last_scale:
                    valid = False
                    break
                total += group * scale
                group, last_scale = 0, scale
            previous = token
        if valid:
            results.append({"text": match.group(), "start": match.start(), "end": match.end(),
                            "value": str(total + group), "rule": "english_cardinal"})
    magnitude = re.compile(r"(?P<number>[-+]?(?:\d[\d,]*)(?:\.\d+)?)\s+(?P<scale>" + "|".join(scales) + r")\b", re.I)
    for match in magnitude.finditer(text):
        number = parse_numeric_decimal(match.group("number"))
        if number is not None:
            results.append({"text": match.group(), "start": match.start(), "end": match.end(),
                            "value": format(number * scales[match.group("scale").lower()], "f"),
                            "rule": "decimal_magnitude"})
    return results


def temporal_calendar_comparison_expr(variable: str, operator: str, literal: str) -> str:
    value = str(literal or "").strip()
    op = str(operator or "").strip()
    if op not in {"<", "<=", ">", ">="}:
        raise ValueError(f"unsupported temporal comparison operator: {op}")
    if re.fullmatch(r"[+-]?\d{1,}", value):
        year_expr = f'xsd:integer(REPLACE(STR({variable}), "^([+-]?[0-9]{{1,}}).*$", "$1"))'
        return f"{year_expr} {op} {int(value)}"
    return f'SUBSTR(STR({variable}), 1, {len(value)}) {op} "{value}"'


def temporal_rdf_datatype(datatype: Any) -> str:
    """Return an explicitly declared RDF calendar type, not a generic date family."""
    declared = str(datatype or "").strip().strip("<>")
    for local in ("gYear", "gYearMonth", "date", "dateTime"):
        iri = "http://www.w3.org/2001/XMLSchema#" + local
        if declared.casefold() in {iri.casefold(), ("xsd:" + local).casefold()}:
            return iri
    return ""


def temporal_calendar_equality_expr(
    variable: str, literal: str, *, datatype: str = "", datatype_expr: str = "",
) -> str:
    """Compare calendar values, preserving explicit RDF precision when declared.

    A generic date constraint retains interval/prefix semantics. An explicit
    RDF type instead selects that precision only. An unspecified timezone does
    not add one; a supplied timezone must be present in the stored lexical form.
    """
    rdf_type = temporal_rdf_datatype(datatype)
    if rdf_type:
        import json

        temporal = canonical_temporal(literal, rdf_type)
        expected = {"gYear": "year", "gYearMonth": "month", "date": "date", "dateTime": "datetime"}
        if temporal is None or temporal.precision != expected[rdf_type.rsplit("#", 1)[-1]]:
            raise ValueError("temporal_datatype_precision_mismatch")
        suffix = re.escape(temporal.timezone) if temporal.timezone else "(Z|[+-][0-9]{2}:[0-9]{2})?"
        pattern = "^" + re.escape(temporal.lexical) + suffix + "$"
        return (f"{datatype_expr or 'STR(DATATYPE(' + variable + '))'} = {json.dumps(rdf_type)} && "
                f"REGEX(STR({variable}), {json.dumps(pattern)})")
    value = str(literal or "").strip()
    if re.fullmatch(r"[+-]?\d{1,}", value):
        year_expr = f'xsd:integer(REPLACE(STR({variable}), "^([+-]?[0-9]{{1,}}).*$", "$1"))'
        return f"{year_expr} = {int(value)}"
    return f'SUBSTR(STR({variable}), 1, {len(value)}) = "{value}"'


__all__ = [
    "CanonicalLiteral",
    "PublicValueProjection",
    "TemporalValue",
    "UnitSpec",
    "canonical_quantity",
    "canonical_temporal",
    "canonical_url",
    "extract_question_time_mentions",
    "extract_url_literals",
    "extract_numeric_literals",
    "is_literal_datatype",
    "is_catalog_field_datatype",
    "numeric_datatype_kind",
    "numeric_tolerance",
    "normalize_quantity_unit",
    "parse_numeric_decimal",
    "parse_quantity_literal",
    "project_public_value",
    "question_has_current_intent",
    "surface_literal_in_text",
    "quantity_literal_in_text",
    "literal_equivalent",
    "temporal_equivalent",
    "temporal_literal_in_text",
    "temporal_calendar_comparison_expr",
    "temporal_calendar_equality_expr",
    "typed_numeric_equivalent",
    "unit_literal_in_text",
    "units_equivalent",
    "url_literal_in_text",
]
