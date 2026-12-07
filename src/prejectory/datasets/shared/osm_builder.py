import math
import xml.etree.ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import]
from collections.abc import Iterable
from pathlib import Path
from typing import override

from prejectory.core.categories import EdgeType
from prejectory.processing.maps import FeatureMapBuilder, PathFeature, Point

type UTMZone = tuple[int, bool]
"""UTM zone number and whether it is on the northern hemisphere."""

# WGS84 transverse Mercator constants, as in the `utm` package.
_K0 = 0.9996
_E = 0.00669438
_E2 = _E * _E
_E3 = _E2 * _E
_E_P2 = _E / (1 - _E)
_M1 = 1 - _E / 4 - 3 * _E2 / 64 - 5 * _E3 / 256
_M2 = 3 * _E / 8 + 3 * _E2 / 32 + 45 * _E3 / 1024
_M3 = 15 * _E2 / 256 + 45 * _E3 / 1024
_M4 = 35 * _E3 / 3072
_R = 6378137


def _utm_zone_number(latitude: float, longitude: float) -> int:
    longitude = (longitude % 360 + 540) % 360 - 180
    if 56 <= latitude < 64 and 3 <= longitude < 12:
        return 32
    if 72 <= latitude <= 84 and longitude >= 0:
        for zone, upper in ((31, 9), (33, 21), (35, 33), (37, 42)):
            if longitude < upper:
                return zone
    return int((longitude + 180) / 6) + 1


def _from_latlon(
    latitude: float,
    longitude: float,
    zone: UTMZone | None = None,
) -> tuple[float, float, UTMZone]:
    """Project WGS84 coordinates to UTM, as `utm.from_latlon` does for scalars.

    Parameters
    ----------
    latitude, longitude
        Coordinates in degrees.
    zone
        Zone to project into. If `None`, the zone containing the point is used.

    Returns
    -------
    tuple[float, float, UTMZone]
        Easting, northing and the zone used.

    """
    if not -80 <= latitude <= 84:
        msg = "latitude out of range (must be between 80 deg S and 84 deg N)"
        raise ValueError(msg)
    if not -180 <= longitude <= 180:
        msg = "longitude out of range (must be between 180 deg W and 180 deg E)"
        raise ValueError(msg)
    if zone is None:
        # Northern iff the zone letter is >= "N"; tiny negative latitudes round into "N".
        zone = (_utm_zone_number(latitude, longitude), latitude + 80 >= 80)
    zone_number, northern = zone

    lat_rad = math.radians(latitude)
    lat_sin = math.sin(lat_rad)
    lat_cos = math.cos(lat_rad)
    lat_tan = lat_sin / lat_cos
    lat_tan2 = lat_tan * lat_tan
    lat_tan4 = lat_tan2 * lat_tan2

    central_lon_rad = math.radians((zone_number - 1) * 6 - 180 + 3)
    n = _R / math.sqrt(1 - _E * (lat_sin * lat_sin))
    c = _E_P2 * (lat_cos * lat_cos)

    a = lat_cos * ((math.radians(longitude) - central_lon_rad + math.pi) % (2 * math.pi) - math.pi)
    a2 = a * a
    a3 = a2 * a
    a4 = a3 * a
    a5 = a4 * a
    a6 = a5 * a

    m = _R * (
        _M1 * lat_rad
        - _M2 * math.sin(2 * lat_rad)
        + _M3 * math.sin(4 * lat_rad)
        - _M4 * math.sin(6 * lat_rad)
    )
    easting = (
        _K0
        * n
        * (
            a
            + a3 / 6 * (1 - lat_tan2 + c)
            + a5 / 120 * (5 - 18 * lat_tan2 + lat_tan4 + 72 * c - 58 * _E_P2)
        )
        + 500000
    )
    northing = _K0 * (
        m
        + n
        * lat_tan
        * (
            a2 / 2
            + a4 / 24 * (5 - lat_tan2 + 9 * c + 4 * (c * c))
            + a6 / 720 * (61 - 58 * lat_tan2 + lat_tan4 + 600 * c - 330 * _E_P2)
        )
    )
    if not northern:
        northing += 10000000
    return easting, northing, zone


class OSMMapBuilder(FeatureMapBuilder):
    """Map builder that constructs a `MapGraph` from OpenStreetMap (OSM) XML data.

    Nodes are projected to UTM. By default each node uses the zone containing it; with
    `origin_latlon`, all nodes use the origin's zone and are expressed relative to it.
    """

    def __init__(
        self,
        osm_file: Path,
        utm_position_offset: tuple[float, float] = (0.0, 0.0),
        *,
        origin_latlon: tuple[float, float] | None = None,
    ) -> None:
        if not osm_file.exists():
            msg = (
                f"OSM file not found at {osm_file}. "
                "Please provide a valid path to the OSM data file."
            )
            raise FileNotFoundError(msg)

        self._utm_position_offset: tuple[float, float] = utm_position_offset
        self._osm_file: Path = osm_file
        self._nodes: dict[int, Point] = {}
        self._zone: UTMZone | None = None
        self._origin_utm_x: float = 0.0
        self._origin_utm_y: float = 0.0
        if origin_latlon is not None:
            self._origin_utm_x, self._origin_utm_y, self._zone = _from_latlon(*origin_latlon)

    def _process_node(
        self,
        elem: ET.Element,
        x_offset: float,
        y_offset: float,
        root: ET.Element,
    ) -> None:
        """Process an OSM node element."""
        node_id = int(elem.attrib["id"])
        x, y, _ = _from_latlon(float(elem.attrib["lat"]), float(elem.attrib["lon"]), self._zone)
        self._nodes[node_id] = (
            x - self._origin_utm_x + x_offset,
            y - self._origin_utm_y + y_offset,
        )

        elem.clear()
        root.clear()

    def _process_way(self, elem: ET.Element, root: ET.Element) -> PathFeature | None:
        """Process an OSM way element."""
        points: list[Point] = []
        tags: dict[str, str] = {}

        for child in elem:
            if child.tag == "nd":
                ref = int(child.attrib["ref"])
                if ref in self._nodes:
                    points.append(self._nodes[ref])
            elif child.tag == "tag":
                tags[child.attrib["k"]] = child.attrib["v"]

        elem.clear()
        root.clear()

        edge_type = EdgeType.from_str(tags.get("type"), tags.get("subtype"))
        if edge_type == EdgeType.NONE or not points:
            return None

        return PathFeature(points=tuple(points), edge_types=edge_type)

    @override
    def iter_features(self) -> Iterable[PathFeature]:
        self._nodes = {}
        context = ET.iterparse(self._osm_file, events=("start", "end"))  # ruff: ignore[suspicious-xml-element-tree-usage]
        iterator = iter(context)
        _, root = next(iterator)

        x_offset, y_offset = self._utm_position_offset
        for event, elem in iterator:
            if event != "end":
                continue
            if elem.tag == "node":
                self._process_node(elem, x_offset, y_offset, root)
            elif elem.tag == "way":
                feature = self._process_way(elem, root)
                if feature is not None:
                    yield feature
