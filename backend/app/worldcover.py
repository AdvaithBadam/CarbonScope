"""Count 2021 WorldCover pixel centres within a validated parcel."""
from pathlib import Path

from fastapi import HTTPException

TILES = Path(__file__).resolve().parents[1] / "data" / "worldcover"


def assessment_kind(counts):
    """Triage historical map evidence using the pilot's provisional review limits."""
    from ml.carbonscope_ml import config

    total = sum(counts.values())
    wet = counts.get("permanent_water", 0) + counts.get("herbaceous_wetland", 0)
    if wet >= total * config.WETLAND_FAIL_SHARE:
        return "water_conflict"
    if wet >= total * config.WETLAND_REVIEW_SHARE or counts.get("mangroves", 0) >= total * config.MANGROVE_REVIEW_SHARE:
        return "verify_wetland"
    if counts.get("tree_cover", 0) >= total * config.TREE_REVIEW_SHARE:
        return "verify_trees"
    if counts.get("cropland", 0) == max(counts.values()):
        return "check_farming"
    if max(counts, key=counts.get) in {"built_up", "snow_ice", "moss_lichen"}:
        return "verify_planting_area"
    return "explore_planting"


def analyse(geojson):
    import numpy as np
    import rasterio
    from rasterio.mask import mask
    from ml.carbonscope_ml import ParcelValidationError, validate_parcel
    from ml.carbonscope_ml.landcover.classes import WORLDCOVER_CLASSES

    try:
        parcel = validate_parcel(geojson)
    except ParcelValidationError as exc:
        raise HTTPException(400, exc.errors) from None
    west, south, east, north = parcel.bbox
    for path in sorted(TILES.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif")):
        with rasterio.open(path) as dataset:
            b = dataset.bounds
            if west < b.left or east > b.right or south < b.bottom or north > b.top:
                continue
            window = dataset.window(west, south, east, north)
            if window.width * window.height > 4_000_000:
                raise HTTPException(400, "Choose a more compact parcel for the local land-cover lookup.")
            geometry = parcel.feature["geometry"]
            pixels, _ = mask(dataset, [geometry], crop=True, filled=False, indexes=1)
            values, counts = np.unique(pixels.compressed(), return_counts=True)
            classes = sorted(
                ((WORLDCOVER_CLASSES[v].replace("_", " ").capitalize(), int(n))
                 for v, n in zip(values, counts) if v in WORLDCOVER_CLASSES),
                key=lambda item: -item[1],
            )
            if not classes:
                raise HTTPException(422, "No mapped land-cover pixels were found inside this boundary.")
            class_counts = {WORLDCOVER_CLASSES[v]: int(n) for v, n in zip(values, counts)
                            if v in WORLDCOVER_CLASSES}
            return {"geometry": geometry, "area_km2": parcel.area_km2, "bbox": list(parcel.bbox),
                    "counts": classes, "year": 2021, "tile": path.name,
                    "assessment": assessment_kind(class_counts)}
    raise HTTPException(
        422,
        "We couldn’t assess this parcel. Its full boundary must fit within one installed "
        "WorldCover map tile. Eligibility is still undetermined.",
    )
