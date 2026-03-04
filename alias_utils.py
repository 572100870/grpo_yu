# -*- coding: utf-8 -*-
"""
统一的别名工具：确保 step1/step3/step5/step7 等环节共享同一份列名映射。
"""
from __future__ import annotations

ALIASES = {
    # 常见大小写与命名差异
    "NDVI": "NDVI_mean",
    "ndvi": "NDVI_mean",
    "land_use": "landuse",
    "landUse": "landuse",
    "total_rainfall": "annual_total_precip",
    "extreme_rain_days": "extreme_rain_days_p95",
    "precip": "annual_total_precip",
    "precipitation": "annual_total_precip",
    "prcp": "annual_total_precip",
    "temp": "temperature",
    "tmean": "temperature",
    "temperature_mean": "temperature",
    "surf_temp": "surface_temperature",
    "surface_temp": "surface_temperature",
    "surfaceTemperature": "surface_temperature",
    "organic_carbon": "soil_organic_carbon",
    "soc": "soil_organic_carbon",
    "wind": "wind_speed",
    "windSpeed": "wind_speed",
    "land cover": "landuse",
}

_LOWER_MAP = {k.lower(): v for k, v in ALIASES.items()}


def canon_var(value: str | None) -> str | None:
    """将变量名映射为规范写法；保持 None/空串不变。"""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return stripped
    return ALIASES.get(stripped) or _LOWER_MAP.get(stripped.lower(), stripped)
