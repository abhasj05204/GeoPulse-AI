"""MapLibre figures for known cells and uploaded point locations."""
from math import log2

import plotly.express as px

from dashboard.theme import PALETTE, RISK_COLORS


def map_zoom(frame):
    span = max(float(frame.latitude.max() - frame.latitude.min()),
               float(frame.longitude.max() - frame.longitude.min()), .015)
    return max(1, min(12, log2(180 / span)))


def point_map(frame, *, color, style="carto-darkmatter", hover_data=None, size=None,
              color_map=None):
    return px.scatter_map(
        frame, lat="latitude", lon="longitude", color=color, size=size,
        color_discrete_map=color_map or {}, color_discrete_sequence=PALETTE,
        hover_data=hover_data, zoom=map_zoom(frame), map_style=style, size_max=18,
    )


def risk_map(frame, *, mode="Risk bands", style="carto-darkmatter"):
    if mode == "Probability-weighted density":
        return px.density_map(
            frame, lat="latitude", lon="longitude", z="recurrence_probability",
            radius=22, zoom=map_zoom(frame), map_style=style,
            color_continuous_scale=["#102a49", "#44c9e8", "#ffba69", "#ff758c"],
        )
    return point_map(frame, color="risk_level", style=style,
                     hover_data=["cx", "cy", "recurrence_probability"], color_map=RISK_COLORS)
