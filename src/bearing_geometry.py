"""Bearing geometry and characteristic frequencies.

CWRU:
  Drive-end: SKF 6205-2RS JEM
  Fan-end:   SKF 6203-2RS JEM  (different size — do NOT reuse DE params)

Official CWRU defect-frequency multipliers (× shaft Hz):
  DE: BPFI 5.4152, BPFO 3.5848, FTF 0.3983, rolling-element 4.7135 (= 2×BSF)
  FE: BPFI 4.9469, BPFO 3.0530, FTF 0.3817, rolling-element 3.9874 (= 2×BSF)

IMS (NASA / Cincinnati):
  Rexnord ZA-2115 double-row (pitch 2.815 in, ball 0.331 in, n=16, 15.17°)

Note: geometry yields BSF; CWRU's published "Rolling Element" line is 2×BSF.
"""

from __future__ import annotations

import math
from typing import Literal

Channel = Literal["DE", "FE", "IMS", "XJTU"]

# SKF 6205-2RS JEM (CWRU drive-end)
DE = {
    "name": "SKF 6205-2RS JEM",
    "n_balls": 9,
    "ball_diameter_in": 0.3126,
    "pitch_diameter_in": 1.537,
    "contact_angle_deg": 0.0,
}

# SKF 6203-2RS JEM (CWRU fan-end) — 8 balls
FE = {
    "name": "SKF 6203-2RS JEM",
    "n_balls": 8,
    "ball_diameter_in": 0.2656,
    "pitch_diameter_in": 1.122,
    "contact_angle_deg": 0.0,
}

# Rexnord ZA-2115 (IMS run-to-failure)
IMS = {
    "name": "Rexnord ZA-2115",
    "n_balls": 16,
    "ball_diameter_in": 0.331,
    "pitch_diameter_in": 2.815,
    "contact_angle_deg": 15.17,
}

# LDK UER204 (XJTU-SY run-to-failure)
XJTU = {
    "name": "LDK UER204",
    "n_balls": 8,
    "ball_diameter_in": 7.92 / 25.4,
    "pitch_diameter_in": 34.55 / 25.4,
    "contact_angle_deg": 0.0,
}

BEARINGS = {"DE": DE, "FE": FE, "IMS": IMS, "XJTU": XJTU}

# Fallback RPM by motor load (HP) when MATLAB RPM is missing.
LOAD_HP_TO_RPM = {0: 1797.0, 1: 1772.0, 2: 1750.0, 3: 1730.0}


def shaft_hz(rpm: float) -> float:
    return float(rpm) / 60.0


def geometry_for(channel: str = "DE") -> dict:
    key = channel.upper()
    if key not in BEARINGS:
        raise ValueError(f"Unknown channel {channel!r}; expected DE, FE, IMS, or XJTU")
    return BEARINGS[key]


def characteristic_hz(rpm: float, channel: str = "DE") -> dict[str, float]:
    """Return BPFO, BPFI, BSF, FTF, and shaft frequency in Hz."""
    geo = geometry_for(channel)
    fr = shaft_hz(rpm)
    d = geo["ball_diameter_in"]
    D = geo["pitch_diameter_in"]
    n = geo["n_balls"]
    cos_t = math.cos(math.radians(geo["contact_angle_deg"]))
    rd = (d / D) * cos_t
    return {
        "shaft": fr,
        "bpfo": 0.5 * n * fr * (1.0 - rd),
        "bpfi": 0.5 * n * fr * (1.0 + rd),
        "bsf": (D / (2.0 * d)) * fr * (1.0 - rd * rd),
        "ftf": 0.5 * fr * (1.0 - rd),
        "channel": channel.upper(),
        "bearing": geo["name"],
    }
