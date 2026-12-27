"""Oudin (2005) daily potential evapotranspiration from FAO-56 extraterrestrial radiation.

Implements the published equations directly:
  - Allen et al. (1998), FAO Irrigation and Drainage Paper 56, Eq. 21 to 25 (Ra in MJ/m2/day)
  - Oudin et al. (2005), Journal of Hydrology 303, 290 to 306 (PET in mm/day, lambda = 2.45 MJ/kg)
"""

import numpy as np
import pandas as pd

SOLAR_CONSTANT_MJ_M2_MIN = 0.0820
LATENT_HEAT_MJ_KG = 2.45


def oudin_pet(dates: pd.DatetimeIndex, temp_c: np.ndarray, lat_deg: float) -> np.ndarray:
    """Return daily potential evapotranspiration in mm/day using Oudin (2005)."""
    index = pd.DatetimeIndex(dates)
    temperature = np.asarray(temp_c, dtype=float)
    phi = np.deg2rad(float(lat_deg))
    doy = index.day_of_year.to_numpy(dtype=float)

    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    sunset = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))

    ra = (
        (24.0 * 60.0 / np.pi)
        * SOLAR_CONSTANT_MJ_M2_MIN
        * dr
        * (sunset * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(sunset))
    )
    pet = (ra / LATENT_HEAT_MJ_KG) * (temperature + 5.0) / 100.0
    return np.maximum(0.0, pet)
