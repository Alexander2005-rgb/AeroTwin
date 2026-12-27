"""Industrial material property library and dimensionless thermal scaling.

Distinguishes literature/reference property values from illustrative presets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, Union

import torch

STEFAN_BOLTZMANN = 5.670374419e-8  # W / (m^2 * K^4)


@dataclass(frozen=True)
class MaterialProperty:
    """Thermophysical material definition in SI units (kg, m, s, K, W, J)."""

    id: str
    name: str
    category: str
    density: float  # kg / m^3
    specific_heat_ref: float  # J / (kg * K) at reference temp
    conductivity_ref: float  # W / (m * K) at reference temp
    valid_temp_range_k: Tuple[float, float]
    provenance: str
    is_illustrative: bool = False
    conductivity_slope: float = 0.0  # linear d(k)/dT [W / (m * K^2)]
    specific_heat_slope: float = 0.0  # linear d(cp)/dT [J / (kg * K^2)]
    ref_temp_k: float = 300.0

    def conductivity(self, T: Union[float, torch.Tensor]) -> Union[float, torch.Tensor]:
        """Evaluate k(T) [W/(m*K)], clamped to positive values."""
        k = self.conductivity_ref + self.conductivity_slope * (T - self.ref_temp_k)
        if isinstance(k, torch.Tensor):
            return torch.clamp(k, min=0.1)
        return max(float(k), 0.1)

    def specific_heat(self, T: Union[float, torch.Tensor]) -> Union[float, torch.Tensor]:
        """Evaluate cp(T) [J/(kg*K)], clamped to positive values."""
        cp = self.specific_heat_ref + self.specific_heat_slope * (T - self.ref_temp_k)
        if isinstance(cp, torch.Tensor):
            return torch.clamp(cp, min=10.0)
        return max(float(cp), 10.0)

    def diffusivity_ref(self) -> float:
        """Reference thermal diffusivity alpha = k / (rho * cp) [m^2 / s]."""
        return self.conductivity_ref / (self.density * self.specific_heat_ref)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "density_kg_m3": self.density,
            "specific_heat_j_kg_k": self.specific_heat_ref,
            "conductivity_w_m_k": self.conductivity_ref,
            "conductivity_slope_w_m_k2": self.conductivity_slope,
            "specific_heat_slope_j_kg_k2": self.specific_heat_slope,
            "ref_temp_k": self.ref_temp_k,
            "valid_temp_range_k": list(self.valid_temp_range_k),
            "diffusivity_ref_m2_s": self.diffusivity_ref(),
            "provenance": self.provenance,
            "is_illustrative": self.is_illustrative,
        }


@dataclass(frozen=True)
class DimensionlessScale:
    """Normalisation between physical (x[m], t[s], T[K]) and dimensionless coords."""

    length_scale_m: float = 0.05
    time_scale_s: float = 10.0
    t_ref_k: float = 300.0
    t_scale_k: float = 800.0

    def to_physical_temp(self, theta: Union[float, torch.Tensor]) -> Union[float, torch.Tensor]:
        return self.t_ref_k + self.t_scale_k * theta

    def to_dimensionless_temp(self, T_k: Union[float, torch.Tensor]) -> Union[float, torch.Tensor]:
        return (T_k - self.t_ref_k) / self.t_scale_k

    def to_dict(self) -> Dict:
        return {
            "length_scale_m": self.length_scale_m,
            "time_scale_s": self.time_scale_s,
            "t_ref_k": self.t_ref_k,
            "t_scale_k": self.t_scale_k,
        }


_MATERIAL_REGISTRY: Dict[str, MaterialProperty] = {
    "inconel_718": MaterialProperty(
        id="inconel_718",
        name="Inconel 718 (Nickel-Based Superalloy)",
        category="Nickel Superalloy",
        density=8190.0,
        specific_heat_ref=435.0,
        conductivity_ref=11.4,
        conductivity_slope=0.0155,
        specific_heat_slope=0.18,
        ref_temp_k=300.0,
        valid_temp_range_k=(293.0, 1273.0),
        provenance="Special Metals Inconel 718 Datasheet / ASM Handbook (linearised T-fit)",
        is_illustrative=False,
    ),
    "cmsx_4": MaterialProperty(
        id="cmsx_4",
        name="CMSX-4 Single-Crystal Superalloy",
        category="Nickel Superalloy",
        density=8700.0,
        specific_heat_ref=410.0,
        conductivity_ref=10.5,
        conductivity_slope=0.016,
        specific_heat_slope=0.16,
        ref_temp_k=300.0,
        valid_temp_range_k=(300.0, 1373.0),
        provenance="Illustrative gas-turbine single-crystal superalloy approximation",
        is_illustrative=True,
    ),
    "ti_6al_4v": MaterialProperty(
        id="ti_6al_4v",
        name="Ti-6Al-4V (Grade 5 Titanium Alloy)",
        category="Titanium Alloy",
        density=4430.0,
        specific_heat_ref=526.3,
        conductivity_ref=6.7,
        conductivity_slope=0.012,
        specific_heat_slope=0.14,
        ref_temp_k=300.0,
        valid_temp_range_k=(293.0, 873.0),
        provenance="ASM Aerospace Specification Metals / MMPDS Ti-6Al-4V",
        is_illustrative=False,
    ),
    "ss_316l": MaterialProperty(
        id="ss_316l",
        name="Stainless Steel 316L",
        category="Stainless Steel",
        density=7990.0,
        specific_heat_ref=500.0,
        conductivity_ref=16.2,
        conductivity_slope=0.014,
        specific_heat_slope=0.12,
        ref_temp_k=300.0,
        valid_temp_range_k=(293.0, 1100.0),
        provenance="ASM Metals Handbook / NIST 316L thermal data",
        is_illustrative=False,
    ),
    "al_6061": MaterialProperty(
        id="al_6061",
        name="Aluminium 6061-T6",
        category="Aluminium Alloy",
        density=2700.0,
        specific_heat_ref=896.0,
        conductivity_ref=167.0,
        conductivity_slope=0.025,
        specific_heat_slope=0.22,
        ref_temp_k=300.0,
        valid_temp_range_k=(250.0, 623.0),
        provenance="ASM Aerospace Specification Metals Al 6061-T6",
        is_illustrative=False,
    ),
}


def get_material(material_id: str) -> MaterialProperty:
    if material_id not in _MATERIAL_REGISTRY:
        raise KeyError(
            f"Unknown material '{material_id}'. Available: {sorted(_MATERIAL_REGISTRY.keys())}"
        )
    return _MATERIAL_REGISTRY[material_id]


def list_materials() -> Dict[str, Dict]:
    return {k: v.to_dict() for k, v in _MATERIAL_REGISTRY.items()}


def register_material(material: MaterialProperty) -> MaterialProperty:
    if material.density <= 0 or material.specific_heat_ref <= 0 or material.conductivity_ref <= 0:
        raise ValueError("Density, specific heat, and thermal conductivity must be positive.")
    _MATERIAL_REGISTRY[material.id] = material
    return material
