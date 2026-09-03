from .base import DynamicalSystem
from .lorenz import Lorenz
from .duffing import Duffing
from .van_der_pol import VanDerPol
from .sho import SHO
from typing import Dict, Type

SYSTEM_REGISTRY: Dict[str, Type[DynamicalSystem]] = {
    'lorenz': Lorenz,
    'duffing': Duffing,
    'van_der_pol': VanDerPol,
    'sho': SHO,
}

def get_system(name: str) -> DynamicalSystem:
    if name not in SYSTEM_REGISTRY:
        raise ValueError(f"Unknown system: {name}")
    return SYSTEM_REGISTRY[name]()
