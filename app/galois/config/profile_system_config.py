from typing import Dict
from pydantic import BaseModel, Field
from .system_config import SystemConfig


class ProfileSystemConfig(BaseModel):
    """
    Top-level configuration that supports multiple named profiles.

    All profiles are loaded at startup, allowing runtime switching
    between configurations during experiments.
    """
    profiles: Dict[str, SystemConfig] = Field(
        ...,
        description="Dictionary of named configuration profiles"
    )