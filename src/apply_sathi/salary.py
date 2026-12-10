"""The salary range both the config and the portals use; here so neither imports the other."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SalaryRange(BaseModel):
    """Annual salary range in LPA. The portal search is narrowed to it; only `min` skips jobs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min: float = Field(gt=0)
    max: float = Field(gt=0)

    @model_validator(mode="after")
    def _min_below_max(self) -> SalaryRange:
        if self.min >= self.max:
            raise ValueError("min must be less than max")
        return self
