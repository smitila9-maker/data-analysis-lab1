from pydantic import BaseModel, ConfigDict, Field


class PredictIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    origin: str = Field(min_length=3, max_length=4)
    typecode: str = Field(min_length=2, max_length=10)
    month: int = Field(ge=1, le=12)
    day_of_week: int = Field(ge=0, le=6)
    callsign_len: int = Field(ge=1, le=20)
    latitude_1: float = Field(ge=-90, le=90)
    longitude_1: float = Field(ge=-180, le=180)


class PredictOut(BaseModel):
    prediction: float
    model_version: str = "1.0"
