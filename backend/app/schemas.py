from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: Text


class ChatRequest(BaseModel):
    question: Text = Field(examples=["Which methodology covers afforestation on land other than wetlands?"])
    history: list[ChatTurn] = Field(default_factory=list)


class Source(BaseModel):
    n: int
    source_file: str
    page: int
    score: float
    preview: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    confidence: float = Field(description="Best passage retrieval score")
    grounded: bool = Field(description="Relevant passages were retrieved")


class ScreenRequest(BaseModel):
    geojson: dict[str, Any] = Field(
        description="Bare GeoJSON Polygon or polygon Feature",
        examples=[{
            "type": "Polygon",
            "coordinates": [[[75.60, 13.30], [75.61, 13.30], [75.61, 13.31],
                             [75.60, 13.31], [75.60, 13.30]]],
        }],
    )
    year: StrictInt | None = Field(default=None, description="Omit to use the ML default", examples=[2024])
    n_points: StrictInt | None = Field(default=None, description="Omit to use the ML default", examples=[200])


class ScreenResponse(BaseModel):
    # Preserve additional public ML fields as the screening implementation evolves.
    model_config = ConfigDict(extra="allow")

    status: str
    parcel: dict[str, Any]
    traffic_light: Literal["green", "orange", "red"]
    feedback: dict[str, Any]
    rules: dict[str, Any]
    scoring: dict[str, Any]
    data_quality: dict[str, Any]
    disclaimers: list[str]
    limitations: list[str]
