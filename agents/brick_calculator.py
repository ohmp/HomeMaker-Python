import math
from typing import Optional

from pydantic import BaseModel
from strands import Agent, tool
from strands.models.openai import OpenAIModel


class HouseSpecs(BaseModel):
    length: float
    width: float
    height: float = 10.0
    windows: int = 0
    doors: int = 1

    @property
    def floor_area(self) -> float:
        return self.length * self.width

    @property
    def wall_area(self) -> float:
        perimeter = 2 * (self.length + self.width)
        return perimeter * self.height

    @property
    def total_brick_area(self) -> float:
        window_area = self.windows * 15
        door_area = self.doors * 20
        return self.wall_area - window_area - door_area


@tool
def calculate_bricks(
    length: float,
    width: float,
    height: float = 10.0,
    windows: int = 0,
    doors: int = 1,
) -> dict:
    """
    Calculate the approximate number of bricks needed to build a house.

    Args:
        length: House length in feet
        width: House width in feet
        height: Wall height in feet (default 10)
        windows: Number of windows (default 0)
        doors: Number of doors (default 1)

    Returns:
        Dictionary with brick count and house specifications
    """
    specs = HouseSpecs(
        length=length,
        width=width,
        height=height,
        windows=windows,
        doors=doors,
    )

    brick_area = (8 * 2.25) / 144
    total_bricks = math.ceil(specs.total_brick_area / brick_area)
    total_bricks = math.ceil(total_bricks * 1.1)

    return {
        "brick_count": total_bricks,
        "floor_area_sqft": specs.floor_area,
        "wall_area_sqft": specs.wall_area,
        "brick_area_sqft": specs.total_brick_area,
        "specs": {
            "length_ft": length,
            "width_ft": width,
            "height_ft": height,
            "windows": windows,
            "doors": doors,
        },
    }


def create_brick_calculator_agent(
    api_key: str,
    base_url: str = "https://api.studio.nebius.ai/v1",
    model_id: str = "openai/gpt-oss-120b",
) -> Agent:
    """
    Create a Strands Agent for brick calculation.

    Args:
        api_key: Hugging Face API token
        base_url: OpenAI-compatible API base URL
        model_id: Model ID to use

    Returns:
        Configured Strands Agent
    """
    model = OpenAIModel(
        client_args={
            "api_key": api_key,
            "base_url": base_url,
        },
        model_id=model_id,
        params={
            "max_tokens": 512,
            "temperature": 0.2,
        },
    )

    return Agent(model=model, tools=[calculate_bricks])
