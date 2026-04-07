from __future__ import annotations

from pydantic import BaseModel
from sqlalchemy import Column, Float, Integer, String, Text
from sqlalchemy.orm import Session, declarative_base

Base = declarative_base()


class AgentConfigRow(Base):
    __tablename__ = "agent_configs"

    id = Column(Integer, primary_key=True)
    name = Column(String(128), nullable=False)
    provider = Column(String(64), nullable=False)
    model = Column(String(128), nullable=False)
    system_prompt = Column(Text, nullable=False, default="")
    temperature = Column(Float, nullable=False, default=0.7)


class AgentConfig(BaseModel):
    id: int
    name: str
    provider: str
    model: str
    system_prompt: str = ""
    temperature: float = 0.7

    model_config = {"from_attributes": True}


class Agent:
    """Runtime agent bound to an AgentConfig. Stub."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config


def load_agent_config(agent_id: int, session: Session) -> AgentConfig | None:
    row = session.get(AgentConfigRow, agent_id)
    if row is None:
        return None
    return AgentConfig.model_validate(row)
