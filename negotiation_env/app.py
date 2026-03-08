from fastapi import FastAPI
from pydantic import BaseModel                                                                                                                                                                                 
from typing import Optional
from env import DiplomaticNegotiationEnv

app = FastAPI()
env = DiplomaticNegotiationEnv()

class Action(BaseModel):
    type: str = "propose"
    tariff: int = 50
    tech_transfer: bool = False
    quota: int = 50

@app.post("/reset")
def reset():
    obs = env.reset()
    return {"observation": obs, "reward": 0.0, "done": False}

@app.post("/step")
def step(action: Action):
    obs, reward, done = env.step(action.dict())
    return {"observation": obs, "reward": reward, "done": done}

@app.get("/health")
def health():
    return {"status": "ok"}
