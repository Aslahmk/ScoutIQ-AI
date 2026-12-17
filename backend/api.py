
from contextlib import asynccontextmanager
from threading import Lock

import pandas as pd
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.hybrid_rag_pipeline import HybridRAGPipeline
from src.feature_engineering import OUTPUT_PATH


pipeline = None
pipeline_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):

    global pipeline

    pipeline = HybridRAGPipeline()

    try:
        yield

    finally:
        pipeline.close()


app = FastAPI(
    title="ScoutIQ AI",
    description=(
        "Evidence-based football scouting "
        "using advanced Hybrid RAG"
    ),
    version="1.0.0",
    lifespan=lifespan
)


class ScoutRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=1000
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )

    candidate_k: int = Field(
        default=20,
        ge=1,
        le=100
    )


@app.get("/")
def home():

    return {
        "application": "ScoutIQ AI",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
def health():

    return {
        "status": (
            "ready"
            if pipeline is not None
            else "initializing"
        )
    }


@app.post("/scout")
def scout(request: ScoutRequest):

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline is not ready"
        )

    try:

        with pipeline_lock:

            response = pipeline.ask(
                query=request.query,
                top_k=request.top_k,
                candidate_k=request.candidate_k
            )

        return response

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        print("Pipeline error:", error)

        raise HTTPException(
            status_code=500,
            detail="Scouting request failed"
        ) from error


@app.get("/players")
def get_players():

    df = pd.read_csv(OUTPUT_PATH)

    return json.loads(
        df.to_json(orient="records")
    )


@app.get("/dataset")
def dataset_summary():

    df = pd.read_csv(OUTPUT_PATH)

    return {
        "total_players": int(
            df["player_id"].nunique()
        ),
        "total_teams": int(
            df["team"].nunique()
        ),
        "teams": sorted(
            df["team"].dropna().unique().tolist()
        ),
        "competition": "FIFA World Cup 2022",
        "source": "StatsBomb Open Data",
        "scope": "Argentina vs France - Single match"
    }
