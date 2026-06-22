import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

# Ensure workspace root is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from core.graph import create_supervisor_graph

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SupervisorAgent.API")

app = FastAPI(
    title="Supervisor Agent API",
    description="A FastAPI interface to test and monitor the LangGraph-based Supervised Multi-Agent System (SMAS).",
    version="1.0.0",
)

# Enable CORS for easy local/frontend testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Compile the LangGraph agent once during startup
agent_graph = create_supervisor_graph()


class AgentRunRequest(BaseModel):
    global_task: str = Field(
        ...,
        description="The overall objective or goal for the agent.",
        json_schema_extra={
            "example": "Search the web for the current stock price of Apple (AAPL) and explain its latest quarter results."
        },
    )
    local_task: Optional[str] = Field(
        None,
        description="Current sub-task goal. If not provided, it will default to global_task.",
    )
    agent_name: Optional[str] = Field(
        "TestAgent", description="Name of the agent being evaluated."
    )
    supervised: Optional[bool] = Field(
        True,
        description="Flag to enable/disable supervisor interventions (adaptive observation purification/guidance).",
    )


class AgentRunResponse(BaseModel):
    global_task: str
    local_task: str
    agent_name: str
    supervised: bool
    current_thought: str
    current_action: str
    current_observation: str
    local_trace: List[Dict[str, Any]]
    stats: Dict[str, Any]
    error: Optional[str] = None


@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "Welcome to the Supervisor Agent API. Access /docs for Swagger UI interactive testing.",
    }


def get_initial_state(request: AgentRunRequest) -> Dict[str, Any]:
    task_desc = request.global_task
    local_desc = request.local_task or task_desc

    return {
        "global_task": task_desc,
        "local_task": local_desc,
        "agent_name": request.agent_name,
        "supervised": request.supervised,
        "messages": [],
        "local_trace": [],
        "global_trace": [],
        "current_thought": "",
        "current_action": "",
        "current_observation": "",
        "error": None,
        "trigger_type": None,
        "decision": {},
        "guidance_count": 0,
        "stats": {
            "total_calls": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "latency_seconds": 0.0,
        },
    }


@app.post("/run", response_model=AgentRunResponse)
async def run_agent(request: AgentRunRequest):
    """
    Executes the agent graph synchronously to completion and returns the final state.
    """
    logger.info(f"Running agent for task: {request.global_task[:100]}...")
    initial_state = get_initial_state(request)

    try:
        # Run graph using invoke
        final_state = agent_graph.invoke(initial_state)

        # Format and serialize the error if it exists
        error_msg = str(final_state.get("error")) if final_state.get("error") else None

        return AgentRunResponse(
            global_task=final_state.get("global_task", ""),
            local_task=final_state.get("local_task", ""),
            agent_name=final_state.get("agent_name", ""),
            supervised=final_state.get("supervised", True),
            current_thought=final_state.get("current_thought", ""),
            current_action=final_state.get("current_action", ""),
            current_observation=final_state.get("current_observation", ""),
            local_trace=final_state.get("local_trace", []),
            stats=final_state.get("stats", {}),
            error=error_msg,
        )
    except Exception as e:
        logger.error(f"Error invoking agent graph: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")


@app.post("/run/stream")
async def run_agent_stream(request: AgentRunRequest):
    """
    Runs the agent and streams step-by-step updates in Server-Sent Events (SSE) format.
    """
    logger.info(f"Streaming agent execution for task: {request.global_task[:100]}...")
    initial_state = get_initial_state(request)

    async def sse_generator():
        try:
            # agent_graph.stream returns a generator yielding updates per step.
            # Using async generator wrapper to stream it.
            for event in agent_graph.stream(initial_state):
                # Clean up any potential non-serializable objects (like python exception objects)
                serializable_event = {}
                for node, state_diff in event.items():
                    clean_diff = {}
                    for k, v in state_diff.items():
                        if k == "error" and v is not None:
                            clean_diff[k] = str(v)
                        else:
                            clean_diff[k] = v
                    serializable_event[node] = clean_diff

                yield f"data: {json.dumps(serializable_event)}\n\n"

            yield 'data: {"done": true}\n\n'
        except Exception as e:
            logger.error(f"Error in streaming execution: {e}", exc_info=True)
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    # Start the server on port 8000
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
