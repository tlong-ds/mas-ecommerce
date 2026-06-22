from typing import TypedDict, List, Dict, Any

class SupervisorState(TypedDict):
    """
    Defines the state structure for the Supervised Multi-Agent System (SMAS) 
    managed by LangGraph workflow engine.
    """
    global_task: str                 # The overall mission/goal
    local_task: str                  # Current sub-task goal
    agent_name: str                  # Name of the agent under review
    supervised: bool                 # Flag to enable/disable supervisor interventions
    messages: List[Dict[str, Any]]    # Conversation / tool logs
    local_trace: List[Dict[str, Any]] # Local history of steps: list of dicts with 'thought', 'action', 'observation'
    global_trace: List[Dict[str, Any]]# Global history trace across agents
    current_thought: str             # Last step thought
    current_action: str              # Last step action/code/tool
    current_observation: str         # Last step raw observation
    error: Any                       # Error object if execution failed
    trigger_type: str                # Heuristic trigger detected (if any)
    decision: Dict[str, Any]         # Decision output from Supervisor LLM
    guidance_count: int              # Counter of guidance interventions for this sub-task
    stats: Dict[str, Any]            # Supervisor metadata logs (tokens, calls, latencies)
