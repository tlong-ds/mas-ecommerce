import logging
from langgraph.graph import StateGraph, END
from core.state import SupervisorState
from core.nodes import (
    base_agent_node,
    filter_router_node,
    supervisor_node,
    intervention_execution_node
)

logger = logging.getLogger("SupervisorAgent.Graph")

def route_based_on_filter(state: SupervisorState) -> str:
    """
    Conditional routing edge checking trigger_type from Heuristic Filter.
    - If trigger_type is not None -> go to 'supervisor' node.
    - If trigger_type is None -> check terminal condition:
      - If 'final answer' or 'final_answer' is generated -> exit workflow (END).
      - Else -> continue reasoning loop ('base_agent' node).
    """
    trigger = state.get("trigger_type")
    if trigger is not None:
        logger.info(f"Heuristic filter triggered context: '{trigger}'. Routing to supervisor.")
        return "supervisor"
    
    # Terminal condition checks
    thought = str(state.get("current_thought", "")).lower()
    action = str(state.get("current_action", "")).lower()
    
    if "final answer" in thought or "final_answer" in thought or "final answer" in action or "final_answer" in action:
        logger.info("Terminal answer condition detected. Routing to END.")
        return "end"
        
    # Check max loop safeguard limit (e.g. 15 iterations)
    trace = state.get("local_trace", [])
    if len(trace) >= 15:
        logger.warning("Max trace steps limit reached (15). Terminating loop to route to END.")
        return "end"
        
    logger.info("Step approved by filter. Continuing to base_agent next loop.")
    return "base_agent"

def create_supervisor_graph() -> StateGraph:
    """
    Assembles and compiles the stateful LangGraph representing the 
    Supervised Multi-Agent System (SMAS).
    """
    # 1. Initialize StateGraph with the state dictionary type
    workflow = StateGraph(SupervisorState)
    
    # 2. Register execution nodes
    workflow.add_node("base_agent", base_agent_node)
    workflow.add_node("filter_router", filter_router_node)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("intervention", intervention_execution_node)
    
    # 3. Setup transition edges
    workflow.set_entry_point("base_agent")
    
    # Base agent moves directly to Heuristic Filter evaluation
    workflow.add_edge("base_agent", "filter_router")
    
    # Heuristic filter decides where to route the step
    workflow.add_conditional_edges(
        "filter_router",
        route_based_on_filter,
        {
            "supervisor": "supervisor",
            "base_agent": "base_agent",
            "end": END
        }
    )
    
    # Supervisor decision leads to the execution pipeline
    workflow.add_edge("supervisor", "intervention")
    
    # After executing the intervention action, continue to the next agent iteration
    workflow.add_edge("intervention", "base_agent")
    
    # Compile the graph into a runnable component
    return workflow.compile()
