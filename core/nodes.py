import time
import logging
import re
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional, Literal
# langchain_core.messages imports removed as they are unused
from models.llm import get_llm
from supervision.prompts import (
    GENERAL_PROMPT, ERROR_PROMPT, INEFFICIENT_PROMPT, 
    COMPRESSION_PROMPT, SYNTHESIS_PROMPT,
    BASE_AGENT_PROMPT
)
from supervision.filter import evaluate_filter
from utils.parser import parse_supervisor_json
from utils.verification import run_verification_subagent
from utils.tools import web_search, python_interpreter
import config

class SupervisorDecision(BaseModel):
    """
    Structured Pydantic schema for SupervisorAgent's adaptive decisions.
    """
    analysis: str = Field(description="Brief analysis of the situation and reasoning for the action.")
    action: Literal["approve", "correct_observation", "provide_guidance", "run_verification"] = Field(
        description="The action chosen to manage the agent loop."
    )
    new_observation: Optional[str] = Field(
        default=None, 
        description="Refined observation if correct_observation is chosen."
    )
    guidance: Optional[str] = Field(
        default=None, 
        description="Hint/instruction if provide_guidance is chosen."
    )
    task: Optional[str] = Field(
        default=None, 
        description="Verification query if run_verification is chosen."
    )

logger = logging.getLogger("SupervisorAgent.Nodes")

def format_local_trace_str(trace: List[Dict[str, Any]]) -> str:
    """
    Formats the history trace list for inclusion in prompts.
    """
    parts = []
    for idx, step in enumerate(trace):
        parts.append(
            f"Step {idx + 1}:\n"
            f"Action: {step.get('action', '')}\n"
            f"Observation: {str(step.get('observation', ''))[:300]}"
        )
    return "\n\n".join(parts)

def parse_agent_action(text: str) -> tuple:
    """
    Parses LLM output for ReAct style action prompts.
    Returns (action_type, parameter_content)
    """
    action_match = re.search(r"Action:\s*(\w+)", text, re.IGNORECASE)
    if not action_match:
        return "none", ""
        
    action_type = action_match.group(1).lower()
    
    if action_type == "python":
        code_match = re.search(r"Code:\s*(.*)", text, re.DOTALL | re.IGNORECASE)
        code = code_match.group(1).strip() if code_match else ""
        # Clean potential markdown wrappers
        code = re.sub(r"^```python\s*", "", code)
        code = re.sub(r"^```\s*", "", code)
        code = re.sub(r"\s*```$", "", code)
        return "python", code.strip()
        
    elif action_type == "search":
        query_match = re.search(r"Query:\s*(.*)", text, re.IGNORECASE)
        query = query_match.group(1).strip() if query_match else ""
        return "search", query.strip()
        
    elif action_type == "final_answer":
        answer_match = re.search(r"Answer:\s*(.*)", text, re.DOTALL | re.IGNORECASE)
        answer = answer_match.group(1).strip() if answer_match else ""
        return "final_answer", answer.strip()
        
    return "none", ""

def base_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Executes a reasoning step of the base agent. 
    It generates thought/action and executes tools.
    """
    logger.info("Running base_agent_node...")
    
    # Instantiate the base LLM
    llm = get_llm(temperature=0.0)
    
    global_task = state.get("global_task", "")
    local_task = state.get("local_task", "")
    local_trace = state.get("local_trace", [])
    
    # Format current history messages or local trace
    history_str = format_local_trace_str(local_trace)
    
    try:
        filled_messages = BASE_AGENT_PROMPT.format_messages(
            global_task=global_task,
            local_task=local_task,
            history_str=history_str
        )
        response = llm.invoke(filled_messages)
        
        raw_output = response.content
        action_type, param = parse_agent_action(raw_output)
        
        observation = ""
        error = None
        
        if action_type == "python":
            observation = python_interpreter(param)
        elif action_type == "search":
            observation = web_search(param)
        elif action_type == "final_answer":
            observation = f"Final Answer Stated: {param}"
        else:
            observation = "No valid action matched. Please make sure to specify 'Action: python', 'Action: search', or 'Action: final_answer'."
            
    except Exception as e:
        logger.error(f"Base agent step call failed: {e}")
        raw_output = f"Failed to execute step: {e}"
        action_type = "error"
        param = str(e)
        observation = ""
        error = e
        
    return {
        "current_thought": raw_output,
        "current_action": f"{action_type}: {param}",
        "current_observation": observation,
        "error": error
    }

def filter_router_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Heuristic filter logic that inspects the current state variables.
    Determines if supervision is triggered and updates trigger_type.
    """
    logger.info("Running filter_router_node...")
    
    observation = state.get("current_observation", "")
    error = state.get("error", None)
    trace = state.get("local_trace", [])
    
    trigger_type = evaluate_filter(observation, error, trace, state.get("supervised", True))
    return {
        "trigger_type": trigger_type
    }

def supervisor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node called when heuristic filter is triggered. Sends prompt to LLM and records decision.
    """
    trigger_type = state.get("trigger_type")
    logger.info(f"Running supervisor_node under trigger context: '{trigger_type}'...")
    
    # Initialize stats dict if empty
    stats = state.get("stats", {
        "total_calls": 0, "total_input_tokens": 0, "total_output_tokens": 0, "latency_seconds": 0.0
    })
    
    # Set prompt templates map
    prompts_map = {
        "subagent_completion": SYNTHESIS_PROMPT,
        "error_occurrence": ERROR_PROMPT,
        "inefficient_behavior": INEFFICIENT_PROMPT,
        "excessive_observation_length": COMPRESSION_PROMPT
    }
    
    prompt_tmpl = prompts_map.get(trigger_type, GENERAL_PROMPT)
    
    # Build prompt context variables
    local_trace = state.get("local_trace", [])
    local_trace_str = format_local_trace_str(local_trace)
    
    # We copy trace for global trace representation in single-agent environment
    global_trace_str = local_trace_str
    
    summary = f"Thought: {state.get('current_thought', '')}\nAction: {state.get('current_action', '')}"
    current_state_summary = f"Observation Summary: {str(state.get('current_observation', ''))[:200]}"
    
    filled_messages = prompt_tmpl.format_messages(
        global_task=state.get("global_task", ""),
        local_task=state.get("local_task", ""),
        agent_name=state.get("agent_name", "agent"),
        local_trace_str=local_trace_str,
        global_trace_str=global_trace_str,
        summary=summary,
        current_state_summary=current_state_summary,
        observations=state.get("current_observation", "")
    )
    
    # Call supervisor LLM
    llm = get_llm(temperature=0.0)
    
    start_time = time.time()
    
    try:
        # Adaptive Observation Purification is raw text compression and does not return JSON
        if trigger_type == "excessive_observation_length":
            response = llm.invoke(filled_messages)
            raw_content = response.content
            decision = {
                "analysis": "Generic observation compression completed.",
                "action": "correct_observation",
                "parameters": {
                    "new_observation": raw_content.strip()
                }
            }
        else:
            try:
                # Try LangChain native structured output schema binding
                structured_llm = llm.with_structured_output(SupervisorDecision)
                response = structured_llm.invoke(filled_messages)
                
                # Check response type (Pydantic object returned)
                decision = {
                    "analysis": response.analysis,
                    "action": response.action,
                    "parameters": {
                        "new_observation": response.new_observation,
                        "guidance": response.guidance,
                        "task": response.task
                    }
                }
            except Exception as e_struct:
                logger.warning(f"Structured output call failed: {e_struct}. Falling back to text response and manual parsing.")
                # Fallback to standard invoke and parse raw content manually (e.g. for unsupported Ollama endpoints)
                response = llm.invoke(filled_messages)
                decision = parse_supervisor_json(response.content)
            
    except Exception as e:
        logger.error(f"Supervisor LLM call failed: {e}")
        response = None
        decision = {
            "analysis": f"Error occurred during LLM call: {e}",
            "action": "approve",
            "parameters": {}
        }
        
    duration = time.time() - start_time
    
    # Update performance metrics
    stats["total_calls"] = stats.get("total_calls", 0) + 1
    stats["latency_seconds"] = stats.get("latency_seconds", 0.0) + duration
    
    # LangChain ChatOpenAI response metadata extraction
    if response and hasattr(response, "usage_metadata") and response.usage_metadata:
        stats["total_input_tokens"] = stats.get("total_input_tokens", 0) + response.usage_metadata.get("input_tokens", 0)
        stats["total_output_tokens"] = stats.get("total_output_tokens", 0) + response.usage_metadata.get("output_tokens", 0)
        
    return {
        "decision": decision,
        "stats": stats
    }

def intervention_execution_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Executes the supervisor's decision, modifying observations/trace values.
    Enforces loop guidance safety counters.
    """
    logger.info("Running intervention_execution_node...")
    
    decision = state.get("decision", {})
    action = decision.get("action", "approve")
    params = decision.get("parameters", {})
    
    current_obs = state.get("current_observation", "")
    guidance_count = state.get("guidance_count", 0)
    local_task = state.get("local_task", "default")
    
    modified_obs = current_obs
    
    # Safeguard intervention loops
    if action == "provide_guidance":
        if guidance_count >= config.MAX_GUIDANCE_PER_TASK:
            logger.warning(
                f"Loop protection limit reached: {guidance_count} guidance interventions already executed. "
                "Overriding to 'approve' default behavior."
            )
            action = "approve"
        else:
            guidance_count += 1
            
    if action == "approve":
        pass
        
    elif action == "correct_observation":
        new_obs = params.get("new_observation", current_obs)
        modified_obs = f"[Supervisor's Note: Observation purified/corrected by SupervisorAgent]\n{new_obs}"
        
    elif action == "provide_guidance":
        guidance_text = params.get("guidance", "")
        modified_obs = f"{current_obs}\n\n[Supervisor's Guidance Feedback]: {guidance_text}"
        
    elif action == "run_verification":
        task_query = params.get("task", "")
        verification_report = run_verification_subagent(task_query)
        modified_obs = f"{current_obs}\n\n{verification_report}"
        
    # Append the completed step to local history trace
    local_trace = state.get("local_trace", [])
    local_trace.append({
        "thought": state.get("current_thought", ""),
        "action": state.get("current_action", ""),
        "observation": modified_obs
    })
    
    return {
        "current_observation": modified_obs,
        "local_trace": local_trace,
        "guidance_count": guidance_count
    }
