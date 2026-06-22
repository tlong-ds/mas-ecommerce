import logging
from typing import List, Dict, Any
import config

logger = logging.getLogger("SupervisorAgent.Filter")

def check_subagent_completion(observation: str) -> bool:
    """
    Check if the observation contains a sub-agent's final report summary.
    """
    return "<summary_of_work>" in observation

def check_error_occurrence(error: Any) -> bool:
    """
    Check if the step resulted in a critical error.
    """
    if error is not None:
        error_msg = str(error).lower()
        # Defensive check to skip non-critical issues that the agent can self-correct
        non_critical_patterns = ["rate limit", "temporarily unavailable", "try again later"]
        if any(pat in error_msg for pat in non_critical_patterns):
            return False
        return True
    return False

def check_inefficient_behavior(trace: List[Dict[str, Any]]) -> bool:
    """
    Check for loops or excessive step count.
    Trace list contains dicts with keys: 'thought', 'action', 'observation'.
    """
    if not trace:
        return False
        
    # 1. Step Count limit check
    if len(trace) >= config.TAU_STEP:
        logger.info(f"Execution trace length {len(trace)} exceeds threshold {config.TAU_STEP}.")
        return True
        
    # 2. Hard loop check (identical thought/action/observation in consecutive steps)
    if len(trace) >= config.TAU_LOOP:
        recent_steps = trace[-config.TAU_LOOP:]
        actions = []
        observations = []
        for step in recent_steps:
            action_str = str(step.get("action", ""))
            obs_str = str(step.get("observation", ""))
            actions.append(action_str)
            observations.append(obs_str)
            
        if len(set(actions)) == 1 and len(set(observations)) == 1:
            logger.info("Identical consecutive actions and observations detected (loop).")
            return True
            
    return False

def check_excessive_observation_length(observation: str) -> bool:
    """
    Check if observation length exceeds TAU_LEN limit.
    """
    return len(observation) > config.TAU_LEN

def evaluate_filter(observation: str, error: Any, trace: List[Dict[str, Any]], supervised: bool = True) -> str:
    """
    Evaluates the prioritized filter conditions:
    1. Sub-agent Completion
    2. Error Occurrence
    3. Inefficient Behavior
    4. Excessive Length
    
    If supervised is False, returns None (bypasses supervisor).
    """
    if not supervised:
        return None
        
    obs_str = str(observation or "")
    
    if check_subagent_completion(obs_str):
        return "subagent_completion"
        
    if check_error_occurrence(error):
        return "error_occurrence"
        
    if check_inefficient_behavior(trace):
        return "inefficient_behavior"
        
    if check_excessive_observation_length(obs_str):
        return "excessive_observation_length"
        
    return None
