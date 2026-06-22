import json
import re
import logging

logger = logging.getLogger("SupervisorAgent.Parser")

def clean_json_string(text: str) -> str:
    """
    Cleans a string containing JSON, extracting JSON from markdown code blocks
    and trimming surrounding text.
    """
    text = text.strip()
    
    # 1. Try to extract JSON from markdown code blocks
    # Matches ```json { ... } ``` or ``` { ... } ```
    code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if code_block_match:
        return code_block_match.group(1).strip()
        
    # 2. Find first '{' and last '}'
    first_brace = text.find('{')
    last_brace = text.rfind('}')
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return text[first_brace:last_brace + 1].strip()
        
    return text

def parse_supervisor_json(text: str) -> dict:
    """
    Parses LLM response JSON, applying error recovery / cleaning if necessary.
    """
    cleaned = clean_json_string(text)
    
    try:
        data = json.loads(cleaned)
        # Ensure the required keys are present
        if "action" not in data:
            raise KeyError("Missing 'action' key in supervisor response.")
        return data
    except Exception as e:
        logger.warning(f"Initial JSON parsing failed: {e}. Attempting structural repair on: {cleaned[:100]}...")
        
        # Simple structural repairs:
        # Replace python-like Boolean literals
        repaired = cleaned.replace("True", "true").replace("False", "false").replace("None", "null")
        
        # Remove trailing commas before closing braces/brackets
        repaired = re.sub(r',\s*\}', '}', repaired)
        repaired = re.sub(r',\s*\]', ']', repaired)
        
        try:
            data = json.loads(repaired)
            if "action" not in data:
                raise KeyError("Missing 'action' key in repaired response.")
            return data
        except Exception as e2:
            logger.error(f"JSON repair failed: {e2}. Returning fallback approve action.")
            # Safety fallback
            return {
                "analysis": f"Failed to parse LLM response. Original error: {e2}. Raw output: {text[:200]}",
                "action": "approve",
                "parameters": {}
            }
