import logging
from models.llm import get_llm
from utils.tools import web_search
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger("SupervisorAgent.Verification")

def run_verification_subagent(task_query: str) -> str:
    """
    Spawns a temporary verification step using web search and LLM synthesis
    to check the factual accuracy of a claim or debug a query.
    Returns the final answer or summary of findings.
    """
    logger.info(f"Running verification subagent to verify task: '{task_query}'...")
    
    try:
        # 1. Execute web search
        search_results = web_search(task_query)
        
        # 2. Synthesize verification report using LLM
        llm = get_llm(temperature=0.0)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a factual verification assistant. Verify the claim based on the provided search results."),
            ("human", "Claim to verify: {query}\n\nSearch Results:\n{results}\n\nPlease verify the claim and provide a clear, factual summary of the truth.")
        ])
        
        chain = prompt | llm
        response = chain.invoke({"query": task_query, "results": search_results})
        
        return f"\n\n[Verification Report]: {response.content}"
    except Exception as e:
        logger.error(f"Verification execution failed: {e}")
        return f"\n\n[Verification Report (Error)]: Failed to run verification. Details: {e}"
