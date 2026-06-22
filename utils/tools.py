import multiprocessing
import sys
import io
import logging
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_community.tools import DuckDuckGoSearchRun

logger = logging.getLogger("SupervisorAgent.Tools")

def web_search(query: str) -> str:
    """
    Performs a web search using DuckDuckGo search.
    """
    try:
        wrapper = DuckDuckGoSearchAPIWrapper(region="us-en")
        search = DuckDuckGoSearchRun(api_wrapper=wrapper)
        return search.run(query)
    except Exception as e:
        logger.error(f"Web search tool failed: {e}")
        return f"Error executing web search: {e}"

def execute_python_in_sandbox(code: str, result_queue: multiprocessing.Queue):
    """
    Worker function to execute python code and capture standard output/exceptions.
    """
    # Redirect stdout and stderr
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = buffer_stdout = io.StringIO()
    sys.stderr = buffer_stderr = io.StringIO()
    
    success = True
    output = ""
    
    try:
        # Create isolated execution dict
        exec_globals = {}
        exec(code, exec_globals)
        output = buffer_stdout.getvalue()
    except Exception as e:
        success = False
        output = f"{buffer_stdout.getvalue()}\nTraceback/Exception: {e}"
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        
    result_queue.put((success, output))

def python_interpreter(code: str, timeout: float = 5.0) -> str:
    """
    Executes Python code in a sandboxed, timeout-safe process.
    Captures stdout/stderr and returns it.
    """
    result_queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=execute_python_in_sandbox, args=(code, result_queue))
    process.start()
    process.join(timeout)
    
    if process.is_alive():
        process.terminate()
        process.join()
        return "Error: Execution timed out (infinite loop or slow resource access)."
        
    if not result_queue.empty():
        success, output = result_queue.get()
        return output
        
    return "Error: Python execution terminated without output."
