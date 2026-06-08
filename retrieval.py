import requests
import logging
from typing import Set

from models import GraphNode
import config

logger = logging.getLogger(__name__)

def navigate_graph(query: str, current_node: GraphNode) -> GraphNode:
    """
    Recursively navigates the document tree using LLM reasoning to locate 
    the most relevant content node.
    """
    
    if not current_node.children:
        logger.info(f"Target found: {current_node.title}")
        return current_node
    
    options = ""
    for i, child in enumerate(current_node.children):
        options += f"[{i}] Section: {child.title}\nSummary: {child.summary}\n\n"
    
    prompt = (
        f"Task: Identify the most relevant sub-section for the query.\n"
        f"Query: '{query}'\n"
        f"Current Scope: '{current_node.title}'\n\n"
        f"Available Sub-sections:\n{options}\n"
        f"Instruction: Return ONLY the index number of the best section."
    )
    
    payload = {
        "model": config.DEFAULT_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0}
    }
    
    try:
        response = requests.post(
            config.OLLAMA_BASE_URL, 
            json=payload, 
            timeout=config.TIMEOUT_NAVIGATION
        )
        if response.status_code == 200:
            raw_res = response.json().get("response", "").strip()
            
            # Parse index number
            choice_str = "".join(filter(str.isdigit, raw_res))
            if choice_str:
                choice = int(choice_str)
                if 0 <= choice < len(current_node.children):
                    selected = current_node.children[choice]
                    logger.info(f"LLM branched to: {selected.title}")
                    return navigate_graph(query, selected)
            
            # Fallback 1: Keyword-based selection
            logger.warning("LLM reasoning failed to return index. Falling back to keyword match.")
            query_words: Set[str] = set(query.lower().split())
            best_child = current_node.children[0]
            max_overlap = -1
            
            for child in current_node.children:
                overlap = len(query_words.intersection(set(child.title.lower().split())))
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_child = child
            
            if max_overlap > 0:
                return navigate_graph(query, best_child)

    except Exception as e:
        logger.error(f"Navigation error: {e}")
    
    # Fallback 2: Default to the first child if all else fails
    return current_node.children[0] if current_node.children else current_node

def generate_answer(query: str, context_node: GraphNode) -> str:
    """
    Generates a final answer based on the context of the retrieved GraphNode.
    """
    
    prompt = (
        f"Context from section '{context_node.title}':\n"
        f"--- START CONTEXT ---\n{context_node.content}\n--- END CONTEXT ---\n\n"
        f"Question: {query}\n"
        f"Provide a comprehensive answer based only on the provided context."
    )
    
    payload = {
        "model": config.DEFAULT_MODEL,
        "prompt": prompt,
        "stream": False
    }
    
    try:
        response = requests.post(
            config.OLLAMA_BASE_URL, 
            json=payload, 
            timeout=config.TIMEOUT_GENERATION
        )
        if response.status_code == 200:
            return response.json().get("response", "").strip()
    except Exception as e:
        return f"Error during synthesis: {e}"
    
    return "Generation failed."
