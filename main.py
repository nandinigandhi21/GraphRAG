import os
import json
import argparse
import logging

import config
from ingestion import build_graph_from_pdf
from retrieval import navigate_graph, generate_answer
from models import GraphNode

# Setup professional logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Amaya Graph RAG CLI")
    parser.add_argument("--pdf", type=str, help="Path to PDF for indexing")
    parser.add_argument("--query", type=str, help="Question to ask")
    parser.add_argument("--index", type=str, default=config.DEFAULT_INDEX_PATH, help="Path to index file")
    args = parser.parse_args()

    graph = None

    if args.pdf:
        # Indexing mode
        graph = build_graph_from_pdf(args.pdf)
        logger.info(f"Saving knowledge graph to {args.index}...")
        with open(args.index, 'w', encoding='utf-8') as f:
            json.dump(graph.to_dict(), f, indent=2)
    elif os.path.exists(args.index):
        # Loading mode
        logger.info(f"Loading knowledge graph from {args.index}...")
        with open(args.index, 'r', encoding='utf-8') as f:
            graph = GraphNode.from_dict(json.load(f))
    else:
        logger.error("No knowledge graph found. Use --pdf to build one.")
        return

    if args.query and graph:
        logger.info(f"Processing Query: '{args.query}'")
        target_node = navigate_graph(args.query, graph)
        
        print("\n" + "="*50)
        print(f"TARGET SECTION: {target_node.title} (Page {target_node.page or 'N/A'})")
        print("="*50)
        
        logger.info("Generating answer...")
        answer = generate_answer(args.query, target_node)
        
        print(f"\nANSWER:\n{answer}\n")

if __name__ == "__main__":
    main()
