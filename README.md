# Standalone Graph RAG (Vectorless)

This is a clean-room implementation of a Graph-based Retrieval-Augmented Generation system designed for offline, air-gapped environments.

## Core Features
- **Vectorless Retrieval:** Uses LLM reasoning over a structural tree instead of vector similarity.
- **Hierarchical Ingestion:** Uses IBM Docling to preserve document structure (H1, H2, H3, etc.).
- **Local-Only:** Powered by Ollama and offline Docling configurations.
- **Traceability:** Tracks exact section provenance and page numbers.

## Directory Structure
- `models.py`: Defines the `GraphNode` tree structure.
- `ingestion.py`: Handles PDF parsing and recursive section summarization.
- `retrieval.py`: Implements the recursive reasoning agent for tree navigation.
- `main.py`: CLI for indexing and querying.

## How to Run
1. Ensure Ollama is running with `qwen2.5:3b`.
2. Activate your Docling-enabled environment.
3. Run the following to index a PDF and ask a question:
   ```bash
   python -m amaya_graph_rag.main --pdf "path/to/your.pdf" --query "your question"
   ```
4. For subsequent queries, the index is saved as `graph_index.json` to skip re-indexing.
