import os
import time
import logging
import gc
import fitz
import requests
from pathlib import Path
from typing import List, Optional, Callable, Dict, Any

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling_core.types.doc.base import ImageRefMode

from models import GraphNode
import config

logger = logging.getLogger("GraphIngestion")

class GraphIngestionEngine:
    """
    High-fidelity Graph Ingestion Engine aligned with Amaya's core ingestion pipeline.
    Uses batch processing for memory safety and preserves structural hierarchy.
    """
    
    def __init__(self, use_ocr: bool = config.USE_OCR, use_formula: bool = config.USE_FORMULA):
        self.pipeline_options = PdfPipelineOptions()
        self.pipeline_options.do_table_structure = True
        self.pipeline_options.table_structure_options.mode = config.TABLE_MODE
        self.pipeline_options.do_formula_enrichment = use_formula
        self.pipeline_options.generate_picture_images = True
        
        if use_ocr:
            self.pipeline_options.do_ocr = True
            self.pipeline_options.ocr_options = RapidOcrOptions()
        else:
            self.pipeline_options.do_ocr = False

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=self.pipeline_options)
            }
        )

    def _get_ollama_summary(self, text: str) -> str:
        """Generates a concise summary for structural navigation using local Ollama."""
        if not text.strip():
            return "Empty section."
        
        trimmed_text = text[:config.MAX_SUMMARY_INPUT_CHARS]
        prompt = (
            f"Summarize this document section in one concise sentence (max 30 words). "
            f"Identify the key topic for navigation. Content: {trimmed_text}"
        )
        
        payload = {"model": config.DEFAULT_MODEL, "prompt": prompt, "stream": False}
        
        try:
            response = requests.post(
                config.OLLAMA_BASE_URL, 
                json=payload, 
                timeout=config.TIMEOUT_SUMMARIZATION
            )
            if response.status_code == 200:
                return response.json().get("response", "").strip()
        except Exception as e:
            logger.warning(f"Summarization failed: {e}")
        
        return "Summary unavailable."

    def _save_assets(self, doc, job_dir, asset_offset):
        """Saves tables to CSV and images to disk, matching the original engine."""
        table_dir = job_dir / "tables"
        img_dir = job_dir / "images"
        for d in [table_dir, img_dir]: d.mkdir(parents=True, exist_ok=True)

        for i, table in enumerate(doc.tables):
            try:
                csv_path = table_dir / f"table_{asset_offset + i + 1:03d}.csv"
                table.export_to_dataframe().to_csv(csv_path, index=False)
            except Exception as e:
                logger.error(f"Failed to save table {i}: {e}")

        for i, element in enumerate(doc.pictures):
            try:
                if element.image:
                    img_name = f"image_{asset_offset + i + 1:03d}.png"
                    element.image.pil_image.save(img_dir / img_name)
            except Exception as e:
                logger.error(f"Failed to save image {i}: {e}")

    def process(self, pdf_path: str, status_callback: Optional[Callable[[str], None]] = None) -> GraphNode:
        """
        Processes PDF in a single pass and builds a persistent hierarchical Knowledge Graph.
        """
        pdf_path = Path(pdf_path)
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        job_id = f"graph_{pdf_path.stem}_{timestamp_str}"
        job_dir = config.OUTPUT_ROOT / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        root = GraphNode(title="Document Root", level=0)
        last_node_at_level = {0: root}
        current_node = root

        logger.info(f"Starting Single-Pass Graph Ingestion: {pdf_path.name}")
        if status_callback: status_callback("Converting PDF (Single Pass)...")

        # 1. Single-Pass Conversion
        conv_res = self.converter.convert(pdf_path)
        doc = conv_res.document
        
        # 2. Save All Assets (Tables/Images)
        if status_callback: status_callback("Extracting Assets & Tables...")
        self._save_assets(doc, job_dir, asset_offset=0)

        # 3. Build Tree Hierarchy
        if status_callback: status_callback("Mapping Document Structure...")
        for item, level in doc.iterate_items():
            label = str(item.label).lower()
            
            if any(k in label for k in ["header", "heading", "title"]):
                node_title = item.text if hasattr(item, 'text') else "Untitled Section"
                node_page = item.prov[0].page_no if (hasattr(item, 'prov') and item.prov) else None
                
                new_node = GraphNode(title=node_title, level=level, content="", page=node_page)
                
                # Find ancestor
                parent_level = level - 1
                while parent_level >= 0 and parent_level not in last_node_at_level:
                    parent_level -= 1
                
                parent = last_node_at_level.get(parent_level, root)
                parent.add_child(new_node)
                
                last_node_at_level[level] = new_node
                current_node = new_node
            else:
                if current_node != root:
                    text_content = doc.export_to_markdown(item)
                    # SAFETY SPLIT (For LLM Context Window)
                    if len(current_node.content) + len(text_content) > config.MAX_NODE_CONTENT_CHARS:
                        split_count = len(current_node.children) + 1
                        sub_node = GraphNode(
                            title=f"{current_node.title} (Part {split_count})",
                            level=current_node.level + 1,
                            content=text_content,
                            page=item.prov[0].page_no if (hasattr(item, 'prov') and item.prov) else current_node.page
                        )
                        current_node.add_child(sub_node)
                    else:
                        current_node.content += text_content + "\n\n"

        # 4. Recursive Summarization (Once whole tree is built)
        def recursive_summarize(node: GraphNode):
            if node != root and (node.content or node.children):
                logger.info(f"Summarizing: {node.title[:40]}...")
                summary_source = node.content if node.content else " ".join([c.title for c in node.children])
                node.summary = self._get_ollama_summary(summary_source)
            for child in node.children:
                recursive_summarize(child)

        if status_callback: status_callback("Generating Navigation Summaries...")
        recursive_summarize(root)
        
        logger.info("Graph Ingestion Complete.")
        return root

# Backward compatibility function for main.py/app.py
def build_graph_from_pdf(pdf_path: str, status_callback=None) -> GraphNode:
    engine = GraphIngestionEngine()
    return engine.process(pdf_path, status_callback=status_callback)
