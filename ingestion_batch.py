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
import config_batch as config # Uses the batch-specific config

logger = logging.getLogger("GraphIngestionBatch")

class GraphIngestionEngineBatch:
    """
    Memory-safe Graph Ingestion Engine using Page Batching.
    Designed for extremely large documents (250+ pages) on consumer hardware.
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
        if not text.strip(): return "Empty section."
        trimmed_text = text[:config.MAX_SUMMARY_INPUT_CHARS]
        prompt = (f"Summarize this document section in one concise sentence (max 30 words). "
                  f"Identify the key topic for navigation. Content: {trimmed_text}")
        
        try:
            response = requests.post(config.OLLAMA_BASE_URL, 
                                     json={"model": config.DEFAULT_MODEL, "prompt": prompt, "stream": False}, 
                                     timeout=config.TIMEOUT_SUMMARIZATION)
            return response.json().get("response", "").strip()
        except Exception as e:
            logger.warning(f"Summarization failed: {e}")
        return "Summary unavailable."

    def _save_assets(self, doc, job_dir, asset_offset):
        table_dir = job_dir / "tables"
        img_dir = job_dir / "images"
        for d in [table_dir, img_dir]: d.mkdir(parents=True, exist_ok=True)

        for i, table in enumerate(doc.tables):
            try:
                csv_path = table_dir / f"table_{asset_offset + i + 1:03d}.csv"
                table.export_to_dataframe().to_csv(csv_path, index=False)
            except Exception as e: logger.error(f"Failed table {i}: {e}")

        for i, element in enumerate(doc.pictures):
            try:
                if element.image:
                    img_name = f"image_{asset_offset + i + 1:03d}.png"
                    element.image.pil_image.save(img_dir / img_name)
            except Exception as e: logger.error(f"Failed image {i}: {e}")

    def process(self, pdf_path: str, status_callback: Optional[Callable[[str], None]] = None) -> GraphNode:
        pdf_path = Path(pdf_path)
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        job_id = f"batch_graph_{pdf_path.stem}_{timestamp_str}"
        job_dir = config.OUTPUT_ROOT / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        root = GraphNode(title="Document Root", level=0)
        last_node_at_level = {0: root}
        current_node = root
        asset_count = 0

        with fitz.open(pdf_path) as pdf_doc:
            total_pages = len(pdf_doc)

        logger.info(f"Starting Batch Graph Ingestion: {pdf_path.name} ({total_pages} pages)")

        for batch_start in range(1, total_pages + 1, config.BATCH_SIZE):
            batch_end = min(batch_start + config.BATCH_SIZE - 1, total_pages)
            msg = f"Processing Batch: Pages {batch_start}-{batch_end} of {total_pages}..."
            if status_callback: status_callback(msg)
            
            conv_res = self.converter.convert(pdf_path, page_range=(batch_start, batch_end))
            doc = conv_res.document
            
            self._save_assets(doc, job_dir, asset_count)
            asset_count += len(doc.tables) + len(doc.pictures)

            for item, level in doc.iterate_items():
                label = str(item.label).lower()
                if any(k in label for k in ["header", "heading", "title"]):
                    node_title = item.text if hasattr(item, 'text') else "Untitled Section"
                    new_node = GraphNode(title=node_title, level=level, content="", 
                                         page=item.prov[0].page_no if (hasattr(item, 'prov') and item.prov) else None)
                    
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
                        if len(current_node.content) + len(text_content) > config.MAX_NODE_CONTENT_CHARS:
                            split_count = len(current_node.children) + 1
                            sub_node = GraphNode(title=f"{current_node.title} (Part {split_count})",
                                                 level=current_node.level + 1, content=text_content,
                                                 page=item.prov[0].page_no if (hasattr(item, 'prov') and item.prov) else current_node.page)
                            current_node.add_child(sub_node)
                        else:
                            current_node.content += text_content + "\n\n"

            del conv_res
            del doc
            gc.collect()

        def recursive_summarize(node: GraphNode):
            if node != root and (node.content or node.children):
                logger.info(f"Summarizing: {node.title[:40]}...")
                summary_source = node.content if node.content else " ".join([c.title for c in node.children])
                node.summary = self._get_ollama_summary(summary_source)
            for child in node.children: recursive_summarize(child)

        if status_callback: status_callback("Generating Navigation Summaries...")
        recursive_summarize(root)
        return root

def build_graph_from_pdf_batch(pdf_path: str, status_callback=None) -> GraphNode:
    engine = GraphIngestionEngineBatch()
    return engine.process(pdf_path, status_callback=status_callback)
