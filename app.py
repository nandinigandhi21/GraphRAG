import streamlit as st
import os
import json
import logging

import config
from ingestion import build_graph_from_pdf
from retrieval import navigate_graph, generate_answer
from models import GraphNode

# Configure UI
st.set_page_config(
    page_title="Amaya Professional | Graph RAG",
    page_icon="📂",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    .stExpander {
        border: 1px solid #dee2e6;
        border-radius: 5px;
        background-color: white;
    }
    </style>
    """, unsafe_allow_html=True)

def main():
    st.title("📂 Amaya: Structural Graph RAG")
    st.subheader("Enterprise-Grade Vectorless Reasoning")
    st.markdown("---")

    # --- SIDEBAR ---
    with st.sidebar:
        st.header("⚙️ Collection Management")
        
        # List existing collections
        existing_indices = [f.replace(".json", "") for f in os.listdir(config.INDICES_DIR) if f.endswith(".json")]
        
        collection_mode = st.radio("Mode", ["Load Existing", "Create New"])
        
        selected_collection = ""
        if collection_mode == "Load Existing":
            selected_collection = st.selectbox("Select Collection", existing_indices if existing_indices else ["No collections found"])
            index_path = os.path.join(config.INDICES_DIR, f"{selected_collection}.json")
        else:
            new_name = st.text_input("New Collection Name", placeholder="e.g., amaya_research")
            index_path = os.path.join(config.INDICES_DIR, f"{new_name}.json") if new_name else ""
            
            st.markdown("---")
            st.header("📥 Document Ingestion")
            uploaded_file = st.file_uploader("Upload PDF", type="pdf")
            
            if st.button("Build Knowledge Graph") and uploaded_file and new_name:
                with open(config.TEMP_PDF_PATH, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    status_text.text("Ingesting & Safety-Splitting Large Document...")
                    progress_bar.progress(20)
                    
                    graph = build_graph_from_pdf(config.TEMP_PDF_PATH)
                    
                    status_text.text("Saving Persistent Collection...")
                    progress_bar.progress(90)
                    
                    with open(index_path, "w", encoding='utf-8') as f:
                        json.dump(graph.to_dict(), f, indent=2)
                    
                    progress_bar.progress(100)
                    status_text.text("Success!")
                    st.success(f"Collection '{new_name}' Ready.")
                    st.rerun() # Refresh to show in 'Load Existing'
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    # --- MAIN UI ---
    if index_path and os.path.exists(index_path):
        try:
            with open(index_path, 'r', encoding='utf-8') as f:
                graph = GraphNode.from_dict(json.load(f))
        except Exception as e:
            st.error(f"Failed to load index: {e}")
            return

        query = st.text_input("Enter your research question:", placeholder="e.g., What are the system latency results?")
        
        if query:
            col_nav, col_ans = st.columns([1, 1.5])
            
            with col_nav:
                st.subheader("🧭 Reasoning Path")
                trace = []
                
                def tracked_navigation(q, node):
                    trace.append(node)
                    if not node.children:
                        return node
                    return navigate_graph(q, node)

                with st.status("Agent navigating graph nodes...", expanded=True) as status:
                    target_node = tracked_navigation(query, graph)
                    status.update(label="Navigation Complete", state="complete")
                
                # Display Breadcrumbs
                for i, node in enumerate(trace):
                    st.markdown(f"**Step {i+1}:** {node.title}")
                    if i < len(trace) - 1:
                        st.markdown("↓")

            with col_ans:
                st.subheader("💡 Analysis Result")
                with st.spinner("Synthesizing answer from graph context..."):
                    answer = generate_answer(query, target_node)
                
                st.markdown(f"> {answer}")
                
                with st.expander("📄 Evidence Context"):
                    st.info(f"Source: {target_node.title} (Page {target_node.page or 'N/A'})")
                    st.markdown(target_node.content)
    else:
        st.info("👋 Welcome! Please build or load a Knowledge Graph in the sidebar to start querying.")

if __name__ == "__main__":
    main()
