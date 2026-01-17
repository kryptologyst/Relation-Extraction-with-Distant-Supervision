"""
Streamlit Web Interface for Relation Extraction

This module provides a user-friendly web interface for the relation extraction system.
"""

import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Dict, Any
import logging

# Import our modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.relation_extractor import ModernRelationExtractor, Relation
from src.data_generator import SyntheticDataGenerator
from src.config_manager import ConfigManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Relation Extraction with Distant Supervision",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .relation-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'extractor' not in st.session_state:
        st.session_state.extractor = None
    if 'config' not in st.session_state:
        st.session_state.config = None
    if 'extracted_relations' not in st.session_state:
        st.session_state.extracted_relations = []
    if 'synthetic_data' not in st.session_state:
        st.session_state.synthetic_data = []


def load_extractor():
    """Load the relation extractor."""
    try:
        with st.spinner("Loading relation extractor..."):
            config_manager = ConfigManager()
            config = config_manager.get_config()
            
            extractor = ModernRelationExtractor(
                spacy_model=config.model.spacy_model,
                transformer_model=config.model.transformer_model,
                device=config.model.device
            )
            
            st.session_state.extractor = extractor
            st.session_state.config = config
            st.success("Relation extractor loaded successfully!")
            return True
    except Exception as e:
        st.error(f"Error loading extractor: {e}")
        return False


def main():
    """Main application function."""
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🔗 Relation Extraction with Distant Supervision</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model settings
        st.subheader("Model Settings")
        spacy_model = st.selectbox(
            "SpaCy Model",
            ["en_core_web_sm", "en_core_web_md", "en_core_web_lg"],
            index=0
        )
        
        transformer_model = st.selectbox(
            "Transformer Model",
            [
                "facebook/bart-large-mnli",
                "microsoft/DialoGPT-medium",
                "distilbert-base-uncased"
            ],
            index=0
        )
        
        device = st.selectbox("Device", ["auto", "cpu", "cuda"], index=0)
        confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.1)
        
        # Extraction method
        st.subheader("Extraction Method")
        method = st.selectbox(
            "Method",
            ["rule_based", "zero_shot", "hybrid"],
            index=2,
            help="Choose the relation extraction method"
        )
        
        # Load extractor button
        if st.button("🔄 Load Extractor", type="primary"):
            load_extractor()
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Extract Relations", "📊 Data Generation", "📈 Analytics", "ℹ️ About"])
    
    with tab1:
        st.header("Text Analysis")
        
        if st.session_state.extractor is None:
            st.warning("Please load the relation extractor first using the sidebar.")
            return
        
        # Text input
        text_input = st.text_area(
            "Enter text to analyze:",
            value="Steve Jobs co-founded Apple in 1976. Bill Gates is the co-founder of Microsoft. Elon Musk founded Tesla and SpaceX.",
            height=150,
            help="Enter text containing entities and potential relationships"
        )
        
        col1, col2 = st.columns([1, 4])
        
        with col1:
            if st.button("🚀 Extract Relations", type="primary"):
                if text_input.strip():
                    with st.spinner("Extracting relations..."):
                        try:
                            relations = st.session_state.extractor.extract_relations(
                                text_input, method=method
                            )
                            st.session_state.extracted_relations = relations
                        except Exception as e:
                            st.error(f"Error extracting relations: {e}")
                else:
                    st.warning("Please enter some text to analyze.")
        
        with col2:
            st.info(f"Using method: **{method}** | Confidence threshold: **{confidence_threshold}**")
        
        # Display results
        if st.session_state.extracted_relations:
            st.header("📋 Extracted Relations")
            
            # Metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Relations", len(st.session_state.extracted_relations))
            
            with col2:
                avg_confidence = sum(r.confidence for r in st.session_state.extracted_relations) / len(st.session_state.extracted_relations)
                st.metric("Avg Confidence", f"{avg_confidence:.2f}")
            
            with col3:
                unique_predicates = len(set(r.predicate for r in st.session_state.extracted_relations))
                st.metric("Unique Relations", unique_predicates)
            
            with col4:
                high_conf = len([r for r in st.session_state.extracted_relations if r.confidence > confidence_threshold])
                st.metric("High Confidence", high_conf)
            
            # Relations display
            for i, relation in enumerate(st.session_state.extracted_relations):
                with st.expander(f"Relation {i+1}: {relation.subject.text} → {relation.predicate} → {relation.object.text}"):
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.write(f"**Subject:** {relation.subject.text} ({relation.subject.label})")
                        st.write(f"**Predicate:** {relation.predicate}")
                        st.write(f"**Object:** {relation.object.text} ({relation.object.label})")
                        st.write(f"**Context:** {relation.context}")
                    
                    with col2:
                        # Confidence bar
                        fig = go.Figure(go.Indicator(
                            mode = "gauge+number",
                            value = relation.confidence,
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            title = {'text': "Confidence"},
                            gauge = {
                                'axis': {'range': [None, 1]},
                                'bar': {'color': "darkblue"},
                                'steps': [
                                    {'range': [0, 0.5], 'color': "lightgray"},
                                    {'range': [0.5, 1], 'color': "gray"}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': confidence_threshold
                                }
                            }
                        ))
                        fig.update_layout(height=200)
                        st.plotly_chart(fig, use_container_width=True)
            
            # Export options
            st.subheader("📤 Export Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📄 Export as JSON"):
                    relations_dict = st.session_state.extractor.to_dict(st.session_state.extracted_relations)
                    json_str = json.dumps(relations_dict, indent=2)
                    st.download_button(
                        label="Download JSON",
                        data=json_str,
                        file_name="extracted_relations.json",
                        mime="application/json"
                    )
            
            with col2:
                if st.button("📊 Export as CSV"):
                    data = []
                    for relation in st.session_state.extracted_relations:
                        data.append({
                            'Subject': relation.subject.text,
                            'Subject_Type': relation.subject.label,
                            'Predicate': relation.predicate,
                            'Object': relation.object.text,
                            'Object_Type': relation.object.label,
                            'Confidence': relation.confidence,
                            'Context': relation.context
                        })
                    
                    df = pd.DataFrame(data)
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name="extracted_relations.csv",
                        mime="text/csv"
                    )
    
    with tab2:
        st.header("Synthetic Data Generation")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📊 Generate Dataset")
            
            num_samples = st.number_input("Number of samples", min_value=100, max_value=5000, value=1000)
            relations_per_sample = st.number_input("Relations per sample", min_value=1, max_value=5, value=2)
            
            if st.button("🎲 Generate Synthetic Data", type="primary"):
                with st.spinner("Generating synthetic data..."):
                    try:
                        generator = SyntheticDataGenerator()
                        relations = generator.generate_relation_data(num_samples, relations_per_sample)
                        st.session_state.synthetic_data = relations
                        st.success(f"Generated {len(relations)} synthetic relations!")
                    except Exception as e:
                        st.error(f"Error generating data: {e}")
        
        with col2:
            st.subheader("📈 Dataset Statistics")
            
            if st.session_state.synthetic_data:
                stats = SyntheticDataGenerator().get_statistics(st.session_state.synthetic_data)
                
                st.metric("Total Relations", stats['total_relations'])
                st.metric("Unique Subjects", stats['unique_subjects'])
                st.metric("Unique Objects", stats['unique_objects'])
                
                # Relation type distribution
                relation_counts = stats['relation_type_counts']
                if relation_counts:
                    fig = px.pie(
                        values=list(relation_counts.values()),
                        names=list(relation_counts.keys()),
                        title="Relation Type Distribution"
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        # Display sample data
        if st.session_state.synthetic_data:
            st.subheader("📋 Sample Data")
            
            # Show first 10 relations
            sample_data = st.session_state.synthetic_data[:10]
            
            for i, relation in enumerate(sample_data):
                st.write(f"**{i+1}.** {relation.sentence}")
                st.write(f"   → {relation.subject} ({relation.subject_type}) - {relation.predicate} - {relation.object} ({relation.object_type})")
                st.write("---")
            
            # Export synthetic data
            if st.button("💾 Save Dataset"):
                try:
                    generator = SyntheticDataGenerator()
                    output_file = generator.create_training_dataset(
                        len(st.session_state.synthetic_data),
                        "data/synthetic_dataset.json"
                    )
                    st.success(f"Dataset saved to {output_file}")
                except Exception as e:
                    st.error(f"Error saving dataset: {e}")
    
    with tab3:
        st.header("📈 Analytics Dashboard")
        
        if st.session_state.extracted_relations:
            # Relation type distribution
            relation_types = [r.predicate for r in st.session_state.extracted_relations]
            relation_counts = pd.Series(relation_types).value_counts()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.bar(
                    x=relation_counts.index,
                    y=relation_counts.values,
                    title="Relation Type Distribution",
                    labels={'x': 'Relation Type', 'y': 'Count'}
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.pie(
                    values=relation_counts.values,
                    names=relation_counts.index,
                    title="Relation Type Pie Chart"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Confidence distribution
            confidences = [r.confidence for r in st.session_state.extracted_relations]
            
            fig = px.histogram(
                x=confidences,
                nbins=20,
                title="Confidence Score Distribution",
                labels={'x': 'Confidence Score', 'y': 'Frequency'}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Entity type analysis
            entity_types = []
            for relation in st.session_state.extracted_relations:
                entity_types.extend([relation.subject.label, relation.object.label])
            
            entity_counts = pd.Series(entity_types).value_counts()
            
            fig = px.bar(
                x=entity_counts.index,
                y=entity_counts.values,
                title="Entity Type Distribution",
                labels={'x': 'Entity Type', 'y': 'Count'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.info("Extract some relations first to see analytics.")
    
    with tab4:
        st.header("ℹ️ About This Project")
        
        st.markdown("""
        ## Relation Extraction with Distant Supervision
        
        This application demonstrates modern techniques for extracting relationships between entities in text using distant supervision.
        
        ### Features
        
        - **Multiple Extraction Methods**: Rule-based, zero-shot, and hybrid approaches
        - **Modern NLP Models**: Integration with SpaCy and Hugging Face transformers
        - **Synthetic Data Generation**: Create training datasets automatically
        - **Interactive Visualization**: Real-time analytics and visualizations
        - **Export Capabilities**: Download results in JSON and CSV formats
        
        ### Methods
        
        1. **Rule-based**: Uses linguistic patterns and entity types
        2. **Zero-shot**: Leverages pre-trained transformer models
        3. **Hybrid**: Combines both approaches for better accuracy
        
        ### Technology Stack
        
        - **SpaCy**: Named Entity Recognition
        - **Transformers**: Hugging Face models for relation classification
        - **Streamlit**: Web interface
        - **Plotly**: Interactive visualizations
        - **Pandas**: Data manipulation
        
        ### Use Cases
        
        - Knowledge base construction
        - Information extraction from documents
        - Social network analysis
        - Business intelligence
        - Academic research
        
        ### Getting Started
        
        1. Load the relation extractor using the sidebar
        2. Enter text containing entities and relationships
        3. Choose your preferred extraction method
        4. Analyze the results and export if needed
        """)


if __name__ == "__main__":
    main()
