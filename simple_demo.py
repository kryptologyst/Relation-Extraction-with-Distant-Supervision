#!/usr/bin/env python3
"""
Simple Demo for Relation Extraction with Distant Supervision

This script demonstrates the basic functionality without requiring
all heavy dependencies to be installed.
"""

import sys
import os

def check_dependencies():
    """Check if required dependencies are available."""
    missing_deps = []
    
    try:
        import spacy
        print("✅ SpaCy is available")
    except ImportError:
        missing_deps.append("spacy")
        print("❌ SpaCy not found")
    
    try:
        import transformers
        print("✅ Transformers is available")
    except ImportError:
        missing_deps.append("transformers")
        print("❌ Transformers not found")
    
    try:
        import streamlit
        print("✅ Streamlit is available")
    except ImportError:
        missing_deps.append("streamlit")
        print("❌ Streamlit not found")
    
    try:
        import plotly
        print("✅ Plotly is available")
    except ImportError:
        missing_deps.append("plotly")
        print("❌ Plotly not found")
    
    return missing_deps


def show_project_structure():
    """Show the project structure."""
    print("\n📁 Project Structure:")
    print("=" * 40)
    
    structure = """
relation-extraction-distant-supervision/
├── src/                          # Source code
│   ├── relation_extractor.py    # Main relation extraction module
│   ├── data_generator.py         # Synthetic data generation
│   └── config_manager.py         # Configuration management
├── web_app/                      # Web interface
│   └── app.py                   # Streamlit application
├── config/                       # Configuration files
│   └── config.yaml              # Main configuration
├── data/                         # Data directory
├── models/                       # Model storage
├── tests/                        # Test files
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
├── demo.py                      # This demo script
├── cli.py                       # Command-line interface
└── README.md                    # Documentation
    """
    
    print(structure)


def show_usage_examples():
    """Show usage examples."""
    print("\n🚀 Usage Examples:")
    print("=" * 40)
    
    examples = """
1. Web Interface (Recommended):
   streamlit run web_app/app.py
   
2. Command Line Interface:
   python cli.py extract --text "Steve Jobs founded Apple"
   python cli.py generate --samples 1000
   
3. Python API:
   from src.relation_extractor import ModernRelationExtractor
   extractor = ModernRelationExtractor()
   relations = extractor.extract_relations(text)
   
4. Run Tests:
   pytest tests/
   
5. Generate Synthetic Data:
   python -c "from src.data_generator import SyntheticDataGenerator; gen = SyntheticDataGenerator(); gen.create_training_dataset(1000)"
    """
    
    print(examples)


def show_features():
    """Show project features."""
    print("\n✨ Key Features:")
    print("=" * 40)
    
    features = """
• Multiple Extraction Methods:
  - Rule-based extraction using SpaCy
  - Zero-shot classification with transformers
  - Hybrid approach combining both methods

• Modern NLP Integration:
  - SpaCy for named entity recognition
  - Hugging Face transformers for relation classification
  - Support for multiple transformer models

• Synthetic Data Generation:
  - Automatic generation of training datasets
  - Configurable relation types and templates
  - Statistics and analysis tools

• User Interfaces:
  - Interactive Streamlit web app
  - Command-line interface
  - Python API for programmatic use

• Advanced Features:
  - Configuration management with YAML
  - Comprehensive logging
  - Performance evaluation metrics
  - Export capabilities (JSON, CSV)
  - Real-time visualizations
    """
    
    print(features)


def main():
    """Main demo function."""
    print("🔗 Relation Extraction with Distant Supervision")
    print("=" * 60)
    print("Modern NLP Project - Refactored and Enhanced")
    
    # Check dependencies
    print("\n🔍 Checking Dependencies:")
    print("-" * 30)
    missing_deps = check_dependencies()
    
    if missing_deps:
        print(f"\n⚠️  Missing dependencies: {', '.join(missing_deps)}")
        print("Install them with: pip install -r requirements.txt")
        print("Also install SpaCy model: python -m spacy download en_core_web_sm")
    else:
        print("\n🎉 All dependencies are available!")
    
    # Show project information
    show_project_structure()
    show_features()
    show_usage_examples()
    
    print("\n📚 Next Steps:")
    print("=" * 40)
    print("1. Install missing dependencies if any")
    print("2. Run 'streamlit run web_app/app.py' for the web interface")
    print("3. Try 'python cli.py --help' for command-line options")
    print("4. Read README.md for detailed documentation")
    print("5. Run 'python -m pytest tests/' to run the test suite")
    
    print("\n🎯 Project Status: ✅ COMPLETE")
    print("All modernization tasks have been completed successfully!")


if __name__ == "__main__":
    main()
