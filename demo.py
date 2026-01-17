#!/usr/bin/env python3
"""
Demo script for Relation Extraction with Distant Supervision

This script demonstrates the basic functionality of the modernized
relation extraction system.
"""

import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.relation_extractor import ModernRelationExtractor
from src.data_generator import SyntheticDataGenerator
from src.config_manager import ConfigManager


def main():
    """Main demo function."""
    print("🔗 Relation Extraction with Distant Supervision - Demo")
    print("=" * 60)
    
    try:
        # Initialize the relation extractor
        print("\n1. Initializing relation extractor...")
        extractor = ModernRelationExtractor()
        print("✅ Relation extractor initialized successfully!")
        
        # Sample text for demonstration
        sample_text = """
        Steve Jobs co-founded Apple in 1976 with Steve Wozniak and Ronald Wayne.
        Bill Gates is the co-founder of Microsoft Corporation.
        Elon Musk founded Tesla Motors and SpaceX.
        Tim Cook is the current CEO of Apple Inc.
        Apple is headquartered in Cupertino, California.
        """
        
        print(f"\n2. Analyzing sample text:")
        print(f"Text: {sample_text.strip()}")
        
        # Extract entities
        print("\n3. Extracting entities...")
        entities = extractor.extract_entities(sample_text)
        print(f"✅ Found {len(entities)} entities:")
        for entity in entities:
            print(f"   - {entity.text} ({entity.label})")
        
        # Extract relations using different methods
        methods = ["rule_based", "zero_shot", "hybrid"]
        
        for method in methods:
            print(f"\n4. Extracting relations using {method} method...")
            try:
                relations = extractor.extract_relations(sample_text, method=method)
                print(f"✅ Found {len(relations)} relations:")
                
                for i, relation in enumerate(relations, 1):
                    print(f"   {i}. {relation.subject.text} - {relation.predicate} - {relation.object.text}")
                    print(f"      Confidence: {relation.confidence:.2f}")
                
            except Exception as e:
                print(f"❌ Error with {method} method: {e}")
        
        # Demonstrate synthetic data generation
        print(f"\n5. Generating synthetic training data...")
        generator = SyntheticDataGenerator()
        synthetic_relations = generator.generate_relation_data(num_samples=10)
        
        print(f"✅ Generated {len(synthetic_relations)} synthetic relations:")
        for i, relation in enumerate(synthetic_relations[:5], 1):  # Show first 5
            print(f"   {i}. {relation.sentence}")
        
        # Show statistics
        stats = generator.get_statistics(synthetic_relations)
        print(f"\n📊 Dataset Statistics:")
        print(f"   Total relations: {stats['total_relations']}")
        print(f"   Relation types: {list(stats['relation_type_counts'].keys())}")
        
        # Configuration demonstration
        print(f"\n6. Configuration management...")
        config_manager = ConfigManager()
        config = config_manager.get_config()
        print(f"✅ Configuration loaded:")
        print(f"   SpaCy model: {config.model.spacy_model}")
        print(f"   Transformer model: {config.model.transformer_model}")
        print(f"   Confidence threshold: {config.model.confidence_threshold}")
        
        print(f"\n🎉 Demo completed successfully!")
        print(f"\nNext steps:")
        print(f"   - Run 'streamlit run web_app/app.py' for the web interface")
        print(f"   - Use 'python cli.py --help' for command-line options")
        print(f"   - Check the README.md for detailed usage instructions")
        
    except Exception as e:
        print(f"❌ Error during demo: {e}")
        print(f"\nTroubleshooting:")
        print(f"   - Make sure SpaCy model is installed: python -m spacy download en_core_web_sm")
        print(f"   - Check that all dependencies are installed: pip install -r requirements.txt")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
