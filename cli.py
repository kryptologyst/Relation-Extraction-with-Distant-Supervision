#!/usr/bin/env python3
"""
Command Line Interface for Relation Extraction with Distant Supervision

This module provides a command-line interface for the relation extraction system.
"""

import argparse
import json
import sys
import os
from typing import List, Dict, Any
import logging

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.relation_extractor import ModernRelationExtractor
from src.data_generator import SyntheticDataGenerator
from src.config_manager import ConfigManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def extract_relations_cli(args):
    """Extract relations from text using CLI."""
    try:
        # Initialize extractor
        extractor = ModernRelationExtractor(
            spacy_model=args.spacy_model,
            transformer_model=args.transformer_model,
            device=args.device
        )
        
        # Read input text
        if args.input_file:
            with open(args.input_file, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            text = args.text
        
        if not text.strip():
            logger.error("No text provided for analysis")
            return 1
        
        # Extract relations
        logger.info(f"Extracting relations using method: {args.method}")
        relations = extractor.extract_relations(text, method=args.method)
        
        # Display results
        print(f"\n📊 Extracted {len(relations)} relations:")
        print("=" * 50)
        
        for i, relation in enumerate(relations, 1):
            print(f"\n{i}. {relation.subject.text} - {relation.predicate} - {relation.object.text}")
            print(f"   Subject: {relation.subject.text} ({relation.subject.label})")
            print(f"   Predicate: {relation.predicate}")
            print(f"   Object: {relation.object.text} ({relation.object.label})")
            print(f"   Confidence: {relation.confidence:.2f}")
            print(f"   Context: {relation.context}")
        
        # Save results if requested
        if args.output:
            results = extractor.to_dict(relations)
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            logger.info(f"Results saved to {args.output}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error extracting relations: {e}")
        return 1


def generate_data_cli(args):
    """Generate synthetic data using CLI."""
    try:
        generator = SyntheticDataGenerator()
        
        logger.info(f"Generating {args.samples} synthetic relations...")
        relations = generator.generate_relation_data(
            num_samples=args.samples,
            relations_per_sample=args.relations_per_sample
        )
        
        # Get statistics
        stats = generator.get_statistics(relations)
        
        print(f"\n📊 Generated {len(relations)} synthetic relations:")
        print("=" * 50)
        print(f"Total relations: {stats['total_relations']}")
        print(f"Unique subjects: {stats['unique_subjects']}")
        print(f"Unique objects: {stats['unique_objects']}")
        print(f"\nRelation type distribution:")
        for rel_type, count in stats['relation_type_counts'].items():
            print(f"  {rel_type}: {count}")
        
        # Save dataset
        output_file = args.output or "data/synthetic_dataset.json"
        generator.create_training_dataset(len(relations), output_file)
        logger.info(f"Dataset saved to {output_file}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error generating data: {e}")
        return 1


def evaluate_cli(args):
    """Evaluate relation extraction performance."""
    try:
        extractor = ModernRelationExtractor()
        
        # Load ground truth
        with open(args.ground_truth, 'r', encoding='utf-8') as f:
            gt_data = json.load(f)
        
        # Load predictions
        with open(args.predictions, 'r', encoding='utf-8') as f:
            pred_data = json.load(f)
        
        # Convert to Relation objects
        gt_relations = []
        for item in gt_data:
            # Assuming ground truth format matches our Relation structure
            # This would need to be adapted based on actual format
            pass
        
        pred_relations = []
        for item in pred_data:
            # Similar conversion for predictions
            pass
        
        # Evaluate
        metrics = extractor.evaluate_relations(pred_relations, gt_relations)
        
        print(f"\n📈 Evaluation Results:")
        print("=" * 30)
        print(f"Precision: {metrics['precision']:.3f}")
        print(f"Recall: {metrics['recall']:.3f}")
        print(f"F1 Score: {metrics['f1_score']:.3f}")
        print(f"Correct predictions: {metrics['correct_predictions']}")
        print(f"Total predictions: {metrics['total_predictions']}")
        print(f"Total ground truth: {metrics['total_ground_truth']}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error evaluating: {e}")
        return 1


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Relation Extraction with Distant Supervision CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract relations from text
  python cli.py extract --text "Steve Jobs founded Apple in 1976."
  
  # Extract from file
  python cli.py extract --input-file input.txt --output results.json
  
  # Generate synthetic data
  python cli.py generate --samples 1000 --output data/training.json
  
  # Evaluate performance
  python cli.py evaluate --ground-truth gt.json --predictions pred.json
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Extract relations command
    extract_parser = subparsers.add_parser('extract', help='Extract relations from text')
    extract_parser.add_argument('--text', help='Input text to analyze')
    extract_parser.add_argument('--input-file', help='Input file path')
    extract_parser.add_argument('--output', help='Output file path')
    extract_parser.add_argument('--method', choices=['rule_based', 'zero_shot', 'hybrid'], 
                               default='hybrid', help='Extraction method')
    extract_parser.add_argument('--spacy-model', default='en_core_web_sm', 
                               help='SpaCy model to use')
    extract_parser.add_argument('--transformer-model', default='facebook/bart-large-mnli',
                               help='Transformer model to use')
    extract_parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], 
                               default='auto', help='Device to use')
    
    # Generate data command
    generate_parser = subparsers.add_parser('generate', help='Generate synthetic data')
    generate_parser.add_argument('--samples', type=int, default=1000,
                                help='Number of samples to generate')
    generate_parser.add_argument('--relations-per-sample', type=int, default=2,
                                help='Relations per sample')
    generate_parser.add_argument('--output', help='Output file path')
    
    # Evaluate command
    evaluate_parser = subparsers.add_parser('evaluate', help='Evaluate performance')
    evaluate_parser.add_argument('--ground-truth', required=True,
                               help='Ground truth file path')
    evaluate_parser.add_argument('--predictions', required=True,
                               help='Predictions file path')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # Execute command
    if args.command == 'extract':
        return extract_relations_cli(args)
    elif args.command == 'generate':
        return generate_data_cli(args)
    elif args.command == 'evaluate':
        return evaluate_cli(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
