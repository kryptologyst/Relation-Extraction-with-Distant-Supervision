"""
Modern Relation Extraction with Distant Supervision

This module provides state-of-the-art relation extraction capabilities using
transformers, distant supervision, and modern NLP techniques.
"""

import logging
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass
import json

import torch
import spacy
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    pipeline,
    AutoModel
)
from datasets import Dataset
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Entity:
    """Represents a named entity with its properties."""
    text: str
    label: str
    start: int
    end: int
    confidence: float = 1.0


@dataclass
class Relation:
    """Represents a relation between two entities."""
    subject: Entity
    predicate: str
    object: Entity
    confidence: float
    context: str = ""


class ModernRelationExtractor:
    """
    Modern relation extractor using transformers and distant supervision.
    
    This class provides multiple approaches for relation extraction:
    1. Rule-based extraction using SpaCy
    2. Transformer-based classification
    3. Zero-shot relation extraction
    4. Fine-tuned models for specific domains
    """
    
    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        transformer_model: str = "microsoft/DialoGPT-medium",
        device: str = "auto"
    ):
        """
        Initialize the relation extractor.
        
        Args:
            spacy_model: SpaCy model for NER
            transformer_model: Hugging Face model for relation classification
            device: Device to run models on ('cpu', 'cuda', 'auto')
        """
        self.device = self._get_device(device)
        self.spacy_model = spacy_model
        
        # Load SpaCy model
        try:
            self.nlp = spacy.load(spacy_model)
            logger.info(f"Loaded SpaCy model: {spacy_model}")
        except OSError:
            logger.error(f"SpaCy model {spacy_model} not found. Please install it.")
            raise
        
        # Initialize transformer components
        self.tokenizer = None
        self.model = None
        self.relation_pipeline = None
        
        # Relation templates for distant supervision
        self.relation_templates = {
            "founded": [
                "{subject} founded {object}",
                "{subject} is the founder of {object}",
                "{subject} established {object}"
            ],
            "works_for": [
                "{subject} works for {object}",
                "{subject} is employed by {object}",
                "{subject} is a {object} employee"
            ],
            "located_in": [
                "{subject} is located in {object}",
                "{subject} is based in {object}",
                "{subject} headquarters in {object}"
            ],
            "born_in": [
                "{subject} was born in {object}",
                "{subject} born in {object}",
                "{subject} birthplace is {object}"
            ]
        }
        
        # Initialize transformer pipeline
        self._initialize_transformer_pipeline(transformer_model)
    
    def _get_device(self, device: str) -> str:
        """Determine the best device to use."""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    
    def _initialize_transformer_pipeline(self, model_name: str) -> None:
        """Initialize the transformer pipeline for relation extraction."""
        try:
            # Use a zero-shot classification pipeline for relation extraction
            self.relation_pipeline = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=0 if self.device == "cuda" else -1
            )
            logger.info("Initialized transformer pipeline for relation extraction")
        except Exception as e:
            logger.warning(f"Could not initialize transformer pipeline: {e}")
            self.relation_pipeline = None
    
    def extract_entities(self, text: str) -> List[Entity]:
        """
        Extract named entities from text using SpaCy.
        
        Args:
            text: Input text to process
            
        Returns:
            List of Entity objects
        """
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            entity = Entity(
                text=ent.text,
                label=ent.label_,
                start=ent.start_char,
                end=ent.end_char,
                confidence=ent._.prob if hasattr(ent._, 'prob') else 1.0
            )
            entities.append(entity)
        
        return entities
    
    def extract_relations_rule_based(self, text: str) -> List[Relation]:
        """
        Extract relations using rule-based approach (original method enhanced).
        
        Args:
            text: Input text to process
            
        Returns:
            List of Relation objects
        """
        entities = self.extract_entities(text)
        relations = []
        
        # Enhanced rule-based relation extraction
        for i in range(len(entities) - 1):
            entity1, entity2 = entities[i], entities[i + 1]
            
            # Check for co-founder relationship
            if (entity1.label == "PERSON" and entity2.label == "ORG" and
                self._has_cofounder_context(text, entity1.text, entity2.text)):
                relations.append(Relation(
                    subject=entity1,
                    predicate="co-founded",
                    object=entity2,
                    confidence=0.8,
                    context=text
                ))
            
            # Check for founder relationship
            elif (entity1.label == "PERSON" and entity2.label == "ORG" and
                  self._has_founder_context(text, entity1.text, entity2.text)):
                relations.append(Relation(
                    subject=entity1,
                    predicate="founded",
                    object=entity2,
                    confidence=0.9,
                    context=text
                ))
            
            # Check for employment relationship
            elif (entity1.label == "PERSON" and entity2.label == "ORG" and
                  self._has_employment_context(text, entity1.text, entity2.text)):
                relations.append(Relation(
                    subject=entity1,
                    predicate="works_for",
                    object=entity2,
                    confidence=0.7,
                    context=text
                ))
        
        return relations
    
    def _has_cofounder_context(self, text: str, subject: str, obj: str) -> bool:
        """Check if text contains co-founder context."""
        cofounder_keywords = ["co-founded", "co-founder", "cofounded", "cofounder"]
        return any(keyword in text.lower() for keyword in cofounder_keywords)
    
    def _has_founder_context(self, text: str, subject: str, obj: str) -> bool:
        """Check if text contains founder context."""
        founder_keywords = ["founded", "founder", "established", "created"]
        return any(keyword in text.lower() for keyword in founder_keywords)
    
    def _has_employment_context(self, text: str, subject: str, obj: str) -> bool:
        """Check if text contains employment context."""
        employment_keywords = ["works for", "employed by", "employee", "ceo", "president"]
        return any(keyword in text.lower() for keyword in employment_keywords)
    
    def extract_relations_zero_shot(self, text: str) -> List[Relation]:
        """
        Extract relations using zero-shot classification.
        
        Args:
            text: Input text to process
            
        Returns:
            List of Relation objects
        """
        if not self.relation_pipeline:
            logger.warning("Transformer pipeline not available")
            return []
        
        entities = self.extract_entities(text)
        relations = []
        
        # Generate candidate relations
        relation_candidates = []
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                entity1, entity2 = entities[i], entities[j]
                
                # Create relation candidates
                candidates = [
                    f"{entity1.text} founded {entity2.text}",
                    f"{entity2.text} founded {entity1.text}",
                    f"{entity1.text} works for {entity2.text}",
                    f"{entity2.text} works for {entity1.text}",
                    f"{entity1.text} is located in {entity2.text}",
                    f"{entity2.text} is located in {entity1.text}"
                ]
                
                relation_candidates.extend(candidates)
        
        # Classify relations using zero-shot
        relation_labels = list(self.relation_templates.keys())
        
        for candidate in relation_candidates:
            try:
                result = self.relation_pipeline(
                    candidate,
                    candidate_labels=relation_labels
                )
                
                if result['scores'][0] > 0.5:  # Confidence threshold
                    # Parse the relation
                    words = candidate.split()
                    if len(words) >= 3:
                        subject_text = words[0]
                        predicate = result['labels'][0]
                        object_text = words[-1]
                        
                        # Find corresponding entities
                        subject_entity = next(
                            (e for e in entities if e.text == subject_text), None
                        )
                        object_entity = next(
                            (e for e in entities if e.text == object_text), None
                        )
                        
                        if subject_entity and object_entity:
                            relations.append(Relation(
                                subject=subject_entity,
                                predicate=predicate,
                                object=object_entity,
                                confidence=result['scores'][0],
                                context=text
                            ))
            except Exception as e:
                logger.warning(f"Error in zero-shot classification: {e}")
                continue
        
        return relations
    
    def extract_relations(self, text: str, method: str = "hybrid") -> List[Relation]:
        """
        Extract relations using specified method.
        
        Args:
            text: Input text to process
            method: Extraction method ('rule_based', 'zero_shot', 'hybrid')
            
        Returns:
            List of Relation objects
        """
        if method == "rule_based":
            return self.extract_relations_rule_based(text)
        elif method == "zero_shot":
            return self.extract_relations_zero_shot(text)
        elif method == "hybrid":
            # Combine both methods
            rule_relations = self.extract_relations_rule_based(text)
            zero_shot_relations = self.extract_relations_zero_shot(text)
            
            # Merge and deduplicate
            all_relations = rule_relations + zero_shot_relations
            return self._deduplicate_relations(all_relations)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _deduplicate_relations(self, relations: List[Relation]) -> List[Relation]:
        """Remove duplicate relations."""
        seen = set()
        unique_relations = []
        
        for relation in relations:
            key = (
                relation.subject.text,
                relation.predicate,
                relation.object.text
            )
            if key not in seen:
                seen.add(key)
                unique_relations.append(relation)
        
        return unique_relations
    
    def evaluate_relations(self, predictions: List[Relation], ground_truth: List[Relation]) -> Dict[str, Any]:
        """
        Evaluate relation extraction performance.
        
        Args:
            predictions: Predicted relations
            ground_truth: Ground truth relations
            
        Returns:
            Evaluation metrics
        """
        # Convert to comparable format
        pred_tuples = [(r.subject.text, r.predicate, r.object.text) for r in predictions]
        gt_tuples = [(r.subject.text, r.predicate, r.object.text) for r in ground_truth]
        
        # Calculate metrics
        correct = len(set(pred_tuples) & set(gt_tuples))
        precision = correct / len(pred_tuples) if pred_tuples else 0
        recall = correct / len(gt_tuples) if gt_tuples else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "correct_predictions": correct,
            "total_predictions": len(pred_tuples),
            "total_ground_truth": len(gt_tuples)
        }
    
    def to_dict(self, relations: List[Relation]) -> List[Dict[str, Any]]:
        """Convert relations to dictionary format for serialization."""
        return [
            {
                "subject": {
                    "text": r.subject.text,
                    "label": r.subject.label,
                    "start": r.subject.start,
                    "end": r.subject.end
                },
                "predicate": r.predicate,
                "object": {
                    "text": r.object.text,
                    "label": r.object.label,
                    "start": r.object.start,
                    "end": r.object.end
                },
                "confidence": r.confidence,
                "context": r.context
            }
            for r in relations
        ]
