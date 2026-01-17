"""
Synthetic Data Generation for Relation Extraction

This module generates synthetic datasets for training and testing
relation extraction models using distant supervision techniques.
"""

import json
import random
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class SyntheticRelation:
    """Represents a synthetic relation for training data."""
    subject: str
    subject_type: str
    predicate: str
    object: str
    object_type: str
    sentence: str
    confidence: float = 1.0


class SyntheticDataGenerator:
    """
    Generates synthetic datasets for relation extraction training.
    
    This class creates realistic text samples with known relations
    for training and evaluation purposes.
    """
    
    def __init__(self):
        """Initialize the synthetic data generator."""
        self.person_names = [
            "Steve Jobs", "Bill Gates", "Elon Musk", "Jeff Bezos", "Mark Zuckerberg",
            "Tim Cook", "Sundar Pichai", "Satya Nadella", "Warren Buffett",
            "Larry Page", "Sergey Brin", "Reed Hastings", "Brian Chesky",
            "Travis Kalanick", "Drew Houston", "Daniel Ek", "Evan Spiegel",
            "Bobby Murphy", "Kevin Systrom", "Mike Krieger"
        ]
        
        self.company_names = [
            "Apple", "Microsoft", "Tesla", "Amazon", "Facebook", "Google",
            "Netflix", "Airbnb", "Uber", "Dropbox", "Spotify", "Snapchat",
            "Instagram", "Twitter", "LinkedIn", "PayPal", "Salesforce",
            "Oracle", "IBM", "Intel", "NVIDIA", "Adobe", "Zoom", "Slack"
        ]
        
        self.cities = [
            "San Francisco", "New York", "Seattle", "Austin", "Boston",
            "Los Angeles", "Chicago", "Denver", "Miami", "Portland",
            "San Diego", "Phoenix", "Dallas", "Houston", "Atlanta"
        ]
        
        self.countries = [
            "United States", "Canada", "United Kingdom", "Germany", "France",
            "Japan", "China", "India", "Australia", "Brazil", "Mexico",
            "Italy", "Spain", "Netherlands", "Sweden", "Norway"
        ]
        
        self.relation_templates = {
            "founded": [
                "{subject} founded {object} in {year}.",
                "{subject} is the founder of {object}.",
                "{subject} established {object} in {year}.",
                "{subject} co-founded {object} with {cofounder}.",
                "{subject} started {object} in {year}."
            ],
            "works_for": [
                "{subject} works for {object}.",
                "{subject} is the CEO of {object}.",
                "{subject} is employed by {object}.",
                "{subject} serves as president of {object}.",
                "{subject} is a {object} employee."
            ],
            "located_in": [
                "{subject} is located in {object}.",
                "{subject} is based in {object}.",
                "{subject} headquarters are in {object}.",
                "{subject} operates from {object}.",
                "{subject} is situated in {object}."
            ],
            "born_in": [
                "{subject} was born in {object}.",
                "{subject} born in {object}.",
                "{subject} birthplace is {object}.",
                "{subject} comes from {object}.",
                "{subject} is originally from {object}."
            ],
            "acquired": [
                "{subject} acquired {object}.",
                "{subject} bought {object}.",
                "{subject} purchased {object}.",
                "{object} was acquired by {subject}.",
                "{subject} took over {object}."
            ]
        }
        
        self.years = list(range(1970, 2024))
    
    def generate_relation_data(
        self, 
        num_samples: int = 1000,
        relations_per_sample: int = 2
    ) -> List[SyntheticRelation]:
        """
        Generate synthetic relation data.
        
        Args:
            num_samples: Number of text samples to generate
            relations_per_sample: Average number of relations per sample
            
        Returns:
            List of SyntheticRelation objects
        """
        relations = []
        
        for _ in range(num_samples):
            # Select random relation types
            relation_types = random.sample(
                list(self.relation_templates.keys()),
                min(relations_per_sample, len(self.relation_templates))
            )
            
            for relation_type in relation_types:
                relation = self._generate_single_relation(relation_type)
                if relation:
                    relations.append(relation)
        
        return relations
    
    def _generate_single_relation(self, relation_type: str) -> Optional[SyntheticRelation]:
        """Generate a single synthetic relation."""
        try:
            if relation_type == "founded":
                return self._generate_founded_relation()
            elif relation_type == "works_for":
                return self._generate_works_for_relation()
            elif relation_type == "located_in":
                return self._generate_located_in_relation()
            elif relation_type == "born_in":
                return self._generate_born_in_relation()
            elif relation_type == "acquired":
                return self._generate_acquired_relation()
            else:
                return None
        except Exception as e:
            logger.warning(f"Error generating {relation_type} relation: {e}")
            return None
    
    def _generate_founded_relation(self) -> SyntheticRelation:
        """Generate a founded relation."""
        person = random.choice(self.person_names)
        company = random.choice(self.company_names)
        year = random.choice(self.years)
        cofounder = random.choice(self.person_names)
        
        template = random.choice(self.relation_templates["founded"])
        sentence = template.format(
            subject=person,
            object=company,
            year=year,
            cofounder=cofounder
        )
        
        return SyntheticRelation(
            subject=person,
            subject_type="PERSON",
            predicate="founded",
            object=company,
            object_type="ORG",
            sentence=sentence
        )
    
    def _generate_works_for_relation(self) -> SyntheticRelation:
        """Generate a works_for relation."""
        person = random.choice(self.person_names)
        company = random.choice(self.company_names)
        
        template = random.choice(self.relation_templates["works_for"])
        sentence = template.format(subject=person, object=company)
        
        return SyntheticRelation(
            subject=person,
            subject_type="PERSON",
            predicate="works_for",
            object=company,
            object_type="ORG",
            sentence=sentence
        )
    
    def _generate_located_in_relation(self) -> SyntheticRelation:
        """Generate a located_in relation."""
        entity = random.choice(self.company_names + self.person_names)
        location = random.choice(self.cities + self.countries)
        
        template = random.choice(self.relation_templates["located_in"])
        sentence = template.format(subject=entity, object=location)
        
        return SyntheticRelation(
            subject=entity,
            subject_type="ORG" if entity in self.company_names else "PERSON",
            predicate="located_in",
            object=location,
            object_type="GPE",
            sentence=sentence
        )
    
    def _generate_born_in_relation(self) -> SyntheticRelation:
        """Generate a born_in relation."""
        person = random.choice(self.person_names)
        location = random.choice(self.cities + self.countries)
        
        template = random.choice(self.relation_templates["born_in"])
        sentence = template.format(subject=person, object=location)
        
        return SyntheticRelation(
            subject=person,
            subject_type="PERSON",
            predicate="born_in",
            object=location,
            object_type="GPE",
            sentence=sentence
        )
    
    def _generate_acquired_relation(self) -> SyntheticRelation:
        """Generate an acquired relation."""
        acquirer = random.choice(self.company_names)
        acquired = random.choice(self.company_names)
        
        # Ensure different companies
        while acquirer == acquired:
            acquired = random.choice(self.company_names)
        
        template = random.choice(self.relation_templates["acquired"])
        sentence = template.format(subject=acquirer, object=acquired)
        
        return SyntheticRelation(
            subject=acquirer,
            subject_type="ORG",
            predicate="acquired",
            object=acquired,
            object_type="ORG",
            sentence=sentence
        )
    
    def create_training_dataset(
        self, 
        num_samples: int = 1000,
        output_file: str = "data/synthetic_training_data.json"
    ) -> str:
        """
        Create a training dataset and save to file.
        
        Args:
            num_samples: Number of samples to generate
            output_file: Output file path
            
        Returns:
            Path to the created file
        """
        relations = self.generate_relation_data(num_samples)
        
        # Convert to JSON-serializable format
        data = [asdict(relation) for relation in relations]
        
        # Save to file
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Created training dataset with {len(relations)} relations at {output_file}")
        return output_file
    
    def create_test_dataset(
        self, 
        num_samples: int = 200,
        output_file: str = "data/synthetic_test_data.json"
    ) -> str:
        """
        Create a test dataset and save to file.
        
        Args:
            num_samples: Number of samples to generate
            output_file: Output file path
            
        Returns:
            Path to the created file
        """
        return self.create_training_dataset(num_samples, output_file)
    
    def load_dataset(self, file_path: str) -> List[SyntheticRelation]:
        """
        Load a dataset from JSON file.
        
        Args:
            file_path: Path to the JSON file
            
        Returns:
            List of SyntheticRelation objects
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return [SyntheticRelation(**item) for item in data]
    
    def get_statistics(self, relations: List[SyntheticRelation]) -> Dict[str, Any]:
        """
        Get statistics about the generated dataset.
        
        Args:
            relations: List of relations
            
        Returns:
            Dictionary with dataset statistics
        """
        relation_counts = {}
        entity_type_counts = {}
        
        for relation in relations:
            # Count relation types
            relation_counts[relation.predicate] = relation_counts.get(relation.predicate, 0) + 1
            
            # Count entity types
            entity_type_counts[relation.subject_type] = entity_type_counts.get(relation.subject_type, 0) + 1
            entity_type_counts[relation.object_type] = entity_type_counts.get(relation.object_type, 0) + 1
        
        return {
            "total_relations": len(relations),
            "relation_type_counts": relation_counts,
            "entity_type_counts": entity_type_counts,
            "unique_subjects": len(set(r.subject for r in relations)),
            "unique_objects": len(set(r.object for r in relations))
        }
