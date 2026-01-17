"""
Test suite for Relation Extraction with Distant Supervision

This module contains unit tests for the relation extraction system.
"""

import pytest
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.relation_extractor import ModernRelationExtractor, Entity, Relation
from src.data_generator import SyntheticDataGenerator, SyntheticRelation
from src.config_manager import ConfigManager, AppConfig


class TestModernRelationExtractor:
    """Test cases for ModernRelationExtractor."""
    
    @pytest.fixture
    def extractor(self):
        """Create extractor instance for testing."""
        return ModernRelationExtractor()
    
    def test_entity_extraction(self, extractor):
        """Test entity extraction functionality."""
        text = "Steve Jobs founded Apple in 1976."
        entities = extractor.extract_entities(text)
        
        assert len(entities) > 0
        assert any(entity.text == "Steve Jobs" for entity in entities)
        assert any(entity.text == "Apple" for entity in entities)
    
    def test_rule_based_extraction(self, extractor):
        """Test rule-based relation extraction."""
        text = "Steve Jobs co-founded Apple in 1976."
        relations = extractor.extract_relations(text, method="rule_based")
        
        assert len(relations) > 0
        assert any(r.predicate == "co-founded" for r in relations)
    
    def test_confidence_threshold(self, extractor):
        """Test confidence threshold filtering."""
        text = "Steve Jobs founded Apple."
        relations = extractor.extract_relations(text, method="rule_based")
        
        for relation in relations:
            assert relation.confidence >= 0.0
            assert relation.confidence <= 1.0
    
    def test_empty_text(self, extractor):
        """Test handling of empty text."""
        relations = extractor.extract_relations("", method="rule_based")
        assert len(relations) == 0


class TestSyntheticDataGenerator:
    """Test cases for SyntheticDataGenerator."""
    
    @pytest.fixture
    def generator(self):
        """Create generator instance for testing."""
        return SyntheticDataGenerator()
    
    def test_data_generation(self, generator):
        """Test synthetic data generation."""
        relations = generator.generate_relation_data(num_samples=10)
        
        assert len(relations) > 0
        assert all(isinstance(r, SyntheticRelation) for r in relations)
    
    def test_relation_types(self, generator):
        """Test that different relation types are generated."""
        relations = generator.generate_relation_data(num_samples=50)
        relation_types = set(r.predicate for r in relations)
        
        assert len(relation_types) > 1  # Should have multiple relation types
    
    def test_statistics(self, generator):
        """Test statistics generation."""
        relations = generator.generate_relation_data(num_samples=20)
        stats = generator.get_statistics(relations)
        
        assert stats['total_relations'] == len(relations)
        assert 'relation_type_counts' in stats
        assert 'entity_type_counts' in stats


class TestConfigManager:
    """Test cases for ConfigManager."""
    
    @pytest.fixture
    def config_manager(self):
        """Create config manager instance for testing."""
        return ConfigManager()
    
    def test_default_config(self, config_manager):
        """Test default configuration creation."""
        config = config_manager._create_default_config()
        
        assert isinstance(config, AppConfig)
        assert config.model.spacy_model == "en_core_web_sm"
        assert config.data.training_samples == 1000
    
    def test_config_validation(self, config_manager):
        """Test configuration validation."""
        config = config_manager._create_default_config()
        
        # Valid config should pass
        assert config_manager.validate_config(config) is True
        
        # Invalid config should fail
        config.model.confidence_threshold = -1.0
        assert config_manager.validate_config(config) is False


class TestEntity:
    """Test cases for Entity dataclass."""
    
    def test_entity_creation(self):
        """Test Entity object creation."""
        entity = Entity(
            text="Apple",
            label="ORG",
            start=0,
            end=5,
            confidence=0.9
        )
        
        assert entity.text == "Apple"
        assert entity.label == "ORG"
        assert entity.confidence == 0.9


class TestRelation:
    """Test cases for Relation dataclass."""
    
    def test_relation_creation(self):
        """Test Relation object creation."""
        subject = Entity("Steve Jobs", "PERSON", 0, 10)
        obj = Entity("Apple", "ORG", 20, 25)
        
        relation = Relation(
            subject=subject,
            predicate="founded",
            object=obj,
            confidence=0.8
        )
        
        assert relation.subject.text == "Steve Jobs"
        assert relation.predicate == "founded"
        assert relation.object.text == "Apple"
        assert relation.confidence == 0.8


if __name__ == "__main__":
    pytest.main([__file__])
