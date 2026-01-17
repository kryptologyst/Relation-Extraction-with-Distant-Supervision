# Relation Extraction with Distant Supervision

A comprehensive system for extracting relationships between entities in text using distant supervision techniques. This project combines rule-based methods, transformer models, and synthetic data generation to provide state-of-the-art relation extraction capabilities.

## Features

- **Multiple Extraction Methods**: Rule-based, zero-shot, and hybrid approaches
- **Modern NLP Models**: Integration with SpaCy and Hugging Face transformers
- **Synthetic Data Generation**: Create training datasets automatically
- **Interactive Web Interface**: Streamlit-based UI for easy interaction
- **Real-time Analytics**: Visualizations and performance metrics
- **Export Capabilities**: Download results in JSON and CSV formats
- **Configuration Management**: YAML-based configuration system
- **Comprehensive Logging**: Detailed logging for debugging and monitoring

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Examples](#examples)
- [Contributing](#contributing)
- [License](#license)

## 🛠 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/kryptologyst/Relation-Extraction-with-Distant-Supervision.git
cd Relation-Extraction-with-Distant-Supervision
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install SpaCy Model

```bash
python -m spacy download en_core_web_sm
```

### Step 5: Verify Installation

```bash
python -c "import spacy; nlp = spacy.load('en_core_web_sm'); print('Installation successful!')"
```

## Quick Start

### Web Interface (Recommended)

1. **Start the Streamlit app**:
   ```bash
   streamlit run web_app/app.py
   ```

2. **Open your browser** to `http://localhost:8501`

3. **Load the extractor** using the sidebar configuration

4. **Enter text** and extract relations!

### Command Line Interface

```python
from src.relation_extractor import ModernRelationExtractor

# Initialize extractor
extractor = ModernRelationExtractor()

# Extract relations
text = "Steve Jobs co-founded Apple in 1976. Bill Gates is the co-founder of Microsoft."
relations = extractor.extract_relations(text, method="hybrid")

# Display results
for relation in relations:
    print(f"{relation.subject.text} - {relation.predicate} - {relation.object.text}")
```

## Usage

### Basic Usage

```python
from src.relation_extractor import ModernRelationExtractor

# Initialize with custom configuration
extractor = ModernRelationExtractor(
    spacy_model="en_core_web_sm",
    transformer_model="facebook/bart-large-mnli",
    device="auto"
)

# Extract entities
text = "Elon Musk founded Tesla and SpaceX."
entities = extractor.extract_entities(text)

# Extract relations using different methods
rule_relations = extractor.extract_relations(text, method="rule_based")
zero_shot_relations = extractor.extract_relations(text, method="zero_shot")
hybrid_relations = extractor.extract_relations(text, method="hybrid")
```

### Synthetic Data Generation

```python
from src.data_generator import SyntheticDataGenerator

# Initialize generator
generator = SyntheticDataGenerator()

# Generate training data
relations = generator.generate_relation_data(num_samples=1000)

# Create and save dataset
output_file = generator.create_training_dataset(
    num_samples=1000,
    output_file="data/training_data.json"
)

# Load dataset
loaded_relations = generator.load_dataset("data/training_data.json")
```

### Configuration Management

```python
from src.config_manager import ConfigManager

# Load configuration
config_manager = ConfigManager("config/config.yaml")
config = config_manager.load_config()

# Update configuration
config_manager.update_config({
    "model": {"confidence_threshold": 0.7},
    "data": {"training_samples": 2000}
})

# Save updated configuration
config_manager.save_config(config, "config/updated_config.yaml")
```

## 📁 Project Structure

```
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
└── README.md                    # This file
```

## 🔧 API Reference

### ModernRelationExtractor

Main class for relation extraction.

#### Methods

- `extract_entities(text: str) -> List[Entity]`: Extract named entities
- `extract_relations(text: str, method: str) -> List[Relation]`: Extract relations
- `evaluate_relations(predictions, ground_truth) -> Dict`: Evaluate performance

#### Parameters

- `spacy_model`: SpaCy model for NER (default: "en_core_web_sm")
- `transformer_model`: Hugging Face model (default: "facebook/bart-large-mnli")
- `device`: Device to use ("auto", "cpu", "cuda")

### SyntheticDataGenerator

Class for generating synthetic training data.

#### Methods

- `generate_relation_data(num_samples: int) -> List[SyntheticRelation]`
- `create_training_dataset(num_samples: int, output_file: str) -> str`
- `load_dataset(file_path: str) -> List[SyntheticRelation]`

## Configuration

The system uses YAML configuration files. Key settings:

```yaml
model:
  spacy_model: "en_core_web_sm"
  transformer_model: "facebook/bart-large-mnli"
  device: "auto"
  confidence_threshold: 0.5

data:
  training_samples: 1000
  test_samples: 200
  validation_split: 0.2

ui:
  port: 8501
  host: "localhost"
  theme: "light"
```

## Examples

### Example 1: Basic Relation Extraction

```python
from src.relation_extractor import ModernRelationExtractor

extractor = ModernRelationExtractor()
text = """
Apple Inc. was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976.
The company is headquartered in Cupertino, California.
Tim Cook is the current CEO of Apple.
"""

relations = extractor.extract_relations(text, method="hybrid")

for relation in relations:
    print(f"{relation.subject.text} - {relation.predicate} - {relation.object.text}")
    print(f"Confidence: {relation.confidence:.2f}")
    print("---")
```

### Example 2: Synthetic Data Generation

```python
from src.data_generator import SyntheticDataGenerator

generator = SyntheticDataGenerator()

# Generate 500 relations
relations = generator.generate_relation_data(num_samples=500)

# Get statistics
stats = generator.get_statistics(relations)
print(f"Generated {stats['total_relations']} relations")
print(f"Relation types: {stats['relation_type_counts']}")

# Save to file
generator.create_training_dataset(500, "data/my_dataset.json")
```

### Example 3: Web Interface Usage

1. Start the Streamlit app: `streamlit run web_app/app.py`
2. Navigate to `http://localhost:8501`
3. Use the sidebar to configure settings
4. Enter text in the main interface
5. Click "Extract Relations" to analyze
6. View results and export if needed

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest --cov=src tests/
```

## Performance

The system supports multiple extraction methods with different performance characteristics:

- **Rule-based**: Fast, deterministic, good for specific patterns
- **Zero-shot**: More flexible, requires transformer models
- **Hybrid**: Combines both approaches for optimal results

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests for new functionality
5. Run the test suite: `pytest`
6. Commit your changes: `git commit -am 'Add feature'`
7. Push to the branch: `git push origin feature-name`
8. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [SpaCy](https://spacy.io/) for NLP capabilities
- [Hugging Face](https://huggingface.co/) for transformer models
- [Streamlit](https://streamlit.io/) for the web interface
- [Plotly](https://plotly.com/) for visualizations

## Support

For questions, issues, or contributions:

- Create an issue on GitHub
- Check the documentation
- Review the examples

## Changelog

### Version 1.0.0
- Initial release
- Basic relation extraction functionality
- Web interface
- Synthetic data generation
- Configuration management
# Relation-Extraction-with-Distant-Supervision
