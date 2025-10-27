# Fake News Detection with Transformers and TF-IDF

A deep learning project for detecting fake news using state-of-the-art transformer models (BERT/RoBERTa) and traditional machine learning approaches (Naive Bayes with TF-IDF).

## Overview

This project implements and compares two approaches for fake news classification:
- **Classical ML**: Multinomial Naive Bayes with TF-IDF vectorization
- **Deep Learning**: Fine-tuned transformer models (BERT/RoBERTa) with LoRA optimization

## Features

- Comprehensive data preprocessing and cleaning pipeline
- Exploratory data analysis with visualizations
- Text feature engineering (combined title + text)
- TF-IDF-based baseline model
- Fine-tuned transformer models with Parameter-Efficient Fine-Tuning (PEFT/LoRA)
- Performance metrics and confusion matrix visualization
- Early stopping and model checkpointing

## Dataset

**WELFake Dataset** - A comprehensive fake news detection dataset containing:
- News titles and full text content
- Binary labels (0: fake, 1: real)
- ~44,000+ samples after preprocessing

## Dependencies

```
numpy
pandas
matplotlib
seaborn
wordcloud
scikit-learn
spacy
torch
transformers
datasets
evaluate
peft
wandb
```

## Project Structure

1. **Data Loading & Cleaning**
   - Handle missing values and duplicates
   - Remove conflicting labels
   - Text preprocessing (URLs, mentions, punctuation removal)

2. **Exploratory Data Analysis**
   - Class distribution analysis
   - Token length distribution
   - Word frequency analysis with word clouds

3. **Baseline Model (Naive Bayes)**
   - TF-IDF vectorization
   - Multinomial Naive Bayes classifier
   - Sklearn pipeline implementation

4. **Transformer Model**
   - Model: RoBERTa-base (or BERT-base-uncased)
   - LoRA configuration for efficient fine-tuning
   - Custom training arguments with early stopping
   - Metrics: Accuracy, F1-score, Confusion Matrix

## Model Configuration

### LoRA Parameters
- **Rank (r)**: 32
- **Alpha**: 64
- **Dropout**: 0.2
- **Target Modules**: query, value
- **Task Type**: Sequence Classification

### Training Parameters
- **Epochs**: 5
- **Batch Size**: 16
- **Learning Rate**: 2e-5
- **Max Length**: 256 tokens
- **Early Stopping Patience**: 3

## Results

The transformer-based model achieves high accuracy in distinguishing between fake and real news articles, with detailed classification reports and confusion matrices provided in the notebook.

## Usage

1. Install dependencies:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

2. Run the notebook:
```bash
jupyter notebook fake-news-detection-with-transformers-and-tf-idf.ipynb
```

3. For inference with saved model:
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained("fake_news_detector_improved")
tokenizer = AutoTokenizer.from_pretrained("fake_news_detector_improved")
```

## Key Techniques

- **Data Augmentation**: Combined title and text with [SEP] token
- **Class Balancing**: Handled through stratified splitting
- **Regularization**: Weight decay, dropout, label smoothing
- **Optimization**: LoRA for parameter-efficient training
- **Monitoring**: WandB integration for experiment tracking



## License

This project is available for educational and research purposes.


*Built with PyTorch, HuggingFace Transformers, and scikit-learn*
