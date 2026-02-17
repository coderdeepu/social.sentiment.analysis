# Social Media Sentiment and Trend Explorer

## Overview

A comprehensive Streamlit-based web application for analyzing sentiment and discovering trends in social media posts and comments. The application provides end-to-end capabilities from data loading through advanced analytics, including:
- Data preprocessing with text cleaning and normalization
- Dual sentiment analysis using VADER and TextBlob
- Interactive visualizations with Plotly charts and word clouds
- Sentiment comparison across platforms, time periods, and models
- Topic modeling and clustering for trend discovery
- Comprehensive data export in multiple formats (CSV, JSON, Markdown reports)

Last Updated: 2025-11-10

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit for web interface
- **Visualization Libraries**: 
  - Plotly Express and Plotly Graph Objects for interactive charts and graphs
  - Matplotlib for static visualizations including word clouds
  - WordCloud library for text frequency visualization
- **Layout**: Wide layout mode configured for dashboard-style presentation

### Data Processing Pipeline
- **Text Processing**:
  - NLTK (Natural Language Toolkit) for tokenization and stopword removal
  - Regular expressions for text cleaning and pattern matching
  - Pandas and NumPy for data manipulation and analysis
- **Sentiment Analysis Engines**:
  - **VADER Sentiment Analyzer**: Rule-based sentiment analysis optimized for social media text, providing compound, positive, neutral, and negative scores
  - **TextBlob**: Pattern-based sentiment analysis providing polarity and subjectivity scores
  - **Dual Analysis Approach**: Combines both methods to provide comprehensive sentiment insights

### Resource Management
- **Caching Strategy**: Uses Streamlit's `@st.cache_resource` decorator for NLTK data downloads to prevent redundant downloads and improve performance
- **Lazy Loading**: NLTK data (punkt tokenizer, stopwords corpus, punkt_tab) downloaded on-demand with existence checks

### Data Format
- **Input Processing**: Designed to handle social media posts and comments
- **Data Structure**: Uses Pandas DataFrames for tabular data manipulation
- **Output Format**: JSON support for data serialization and datetime handling for temporal analysis

## External Dependencies

### Natural Language Processing
- **NLTK**: Tokenization, stopwords filtering, and text preprocessing
  - Corpora: punkt (sentence tokenizer), stopwords, punkt_tab
- **VADER Sentiment**: Social media-optimized sentiment analysis
- **TextBlob**: Alternative sentiment analysis and text processing

### Visualization and UI
- **Streamlit**: Web application framework and UI components
- **Plotly**: Interactive charting (express and graph_objects modules)
- **Matplotlib**: Static plotting engine
- **WordCloud**: Text frequency visualization

### Data Processing
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical operations and array handling

### System Libraries
- **re**: Regular expression operations for text cleaning
- **json**: Data serialization
- **datetime**: Temporal data handling