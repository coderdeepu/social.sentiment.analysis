import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re
import json
from datetime import datetime
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

# Download required NLTK data
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab')

download_nltk_data()

# Initialize sentiment analyzer
vader_analyzer = SentimentIntensityAnalyzer()

# Page configuration
st.set_page_config(
    page_title="Social Media Sentiment Explorer",
    page_icon="📊",
    layout="wide"
)

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    /* Main background */
    .stApp {
        background-color: #f8fafc;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    
    /* Metrics styling */
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        color: #3b82f6;
        font-weight: 700;
    }
    
    /* Button styling */
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
        height: 3rem;
        border: none;
        background-color: #3b82f6;
        color: white;
        transition: all 0.2s ease;
    }
    
    .stButton>button:hover {
        background-color: #2563eb;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.25);
    }
    
    /* Secondary buttons (Download) */
    .stDownloadButton>button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
        height: 3rem;
        background-color: #10b981;
        color: white;
        border: none;
    }
    
    .stDownloadButton>button:hover {
        background-color: #059669;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #0f172a;
        font-family: 'Inter', sans-serif;
    }
    
    /* Cards for statistics */
    .stMetric {
        background-color: white;
        padding: 1.25rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    /* Clean up the main title */
    .main-title {
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
        background: linear-gradient(90deg, #1e40af, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    </style>
    """, unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-title">📊 Social Media Sentiment and Trend Explorer</h1>', unsafe_allow_html=True)
st.markdown("""
<div style="background-color: white; padding: 1.5rem; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 2rem;">
This professional analytics suite processes social media data to uncover deep emotional insights and trending topics.
</div>
""", unsafe_allow_html=True)
- **Visualizations**: Interactive charts and word clouds
- **Statistics**: Comprehensive sentiment metrics
""")

# Sidebar for navigation
st.sidebar.header("Navigation")
page = st.sidebar.radio("Select a page:", ["Upload Data", "Preprocess Data", "Sentiment Analysis", "Visualizations", "Topic Analysis", "Statistics"])

# Text preprocessing functions
def clean_text(text):
    """Clean text by removing URLs, mentions, hashtags symbols, and special characters"""
    if pd.isna(text):
        return ""
    
    # Convert to string
    text = str(text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove mentions and hashtags symbols (keep the words)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Convert to lowercase
    text = text.lower()
    
    return text

def remove_stopwords(text):
    """Remove stopwords from text"""
    if not text:
        return ""
    
    stop_words = set(stopwords.words('english'))
    word_tokens = word_tokenize(text)
    filtered_text = [word for word in word_tokens if word not in stop_words]
    
    return ' '.join(filtered_text)

def preprocess_text(text, remove_stops=True):
    """Complete preprocessing pipeline"""
    cleaned = clean_text(text)
    if remove_stops:
        cleaned = remove_stopwords(cleaned)
    return cleaned

# Sentiment analysis functions
def get_vader_sentiment(text):
    """Get VADER sentiment scores"""
    if not text or pd.isna(text):
        return {'compound': 0, 'pos': 0, 'neu': 0, 'neg': 0, 'label': 'Neutral'}
    
    scores = vader_analyzer.polarity_scores(str(text))
    
    # Classify based on compound score
    if scores['compound'] >= 0.05:
        label = 'Positive'
    elif scores['compound'] <= -0.05:
        label = 'Negative'
    else:
        label = 'Neutral'
    
    scores['label'] = label
    return scores

def get_textblob_sentiment(text):
    """Get TextBlob sentiment scores"""
    if not text or pd.isna(text):
        return {'polarity': 0, 'subjectivity': 0, 'label': 'Neutral'}
    
    blob = TextBlob(str(text))
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
    # Classify based on polarity
    if polarity > 0.1:
        label = 'Positive'
    elif polarity < -0.1:
        label = 'Negative'
    else:
        label = 'Neutral'
    
    return {'polarity': polarity, 'subjectivity': subjectivity, 'label': label}

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'preprocessed' not in st.session_state:
    st.session_state.preprocessed = False
if 'analyzed' not in st.session_state:
    st.session_state.analyzed = False

# PAGE 1: Upload Data
if page == "Upload Data":
    st.header("📁 Upload Your Data")
    
    st.markdown("""
    Upload a CSV or JSON file containing social media posts or comments.
    
    **Required columns:**
    - `text` or `content` or `message`: The text content to analyze
    - `date` or `timestamp` (optional): For time-series analysis
    """)
    
    uploaded_file = st.file_uploader("Choose a file", type=['csv', 'json'])
    
    if uploaded_file is not None:
        try:
            # Load data based on file type
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.json'):
                df = pd.read_json(uploaded_file)
            
            st.session_state.df = df
            st.session_state.preprocessed = False
            st.session_state.analyzed = False
            
            st.success(f"✅ File loaded successfully! {len(df)} records found.")
            
            # Display data info
            st.subheader("Data Preview")
            st.dataframe(df.head(10))
            
            st.subheader("Data Information")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Records", len(df))
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                st.metric("Missing Values", df.isnull().sum().sum())
            
            # Show column names
            st.subheader("Available Columns")
            st.write(df.columns.tolist())
            
            # Let user select text column
            text_columns = df.columns.tolist()
            default_col = None
            for col in ['text', 'content', 'message', 'comment', 'post']:
                if col in text_columns:
                    default_col = col
                    break
            
            if default_col is None:
                default_col = text_columns[0]
            
            selected_col = st.selectbox("Select the text column to analyze:", text_columns, index=text_columns.index(default_col))
            
            # Rename to standard 'text' column
            if selected_col != 'text':
                df['text'] = df[selected_col]
            
            # Try to find date column
            date_columns = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
            if date_columns:
                date_col = st.selectbox("Select the date column (optional):", ['None'] + date_columns)
                if date_col != 'None':
                    try:
                        df['date'] = pd.to_datetime(df[date_col])
                        st.success("✅ Date column parsed successfully!")
                    except:
                        st.warning("⚠️ Could not parse date column. Time-series analysis may not be available.")
            
            st.session_state.df = df
            
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")
    
    else:
        st.info("👆 Upload a file to get started, or use the sample data below.")
        
        # Sample data button
        if st.button("Load Sample Data"):
            sample_data = {
                'text': [
                    "I absolutely love this new product! Best purchase ever!",
                    "Terrible service, very disappointed with the experience.",
                    "The weather is nice today.",
                    "This is the worst customer support I've ever experienced!",
                    "Great job team! Really impressed with the quality.",
                    "Not sure how I feel about this update.",
                    "Amazing features and super easy to use!",
                    "Complete waste of money, don't buy this.",
                    "It's okay, nothing special but does the job.",
                    "Fantastic! Exceeded all my expectations!",
                    "Very frustrating and confusing interface.",
                    "Works as expected, no complaints.",
                    "Best decision I made this year!",
                    "Poor quality, broke after one week.",
                    "Neutral feelings about this product."
                ],
                'date': pd.date_range(start='2025-01-01', periods=15, freq='D'),
                'platform': ['Twitter', 'Facebook', 'Instagram', 'Twitter', 'Facebook', 
                           'Instagram', 'Twitter', 'Facebook', 'Instagram', 'Twitter',
                           'Facebook', 'Instagram', 'Twitter', 'Facebook', 'Instagram']
            }
            
            st.session_state.df = pd.DataFrame(sample_data)
            st.session_state.preprocessed = False
            st.session_state.analyzed = False
            st.success("✅ Sample data loaded!")
            st.rerun()

# PAGE 2: Preprocess Data
elif page == "Preprocess Data":
    st.header("🔧 Preprocess Data")
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload data first!")
    else:
        df = st.session_state.df.copy()
        
        st.markdown("Apply text preprocessing to clean and prepare your data for analysis.")
        
        # Preprocessing options
        st.subheader("Preprocessing Options")
        col1, col2 = st.columns(2)
        
        with col1:
            remove_stops = st.checkbox("Remove stopwords", value=True)
        with col2:
            show_comparison = st.checkbox("Show before/after comparison", value=True)
        
        if st.button("Apply Preprocessing", type="primary"):
            with st.spinner("Processing..."):
                # Apply preprocessing
                df['cleaned_text'] = df['text'].apply(lambda x: preprocess_text(x, remove_stops))
                
                st.session_state.df = df
                st.session_state.preprocessed = True
                
                st.success("✅ Preprocessing completed!")
        
        if st.session_state.preprocessed:
            st.subheader("Preprocessing Results")
            
            if show_comparison:
                # Show comparison
                st.markdown("**Sample Comparisons (Original vs. Cleaned):**")
                for i in range(min(5, len(df))):
                    with st.expander(f"Example {i+1}"):
                        st.markdown(f"**Original:** {df.iloc[i]['text']}")
                        st.markdown(f"**Cleaned:** {df.iloc[i]['cleaned_text']}")
            
            # Show statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                avg_length_before = df['text'].str.len().mean()
                st.metric("Avg Length (Before)", f"{avg_length_before:.0f} chars")
            with col2:
                avg_length_after = df['cleaned_text'].str.len().mean()
                st.metric("Avg Length (After)", f"{avg_length_after:.0f} chars")
            with col3:
                if avg_length_before > 0:
                    reduction = ((avg_length_before - avg_length_after) / avg_length_before * 100)
                    st.metric("Reduction", f"{reduction:.1f}%")
                else:
                    st.metric("Reduction", "N/A")
            
            # Show processed data
            st.subheader("Processed Data Preview")
            st.dataframe(df[['text', 'cleaned_text']].head(10))

# PAGE 3: Sentiment Analysis
elif page == "Sentiment Analysis":
    st.header("🎭 Sentiment Analysis")
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload data first!")
    elif not st.session_state.preprocessed:
        st.warning("⚠️ Please preprocess data first!")
    else:
        df = st.session_state.df.copy()
        
        st.markdown("Analyze sentiment using VADER and TextBlob algorithms.")
        
        # Analysis options
        st.subheader("Analysis Options")
        analyzer_choice = st.radio("Select sentiment analyzer:", ["VADER", "TextBlob", "Both"])
        
        if st.button("Analyze Sentiment", type="primary"):
            with st.spinner("Analyzing sentiment..."):
                
                if analyzer_choice in ["VADER", "Both"]:
                    # VADER analysis
                    vader_results = df['cleaned_text'].apply(get_vader_sentiment)
                    df['vader_compound'] = vader_results.apply(lambda x: x['compound'])
                    df['vader_pos'] = vader_results.apply(lambda x: x['pos'])
                    df['vader_neu'] = vader_results.apply(lambda x: x['neu'])
                    df['vader_neg'] = vader_results.apply(lambda x: x['neg'])
                    df['vader_label'] = vader_results.apply(lambda x: x['label'])
                
                if analyzer_choice in ["TextBlob", "Both"]:
                    # TextBlob analysis
                    textblob_results = df['cleaned_text'].apply(get_textblob_sentiment)
                    df['textblob_polarity'] = textblob_results.apply(lambda x: x['polarity'])
                    df['textblob_subjectivity'] = textblob_results.apply(lambda x: x['subjectivity'])
                    df['textblob_label'] = textblob_results.apply(lambda x: x['label'])
                
                st.session_state.df = df
                st.session_state.analyzed = True
                
                st.success("✅ Sentiment analysis completed!")
        
        if st.session_state.analyzed:
            st.subheader("Analysis Results")
            
            # Display results
            display_cols = ['text', 'cleaned_text']
            
            if 'vader_label' in df.columns:
                display_cols.extend(['vader_label', 'vader_compound'])
            if 'textblob_label' in df.columns:
                display_cols.extend(['textblob_label', 'textblob_polarity'])
            
            st.dataframe(df[display_cols].head(10))
            
            # Sentiment distribution
            st.subheader("Sentiment Distribution")
            
            if 'vader_label' in df.columns:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**VADER Sentiment**")
                    vader_counts = df['vader_label'].value_counts()
                    st.write(vader_counts)
                    
                    # Pie chart
                    fig = px.pie(values=vader_counts.values, names=vader_counts.index,
                               title="VADER Sentiment Distribution",
                               color=vader_counts.index,
                               color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'})
                    st.plotly_chart(fig, use_container_width=True)
                
                if 'textblob_label' in df.columns:
                    with col2:
                        st.markdown("**TextBlob Sentiment**")
                        textblob_counts = df['textblob_label'].value_counts()
                        st.write(textblob_counts)
                        
                        # Pie chart
                        fig = px.pie(values=textblob_counts.values, names=textblob_counts.index,
                                   title="TextBlob Sentiment Distribution",
                                   color=textblob_counts.index,
                                   color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'})
                        st.plotly_chart(fig, use_container_width=True)

# PAGE 4: Visualizations
elif page == "Visualizations":
    st.header("📈 Visualizations")
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload data first!")
    elif not st.session_state.analyzed:
        st.warning("⚠️ Please complete sentiment analysis first!")
    else:
        df = st.session_state.df.copy()
        
        # Visualization selector
        viz_type = st.selectbox("Select visualization:", 
                               ["Sentiment Score Distribution", "Time-Series Trends", "Word Clouds", "Sentiment Comparison"])
        
        if viz_type == "Sentiment Score Distribution":
            st.subheader("Sentiment Score Distribution")
            
            if 'vader_compound' in df.columns:
                # Histogram of sentiment scores
                fig = px.histogram(df, x='vader_compound', nbins=30,
                                 title="VADER Compound Score Distribution",
                                 labels={'vader_compound': 'Compound Score'},
                                 color_discrete_sequence=['#636EFA'])
                fig.add_vline(x=0.05, line_dash="dash", line_color="green", annotation_text="Positive threshold")
                fig.add_vline(x=-0.05, line_dash="dash", line_color="red", annotation_text="Negative threshold")
                st.plotly_chart(fig, use_container_width=True)
            
            if 'textblob_polarity' in df.columns:
                fig = px.histogram(df, x='textblob_polarity', nbins=30,
                                 title="TextBlob Polarity Distribution",
                                 labels={'textblob_polarity': 'Polarity Score'},
                                 color_discrete_sequence=['#AB63FA'])
                st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Time-Series Trends":
            st.subheader("Sentiment Trends Over Time")
            
            if 'date' in df.columns:
                # Sort by date
                df_sorted = df.sort_values('date')
                
                if 'vader_compound' in df.columns:
                    # Line chart of sentiment over time
                    fig = px.line(df_sorted, x='date', y='vader_compound',
                                title="Sentiment Trend (VADER Compound Score)",
                                labels={'date': 'Date', 'vader_compound': 'Compound Score'})
                    fig.add_hline(y=0, line_dash="dash", line_color="gray")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Sentiment count over time
                    sentiment_by_date = df_sorted.groupby(['date', 'vader_label']).size().reset_index(name='count')
                    fig = px.bar(sentiment_by_date, x='date', y='count', color='vader_label',
                               title="Sentiment Count Over Time",
                               labels={'date': 'Date', 'count': 'Number of Posts'},
                               color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'})
                    st.plotly_chart(fig, use_container_width=True)
                
                # Rolling average
                if 'vader_compound' in df.columns and len(df_sorted) > 3:
                    window_size = st.slider("Rolling average window:", 2, min(10, len(df_sorted)), 3)
                    df_sorted['rolling_avg'] = df_sorted['vader_compound'].rolling(window=window_size).mean()
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=df_sorted['date'], y=df_sorted['vader_compound'],
                                           mode='markers', name='Sentiment Score', opacity=0.5))
                    fig.add_trace(go.Scatter(x=df_sorted['date'], y=df_sorted['rolling_avg'],
                                           mode='lines', name=f'{window_size}-day Moving Average',
                                           line=dict(color='red', width=3)))
                    fig.update_layout(title="Sentiment Trend with Moving Average",
                                    xaxis_title="Date", yaxis_title="Compound Score")
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("📅 Time-series analysis requires a date column in your data.")
        
        elif viz_type == "Word Clouds":
            st.subheader("Word Clouds")
            
            if 'vader_label' in df.columns:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Positive Sentiment Words**")
                    positive_text = ' '.join(df[df['vader_label'] == 'Positive']['cleaned_text'].dropna())
                    
                    if positive_text:
                        wordcloud = WordCloud(width=800, height=400, background_color='white',
                                            colormap='Greens', max_words=100).generate(positive_text)
                        
                        fig, ax = plt.subplots(figsize=(10, 5))
                        ax.imshow(wordcloud, interpolation='bilinear')
                        ax.axis('off')
                        st.pyplot(fig)
                    else:
                        st.info("No positive sentiment texts found.")
                
                with col2:
                    st.markdown("**Negative Sentiment Words**")
                    negative_text = ' '.join(df[df['vader_label'] == 'Negative']['cleaned_text'].dropna())
                    
                    if negative_text:
                        wordcloud = WordCloud(width=800, height=400, background_color='white',
                                            colormap='Reds', max_words=100).generate(negative_text)
                        
                        fig, ax = plt.subplots(figsize=(10, 5))
                        ax.imshow(wordcloud, interpolation='bilinear')
                        ax.axis('off')
                        st.pyplot(fig)
                    else:
                        st.info("No negative sentiment texts found.")
                
                # Overall word cloud
                st.markdown("**Overall Word Cloud**")
                all_text = ' '.join(df['cleaned_text'].dropna())
                
                if all_text:
                    wordcloud = WordCloud(width=1200, height=600, background_color='white',
                                        colormap='viridis', max_words=150).generate(all_text)
                    
                    fig, ax = plt.subplots(figsize=(15, 7))
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
        
        elif viz_type == "Sentiment Comparison":
            st.subheader("Sentiment Comparison")
            
            comparison_type = st.selectbox("Select comparison type:", 
                                          ["Model Agreement (VADER vs TextBlob)", "Platform Comparison", "Time Period Comparison"])
            
            if comparison_type == "Model Agreement (VADER vs TextBlob)":
                if 'vader_label' in df.columns and 'textblob_label' in df.columns:
                    # Compare VADER vs TextBlob
                    comparison = pd.crosstab(df['vader_label'], df['textblob_label'])
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Confusion Matrix**")
                        st.dataframe(comparison)
                        
                        # Calculate agreement percentage
                        agreement = (df['vader_label'] == df['textblob_label']).sum()
                        agreement_pct = (agreement / len(df)) * 100
                        st.metric("Agreement Rate", f"{agreement_pct:.1f}%")
                    
                    with col2:
                        # Score correlation
                        if 'vader_compound' in df.columns and 'textblob_polarity' in df.columns:
                            correlation = df['vader_compound'].corr(df['textblob_polarity'])
                            st.metric("Score Correlation", f"{correlation:.3f}")
                            
                            # Scatter plot
                            fig = px.scatter(df, x='vader_compound', y='textblob_polarity',
                                           color='vader_label', hover_data=['text'],
                                           title="VADER vs TextBlob Scores",
                                           labels={'vader_compound': 'VADER Score', 'textblob_polarity': 'TextBlob Polarity'},
                                           color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'})
                            st.plotly_chart(fig, use_container_width=True)
                    
                    # Heatmap
                    fig = px.imshow(comparison, text_auto=True, aspect="auto",
                                  title="Confusion Matrix: VADER vs TextBlob",
                                  labels=dict(x="TextBlob", y="VADER", color="Count"),
                                  color_continuous_scale='Blues')
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("⚠️ Both VADER and TextBlob analysis required for model comparison.")
            
            elif comparison_type == "Platform Comparison":
                if 'platform' in df.columns and 'vader_label' in df.columns:
                    st.markdown("**Sentiment Distribution by Platform**")
                    
                    # Percentage distribution
                    platform_sentiment = pd.crosstab(df['platform'], df['vader_label'], normalize='index') * 100
                    
                    fig = px.bar(platform_sentiment, barmode='group',
                               title="Sentiment Distribution by Platform (%)",
                               labels={'value': 'Percentage', 'platform': 'Platform'},
                               color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'})
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Count distribution
                    platform_counts = pd.crosstab(df['platform'], df['vader_label'])
                    fig = px.bar(platform_counts, barmode='stack',
                               title="Sentiment Count by Platform",
                               labels={'value': 'Count', 'platform': 'Platform'},
                               color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'})
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Platform statistics
                    st.markdown("**Platform Statistics**")
                    if 'vader_compound' in df.columns:
                        platform_stats = df.groupby('platform')['vader_compound'].agg(['mean', 'median', 'std', 'count'])
                        platform_stats.columns = ['Mean Score', 'Median Score', 'Std Dev', 'Post Count']
                        st.dataframe(platform_stats.style.format({
                            'Mean Score': '{:.3f}',
                            'Median Score': '{:.3f}',
                            'Std Dev': '{:.3f}',
                            'Post Count': '{:.0f}'
                        }))
                        
                        # Box plot by platform
                        fig = px.box(df, x='platform', y='vader_compound', color='platform',
                                   title="Sentiment Score Distribution by Platform",
                                   labels={'vader_compound': 'Compound Score', 'platform': 'Platform'})
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("⚠️ Platform column not found in data. Upload data with a 'platform' column for comparison.")
            
            elif comparison_type == "Time Period Comparison":
                if 'date' in df.columns and 'vader_label' in df.columns:
                    st.markdown("**Sentiment Trends Over Time**")
                    
                    # Ensure date column is datetime
                    df_sorted = df.copy()
                    df_sorted['date'] = pd.to_datetime(df_sorted['date'], errors='coerce')
                    
                    # Check if we have valid dates
                    if df_sorted['date'].isna().all():
                        st.warning("⚠️ Could not parse date column. Please ensure your data has valid date/time values.")
                    else:
                        # Remove rows with invalid dates
                        df_sorted = df_sorted.dropna(subset=['date'])
                        
                        # Allow user to select time grouping
                        time_grouping = st.radio("Group by:", ["Day", "Week", "Month"], horizontal=True)
                        
                        df_sorted = df_sorted.sort_values('date')
                        
                        # Create time grouping
                        if time_grouping == "Day":
                            df_sorted['time_group'] = df_sorted['date'].dt.date
                        elif time_grouping == "Week":
                            df_sorted['time_group'] = df_sorted['date'].dt.to_period('W').astype(str)
                        else:  # Month
                            df_sorted['time_group'] = df_sorted['date'].dt.to_period('M').astype(str)
                        
                        # Sentiment counts over time
                        time_sentiment = df_sorted.groupby(['time_group', 'vader_label']).size().reset_index(name='count')
                        
                        fig = px.bar(time_sentiment, x='time_group', y='count', color='vader_label',
                                   title=f"Sentiment Distribution by {time_grouping}",
                                   labels={'time_group': time_grouping, 'count': 'Number of Posts'},
                                   color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'})
                        fig.update_xaxes(tickangle=45)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Average sentiment score over time
                        if 'vader_compound' in df_sorted.columns:
                            time_avg = df_sorted.groupby('time_group')['vader_compound'].agg(['mean', 'std', 'count']).reset_index()
                            
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(x=time_avg['time_group'], y=time_avg['mean'],
                                                   mode='lines+markers', name='Mean Sentiment',
                                                   line=dict(color='blue', width=3),
                                                   error_y=dict(type='data', array=time_avg['std'])))
                            fig.update_layout(title=f"Average Sentiment Score by {time_grouping}",
                                            xaxis_title=time_grouping,
                                            yaxis_title="Mean Compound Score",
                                            hovermode='x unified')
                            fig.update_xaxes(tickangle=45)
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Period comparison (show even without vader_compound for basic comparison)
                        st.markdown("**Compare Two Time Periods**")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            period1_start = st.date_input("Period 1 Start", df_sorted['date'].min())
                            period1_end = st.date_input("Period 1 End", df_sorted['date'].median())
                        
                        with col2:
                            period2_start = st.date_input("Period 2 Start", df_sorted['date'].median())
                            period2_end = st.date_input("Period 2 End", df_sorted['date'].max())
                        
                        # Filter data for each period
                        period1_data = df_sorted[(df_sorted['date'] >= pd.Timestamp(period1_start)) & 
                                                (df_sorted['date'] <= pd.Timestamp(period1_end))]
                        period2_data = df_sorted[(df_sorted['date'] >= pd.Timestamp(period2_start)) & 
                                                (df_sorted['date'] <= pd.Timestamp(period2_end))]
                        
                        # Check if we have data in both periods
                        if len(period1_data) == 0 or len(period2_data) == 0:
                            st.warning(f"⚠️ {'Period 1' if len(period1_data) == 0 else ''}" + 
                                     f"{' and ' if len(period1_data) == 0 and len(period2_data) == 0 else ''}" +
                                     f"{'Period 2' if len(period2_data) == 0 else ''} has no data. Please adjust the date ranges.")
                            if len(period1_data) > 0:
                                st.info(f"Period 1 has {len(period1_data)} posts")
                            if len(period2_data) > 0:
                                st.info(f"Period 2 has {len(period2_data)} posts")
                        else:
                            col1, col2, col3 = st.columns(3)
                            
                            if 'vader_compound' in df_sorted.columns:
                                with col1:
                                    st.metric("Period 1 Avg Score", 
                                            f"{period1_data['vader_compound'].mean():.3f}",
                                            delta=f"{(period2_data['vader_compound'].mean() - period1_data['vader_compound'].mean()):.3f}")
                            
                            with col2:
                                period1_pos_pct = (period1_data['vader_label'] == 'Positive').sum() / len(period1_data) * 100
                                period2_pos_pct = (period2_data['vader_label'] == 'Positive').sum() / len(period2_data) * 100
                                st.metric("Period 1 Positive %", 
                                        f"{period1_pos_pct:.1f}%",
                                        delta=f"{(period2_pos_pct - period1_pos_pct):.1f}%")
                            
                            with col3:
                                st.metric("Period 1 Count", len(period1_data))
                                st.metric("Period 2 Count", len(period2_data))
                            
                            # Side-by-side comparison
                            comparison_df = pd.DataFrame({
                                'Period': ['Period 1'] * len(period1_data['vader_label'].value_counts()) + 
                                         ['Period 2'] * len(period2_data['vader_label'].value_counts()),
                                'Sentiment': list(period1_data['vader_label'].value_counts().index) + 
                                           list(period2_data['vader_label'].value_counts().index),
                                'Count': list(period1_data['vader_label'].value_counts().values) + 
                                        list(period2_data['vader_label'].value_counts().values)
                            })
                            
                            fig = px.bar(comparison_df, x='Period', y='Count', color='Sentiment',
                                       title="Sentiment Comparison Between Periods",
                                       barmode='group',
                                       color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'})
                            st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("⚠️ Date column not found in data. Upload data with a 'date' column for time-based comparison.")

# PAGE 5: Topic Analysis
elif page == "Topic Analysis":
    st.header("🔍 Topic Modeling & Clustering")
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload data first!")
    elif not st.session_state.preprocessed:
        st.warning("⚠️ Please preprocess data first!")
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
        from sklearn.decomposition import LatentDirichletAllocation, NMF
        from sklearn.cluster import KMeans
        
        df = st.session_state.df.copy()
        
        st.markdown("""
        Discover trending themes and topics in your social media data using:
        - **Topic Modeling**: Identify main topics using LDA or NMF
        - **Keyword Extraction**: Find important words using TF-IDF
        - **Clustering**: Group similar posts together
        """)
        
        analysis_type = st.selectbox("Select analysis type:", 
                                     ["Topic Modeling (LDA)", "Keyword Extraction (TF-IDF)", "Clustering"])
        
        if analysis_type == "Topic Modeling (LDA)":
            st.subheader("Latent Dirichlet Allocation (LDA)")
            
            col1, col2 = st.columns(2)
            with col1:
                n_topics = st.slider("Number of topics:", 2, 10, 5)
            with col2:
                n_words = st.slider("Words per topic:", 5, 20, 10)
            
            if st.button("Run Topic Modeling", type="primary"):
                with st.spinner("Analyzing topics..."):
                    # Get cleaned texts
                    texts = df['cleaned_text'].dropna().tolist()
                    
                    if len(texts) < n_topics:
                        st.warning(f"⚠️ Not enough documents ({len(texts)}) for {n_topics} topics. Try reducing the number of topics.")
                    else:
                        try:
                            # Create document-term matrix
                            vectorizer = CountVectorizer(max_df=0.95, min_df=2, max_features=1000)
                            doc_term_matrix = vectorizer.fit_transform(texts)
                            
                            # Check if we have enough features
                            if doc_term_matrix.shape[1] < n_topics:
                                st.warning(f"⚠️ Not enough unique words ({doc_term_matrix.shape[1]}) found in the texts for {n_topics} topics. Your texts may be too short or similar. Try reducing the number of topics or preprocessing differently.")
                            else:
                                # Run LDA
                                lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
                                lda.fit(doc_term_matrix)
                                
                                # Get feature names
                                feature_names = vectorizer.get_feature_names_out()
                                
                                # Display topics
                                st.subheader("Discovered Topics")
                                
                                for topic_idx, topic in enumerate(lda.components_):
                                    top_word_indices = topic.argsort()[-n_words:][::-1]
                                    top_words = [feature_names[i] for i in top_word_indices]
                                    
                                    with st.expander(f"**Topic {topic_idx + 1}**: {', '.join(top_words[:5])}"):
                                        st.write("**Top words:**")
                                        st.write(", ".join(top_words))
                                        
                                        # Show word weights
                                        word_weights = [(feature_names[i], topic[i]) for i in top_word_indices]
                                        weights_df = pd.DataFrame(word_weights, columns=['Word', 'Weight'])
                                        
                                        fig = px.bar(weights_df, x='Weight', y='Word', orientation='h',
                                                   title=f"Topic {topic_idx + 1} - Word Weights")
                                        st.plotly_chart(fig, use_container_width=True)
                                
                                # Document-topic distribution
                                st.subheader("Document-Topic Distribution")
                                
                                doc_topics = lda.transform(doc_term_matrix)
                                df_topics = pd.DataFrame(doc_topics, columns=[f'Topic {i+1}' for i in range(n_topics)])
                                
                                # Add dominant topic
                                df_sample = df.iloc[:len(df_topics)].copy()
                                df_sample['Dominant Topic'] = df_topics.idxmax(axis=1)
                                
                                # Show topic distribution
                                topic_counts = df_sample['Dominant Topic'].value_counts()
                                fig = px.pie(values=topic_counts.values, names=topic_counts.index,
                                           title="Distribution of Dominant Topics")
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Show sample posts for each topic
                                st.subheader("Sample Posts by Topic")
                                
                                for topic_name in topic_counts.index:
                                    with st.expander(f"Sample posts from {topic_name}"):
                                        topic_posts = df_sample[df_sample['Dominant Topic'] == topic_name]['text'].head(3)
                                        for i, post in enumerate(topic_posts, 1):
                                            st.markdown(f"**{i}.** {post}")
                        except ValueError as e:
                            st.error(f"❌ Topic modeling failed: {str(e)}. Your text data may be too sparse or contain insufficient unique words. Try preprocessing with fewer stopword removals or using different data.")
        
        elif analysis_type == "Keyword Extraction (TF-IDF)":
            st.subheader("TF-IDF Keyword Extraction")
            
            col1, col2 = st.columns(2)
            with col1:
                n_keywords = st.slider("Number of keywords:", 10, 50, 20)
            with col2:
                # Build available grouping options based on data columns
                group_options = ["Overall"]
                if 'vader_label' in df.columns:
                    group_options.append("Sentiment")
                if 'platform' in df.columns:
                    group_options.append("Platform")
                
                group_by = st.selectbox("Group keywords by:", group_options)
                
                if len(group_options) == 1:
                    st.info("💡 Run sentiment analysis or ensure platform column exists for more grouping options.")
            
            if st.button("Extract Keywords", type="primary"):
                with st.spinner("Extracting keywords..."):
                    # Get cleaned texts
                    texts = df['cleaned_text'].dropna().tolist()
                    
                    if group_by == "Overall":
                        # Overall TF-IDF
                        vectorizer = TfidfVectorizer(max_features=n_keywords)
                        tfidf_matrix = vectorizer.fit_transform(texts)
                        
                        # Get feature names and scores
                        feature_names = vectorizer.get_feature_names_out()
                        tfidf_scores = tfidf_matrix.sum(axis=0).A1
                        
                        keywords_df = pd.DataFrame({
                            'Keyword': feature_names,
                            'TF-IDF Score': tfidf_scores
                        }).sort_values('TF-IDF Score', ascending=False)
                        
                        # Display results
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("**Top Keywords**")
                            st.dataframe(keywords_df.head(20), use_container_width=True)
                        
                        with col2:
                            fig = px.bar(keywords_df.head(20), x='TF-IDF Score', y='Keyword',
                                       orientation='h', title="Top 20 Keywords by TF-IDF Score")
                            st.plotly_chart(fig, use_container_width=True)
                    
                    elif group_by == "Sentiment" and 'vader_label' in df.columns:
                        # TF-IDF by sentiment
                        st.markdown("**Keywords by Sentiment**")
                        
                        for sentiment in ['Positive', 'Negative', 'Neutral']:
                            sentiment_texts = df[df['vader_label'] == sentiment]['cleaned_text'].dropna().tolist()
                            
                            if len(sentiment_texts) > 0:
                                vectorizer = TfidfVectorizer(max_features=n_keywords)
                                tfidf_matrix = vectorizer.fit_transform(sentiment_texts)
                                
                                feature_names = vectorizer.get_feature_names_out()
                                tfidf_scores = tfidf_matrix.sum(axis=0).A1
                                
                                keywords_df = pd.DataFrame({
                                    'Keyword': feature_names,
                                    'TF-IDF Score': tfidf_scores
                                }).sort_values('TF-IDF Score', ascending=False).head(15)
                                
                                with st.expander(f"**{sentiment} Keywords**"):
                                    col1, col2 = st.columns(2)
                                    
                                    with col1:
                                        st.dataframe(keywords_df, use_container_width=True)
                                    
                                    with col2:
                                        fig = px.bar(keywords_df, x='TF-IDF Score', y='Keyword',
                                                   orientation='h', title=f"{sentiment} Keywords")
                                        st.plotly_chart(fig, use_container_width=True)
                    
                    elif group_by == "Platform" and 'platform' in df.columns:
                        # TF-IDF by platform
                        st.markdown("**Keywords by Platform**")
                        
                        for platform in df['platform'].unique():
                            platform_texts = df[df['platform'] == platform]['cleaned_text'].dropna().tolist()
                            
                            if len(platform_texts) > 0:
                                vectorizer = TfidfVectorizer(max_features=n_keywords)
                                tfidf_matrix = vectorizer.fit_transform(platform_texts)
                                
                                feature_names = vectorizer.get_feature_names_out()
                                tfidf_scores = tfidf_matrix.sum(axis=0).A1
                                
                                keywords_df = pd.DataFrame({
                                    'Keyword': feature_names,
                                    'TF-IDF Score': tfidf_scores
                                }).sort_values('TF-IDF Score', ascending=False).head(15)
                                
                                with st.expander(f"**{platform} Keywords**"):
                                    col1, col2 = st.columns(2)
                                    
                                    with col1:
                                        st.dataframe(keywords_df, use_container_width=True)
                                    
                                    with col2:
                                        fig = px.bar(keywords_df, x='TF-IDF Score', y='Keyword',
                                                   orientation='h', title=f"{platform} Keywords")
                                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning(f"⚠️ Cannot group by {group_by}. Required column not found in data.")
        
        elif analysis_type == "Clustering":
            st.subheader("K-Means Clustering")
            
            col1, col2 = st.columns(2)
            with col1:
                n_clusters = st.slider("Number of clusters:", 2, 10, 5)
            with col2:
                max_features = st.slider("Max features:", 100, 1000, 500)
            
            if st.button("Run Clustering", type="primary"):
                with st.spinner("Clustering documents..."):
                    # Get cleaned texts
                    texts = df['cleaned_text'].dropna().tolist()
                    
                    if len(texts) < n_clusters:
                        st.warning(f"⚠️ Not enough documents ({len(texts)}) for {n_clusters} clusters. Try reducing the number of clusters.")
                    elif len(texts) < 2:
                        st.warning("⚠️ Need at least 2 documents for clustering.")
                    else:
                        try:
                            # Create TF-IDF vectors
                            vectorizer = TfidfVectorizer(max_features=max_features)
                            tfidf_matrix = vectorizer.fit_transform(texts)
                            
                            # Run K-Means
                            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                            clusters = kmeans.fit_predict(tfidf_matrix)
                            
                            # Add cluster labels to dataframe
                            df_clustered = df.iloc[:len(clusters)].copy()
                            df_clustered['Cluster'] = [f'Cluster {i+1}' for i in clusters]
                            
                            # Cluster distribution
                            st.subheader("Cluster Distribution")
                            
                            cluster_counts = df_clustered['Cluster'].value_counts().sort_index()
                            fig = px.bar(x=cluster_counts.index, y=cluster_counts.values,
                                       labels={'x': 'Cluster', 'y': 'Number of Posts'},
                                       title="Documents per Cluster")
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Cluster characteristics
                            st.subheader("Cluster Characteristics")
                            
                            feature_names = vectorizer.get_feature_names_out()
                            
                            for i in range(n_clusters):
                                cluster_center = kmeans.cluster_centers_[i]
                                top_features_idx = cluster_center.argsort()[-10:][::-1]
                                top_features = [feature_names[idx] for idx in top_features_idx]
                                
                                with st.expander(f"**Cluster {i+1}** ({cluster_counts.iloc[i]} posts): {', '.join(top_features[:5])}"):
                                    st.write(f"**Top keywords:** {', '.join(top_features)}")
                                    
                                    # Show sentiment distribution in cluster if available
                                    if 'vader_label' in df_clustered.columns:
                                        cluster_sentiment = df_clustered[df_clustered['Cluster'] == f'Cluster {i+1}']['vader_label'].value_counts()
                                        st.write("**Sentiment distribution:**")
                                        st.write(cluster_sentiment)
                                    
                                    # Show sample posts
                                    st.write("**Sample posts:**")
                                    cluster_posts = df_clustered[df_clustered['Cluster'] == f'Cluster {i+1}']['text'].head(3)
                                    for j, post in enumerate(cluster_posts, 1):
                                        st.markdown(f"{j}. {post}")
                        except ValueError as e:
                            st.error(f"❌ Clustering failed: {str(e)}. Your text data may be too sparse. Try using fewer features or different preprocessing.")

# PAGE 6: Statistics
elif page == "Statistics":
    st.header("📊 Statistics Dashboard")
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload data first!")
    elif not st.session_state.analyzed:
        st.warning("⚠️ Please complete sentiment analysis first!")
    else:
        df = st.session_state.df.copy()
        
        # Overall statistics
        st.subheader("Overall Sentiment Statistics")
        
        if 'vader_label' in df.columns:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total = len(df)
                st.metric("Total Posts", total)
            
            with col2:
                positive = (df['vader_label'] == 'Positive').sum()
                positive_pct = (positive / total) * 100
                st.metric("Positive", f"{positive} ({positive_pct:.1f}%)")
            
            with col3:
                negative = (df['vader_label'] == 'Negative').sum()
                negative_pct = (negative / total) * 100
                st.metric("Negative", f"{negative} ({negative_pct:.1f}%)")
            
            with col4:
                neutral = (df['vader_label'] == 'Neutral').sum()
                neutral_pct = (neutral / total) * 100
                st.metric("Neutral", f"{neutral} ({neutral_pct:.1f}%)")
        
        # Score statistics
        if 'vader_compound' in df.columns:
            st.subheader("VADER Score Statistics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Mean Score", f"{df['vader_compound'].mean():.3f}")
            with col2:
                st.metric("Median Score", f"{df['vader_compound'].median():.3f}")
            with col3:
                st.metric("Std Deviation", f"{df['vader_compound'].std():.3f}")
            with col4:
                st.metric("Range", f"{df['vader_compound'].max() - df['vader_compound'].min():.3f}")
            
            # Box plot
            fig = px.box(df, y='vader_compound', points="all",
                        title="VADER Compound Score Distribution",
                        labels={'vader_compound': 'Compound Score'})
            st.plotly_chart(fig, use_container_width=True)
        
        if 'textblob_polarity' in df.columns:
            st.subheader("TextBlob Statistics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Polarity Statistics**")
                st.write(df['textblob_polarity'].describe())
            
            with col2:
                st.markdown("**Subjectivity Statistics**")
                st.write(df['textblob_subjectivity'].describe())
            
            # Scatter plot
            fig = px.scatter(df, x='textblob_polarity', y='textblob_subjectivity',
                           color='textblob_label', hover_data=['text'],
                           title="Polarity vs Subjectivity",
                           labels={'textblob_polarity': 'Polarity', 'textblob_subjectivity': 'Subjectivity'},
                           color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Most positive and negative posts
        st.subheader("Extreme Sentiments")
        
        if 'vader_compound' in df.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Most Positive Posts**")
                top_positive = df.nlargest(5, 'vader_compound')[['text', 'vader_compound', 'vader_label']]
                for idx, row in top_positive.iterrows():
                    with st.expander(f"Score: {row['vader_compound']:.3f}"):
                        st.write(row['text'])
            
            with col2:
                st.markdown("**Most Negative Posts**")
                top_negative = df.nsmallest(5, 'vader_compound')[['text', 'vader_compound', 'vader_label']]
                for idx, row in top_negative.iterrows():
                    with st.expander(f"Score: {row['vader_compound']:.3f}"):
                        st.write(row['text'])
        
        # Download results
        st.subheader("Export Results")
        
        st.markdown("Download your analysis results in various formats:")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # CSV Export
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name="sentiment_analysis_results.csv",
                mime="text/csv"
            )
        
        with col2:
            # JSON Export
            json_data = df.to_json(orient='records', date_format='iso')
            json_str = json.dumps(json.loads(json_data), indent=2)
            st.download_button(
                label="📥 Download JSON",
                data=json_str,
                file_name="sentiment_analysis_results.json",
                mime="application/json"
            )
        
        with col3:
            # Summary Report
            report_lines = ["# Sentiment Analysis Summary Report\n"]
            report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            report_lines.append(f"## Dataset Overview\n")
            report_lines.append(f"- Total Records: {len(df)}\n")
            report_lines.append(f"- Date Range: {df['date'].min().strftime('%Y-%m-%d') if 'date' in df.columns else 'N/A'} to {df['date'].max().strftime('%Y-%m-%d') if 'date' in df.columns else 'N/A'}\n\n")
            
            if 'vader_label' in df.columns:
                report_lines.append(f"## Sentiment Distribution (VADER)\n")
                vader_counts = df['vader_label'].value_counts()
                total = len(df)
                for label, count in vader_counts.items():
                    pct = (count / total) * 100
                    report_lines.append(f"- {label}: {count} ({pct:.1f}%)\n")
                report_lines.append(f"\n## VADER Score Statistics\n")
                report_lines.append(f"- Mean: {df['vader_compound'].mean():.3f}\n")
                report_lines.append(f"- Median: {df['vader_compound'].median():.3f}\n")
                report_lines.append(f"- Std Dev: {df['vader_compound'].std():.3f}\n")
                report_lines.append(f"- Min: {df['vader_compound'].min():.3f}\n")
                report_lines.append(f"- Max: {df['vader_compound'].max():.3f}\n\n")
            
            if 'textblob_polarity' in df.columns:
                report_lines.append(f"## TextBlob Statistics\n")
                report_lines.append(f"- Mean Polarity: {df['textblob_polarity'].mean():.3f}\n")
                report_lines.append(f"- Mean Subjectivity: {df['textblob_subjectivity'].mean():.3f}\n\n")
            
            if 'vader_compound' in df.columns:
                report_lines.append(f"## Top Positive Posts\n")
                top_pos = df.nlargest(3, 'vader_compound')[['text', 'vader_compound']]
                for idx, (_, row) in enumerate(top_pos.iterrows(), 1):
                    report_lines.append(f"{idx}. [{row['vader_compound']:.3f}] {row['text'][:100]}...\n")
                
                report_lines.append(f"\n## Top Negative Posts\n")
                top_neg = df.nsmallest(3, 'vader_compound')[['text', 'vader_compound']]
                for idx, (_, row) in enumerate(top_neg.iterrows(), 1):
                    report_lines.append(f"{idx}. [{row['vader_compound']:.3f}] {row['text'][:100]}...\n")
            
            report_text = ''.join(report_lines)
            st.download_button(
                label="📥 Download Report",
                data=report_text,
                file_name="sentiment_analysis_report.md",
                mime="text/markdown"
            )

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info("""
This tool uses:
- **VADER**: Valence Aware Dictionary and sEntiment Reasoner
- **TextBlob**: Simple text processing library
- **NLTK**: Natural Language Toolkit

Built with Streamlit and Python
""")
