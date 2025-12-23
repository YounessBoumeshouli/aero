"""
Simple All-in-One Streamlit Dashboard
Everything in ONE file - no separate components
"""
import streamlit as st
import pandas as pd
import plotly.express as px
from sqlalchemy import create_engine, text
from datetime import datetime
import os

# ============================================================================
# CONFIGURATION (instead of config.py)
# ============================================================================
DB_HOST = os.getenv("POSTGRES_HOST", "postgres")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "tweets")
DB_USER = os.getenv("POSTGRES_USER", "airflow")
DB_PASS = os.getenv("POSTGRES_PASSWORD", "airflow")

CONNECTION_STRING = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

SENTIMENT_COLORS = {
    0: '#EF553B',  # Negative - Red
    1: '#636EFA',  # Neutral - Blue
    2: '#00CC96'   # Positive - Green
}

SENTIMENT_LABELS = {
    0: 'Negative 😞',
    1: 'Neutral 😐',
    2: 'Positive 😊'
}

# ============================================================================
# DATABASE FUNCTIONS (instead of database.py)
# ============================================================================
@st.cache_resource
def get_database_connection():
    """Create database engine (cached)"""
    return create_engine(CONNECTION_STRING, pool_pre_ping=True)

@st.cache_data(ttl=60)
def load_data_from_db(query):
    """Execute SQL query and return DataFrame"""
    try:
        engine = get_database_connection()
        with engine.connect() as conn:
            df = pd.read_sql(text(query), conn)
        return df
    except Exception as e:
        st.error(f"Database error: {e}")
        return pd.DataFrame()

# ============================================================================
# CHART FUNCTIONS (instead of components/charts.py)
# ============================================================================
def create_sentiment_pie_chart(df):
    """Pie chart for sentiment distribution"""
    df['label'] = df['prediction'].map(SENTIMENT_LABELS)
    df['color'] = df['prediction'].map(SENTIMENT_COLORS)
    
    fig = px.pie(
        df,
        values='count',
        names='label',
        color='label',
        color_discrete_map={
            SENTIMENT_LABELS[0]: SENTIMENT_COLORS[0],
            SENTIMENT_LABELS[1]: SENTIMENT_COLORS[1],
            SENTIMENT_LABELS[2]: SENTIMENT_COLORS[2]
        },
        hole=0.4,
        title="Sentiment Distribution"
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    return fig

def create_airline_bar_chart(df):
    """Bar chart for sentiment by airline"""
    df['label'] = df['prediction'].map(SENTIMENT_LABELS)
    
    fig = px.bar(
        df,
        x='airline',
        y='count',
        color='label',
        barmode='group',
        color_discrete_map={
            SENTIMENT_LABELS[0]: SENTIMENT_COLORS[0],
            SENTIMENT_LABELS[1]: SENTIMENT_COLORS[1],
            SENTIMENT_LABELS[2]: SENTIMENT_COLORS[2]
        },
        title="Sentiment by younes",
        text='count'
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(xaxis_title="Airline", yaxis_title="Tweet ascasc")
    return fig

def create_timeline_chart(df):
    """Line chart for sentiment over time"""
    df['date'] = pd.to_datetime(df['date'])
    df['label'] = df['prediction'].map(SENTIMENT_LABELS)
    
    fig = px.line(
        df,
        x='date',
        y='count',
        color='label',
        markers=True,
        color_discrete_map={
            SENTIMENT_LABELS[0]: SENTIMENT_COLORS[0],
            SENTIMENT_LABELS[1]: SENTIMENT_COLORS[1],
            SENTIMENT_LABELS[2]: SENTIMENT_COLORS[2]
        },
        title="Sentiment Timeline"
    )
    fig.update_layout(xaxis_title="Date", yaxis_title="Tweet Count")
    return fig

def create_confidence_histogram(df):
    """Histogram for confidence scores"""
    df['label'] = df['prediction'].map(SENTIMENT_LABELS)
    
    fig = px.histogram(
        df,
        x='airline_sentiment_confidence',
        color='label',
        nbins=30,
        barmode='overlay',
        opacity=0.7,
        color_discrete_map={
            SENTIMENT_LABELS[0]: SENTIMENT_COLORS[0],
            SENTIMENT_LABELS[1]: SENTIMENT_COLORS[1],
            SENTIMENT_LABELS[2]: SENTIMENT_COLORS[2]
        },
        title="Confidence Score Distribution"
    )
    fig.update_layout(xaxis_title="Confidence", yaxis_title="Count")
    return fig

def create_negative_reasons_chart(df):
    """Horizontal bar chart for negative reasons"""
    fig = px.bar(
        df,
        y='negativereason',
        x='count',
        orientation='h',
        color='count',
        color_continuous_scale='Reds',
        title="Top Negative Reasons"
    )
    fig.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        yaxis_title="",
        xaxis_title="Count"
    )
    return fig

# ============================================================================
# MAIN APPLICATION (instead of separate app.py)
# ============================================================================
def main():
    # Page config
    st.set_page_config(
        page_title="Airline Sentiment Dashboard",
        page_icon="✈️",
        layout="wide"
    )
    
    # Header
    st.title("✈️ Airline Tweets Sentiment Analysis")
    st.markdown("Real-time ML predictions from Airflow pipeline")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("🎛️ Controls")
    
    if st.sidebar.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    
    st.sidebar.markdown("---")
    st.sidebar.info(f"**Last Update**\n{datetime.now().strftime('%H:%M:%S')}")
    
    # Load metrics
    metrics_query = """
    SELECT 
        COUNT(*) as total_tweets,
        AVG(airline_sentiment_confidence) as avg_confidence,
        SUM(CASE WHEN prediction = 2 THEN 1 ELSE 0 END) as positive_count,
        SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END) as negative_count,
        SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) as neutral_count
    FROM tweets
    """
    
    metrics_df = load_data_from_db(metrics_query)
    
    # Check if data exists
    if metrics_df.empty or metrics_df.iloc[0]['total_tweets'] == 0:
        st.warning("⚠️ No data available yet!")
        st.info("Your Airflow DAG will populate data automatically every minute.")
        st.stop()
    
    metrics = metrics_df.iloc[0]
    total = int(metrics['total_tweets'])
    
    # ========================================================================
    # KEY METRICS ROW
    # ========================================================================
    st.header("📊 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Tweets", f"{total:,}")
    
    with col2:
        avg_conf = float(metrics['avg_confidence'])
        st.metric("Avg Confidence", f"{avg_conf:.2%}")
    
    with col3:
        positive = int(metrics['positive_count'])
        pos_pct = (positive / total * 100) if total > 0 else 0
        st.metric("Positive 😊", f"{pos_pct:.1f}%", f"{positive} tweets")
    
    with col4:
        negative = int(metrics['negative_count'])
        neg_pct = (negative / total * 100) if total > 0 else 0
        st.metric("Negative 😞", f"{neg_pct:.1f}%", f"{negative} tweets")
    
    st.markdown("---")
    
    # ========================================================================
    # CHARTS ROW 1: Sentiment Pie + Airline Bar
    # ========================================================================
    col1, col2 = st.columns(2)
    
    with col1:
        sentiment_query = """
        SELECT prediction, COUNT(*) as count
        FROM tweets
        GROUP BY prediction
        ORDER BY prediction
        """
        sentiment_df = load_data_from_db(sentiment_query)
        
        if not sentiment_df.empty:
            fig = create_sentiment_pie_chart(sentiment_df)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        airline_query = """
        SELECT airline, prediction, COUNT(*) as count
        FROM tweets
        GROUP BY airline, prediction
        ORDER BY airline, prediction
        """
        airline_df = load_data_from_db(airline_query)
        
        if not airline_df.empty:
            fig = create_airline_bar_chart(airline_df)
            st.plotly_chart(fig, use_container_width=True)
    
    # ========================================================================
    # CHARTS ROW 2: Timeline
    # ========================================================================
    st.subheader("📈 Sentiment Over Time")
    
    timeline_query = """
    SELECT 
        DATE(tweet_created) as date,
        prediction,
        COUNT(*) as count
    FROM tweets
    WHERE tweet_created IS NOT NULL
    GROUP BY DATE(tweet_created), prediction
    ORDER BY date, prediction
    """
    timeline_df = load_data_from_db(timeline_query)
    
    if not timeline_df.empty:
        fig = create_timeline_chart(timeline_df)
        st.plotly_chart(fig, use_container_width=True)
    
    # ========================================================================
    # CHARTS ROW 3: Confidence + Negative Reasons
    # ========================================================================
    col1, col2 = st.columns(2)
    
    with col1:
        confidence_query = """
        SELECT airline_sentiment_confidence, prediction
        FROM tweets
        WHERE airline_sentiment_confidence IS NOT NULL
        """
        confidence_df = load_data_from_db(confidence_query)
        
        if not confidence_df.empty:
            fig = create_confidence_histogram(confidence_df)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        negative_query = """
        SELECT negativereason, COUNT(*) as count
        FROM tweets
        WHERE prediction = 0 
            AND negativereason IS NOT NULL 
            AND negativereason != ''
        GROUP BY negativereason
        ORDER BY count DESC
        LIMIT 10
        """
        negative_df = load_data_from_db(negative_query)
        
        if not negative_df.empty:
            fig = create_negative_reasons_chart(negative_df)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No negative reasons recorded yet")
    
    # ========================================================================
    # DATA TABLE
    # ========================================================================
    st.markdown("---")
    st.subheader("📋 Recent Tweets")
    
    tweets_query = """
    SELECT 
        airline,
        prediction,
        airline_sentiment_confidence as confidence,
        text,
        tweet_created,
        created_at
    FROM tweets
    ORDER BY created_at DESC
    LIMIT 100
    """
    tweets_df = load_data_from_db(tweets_query)
    
    if not tweets_df.empty:
        # Add sentiment label
        tweets_df['sentiment'] = tweets_df['prediction'].map(SENTIMENT_LABELS)
        
        # Display table
        display_df = tweets_df[['airline', 'sentiment', 'confidence', 'text', 'tweet_created']]
        st.dataframe(
            display_df,
            use_container_width=True,
            column_config={
                "confidence": st.column_config.ProgressColumn(
                    "Confidence",
                    format="%.2f",
                    min_value=0,
                    max_value=1,
                )
            },
            hide_index=True
        )
        
        # Download button
        csv = tweets_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Download Full Data (CSV)",
            csv,
            f"tweets_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "text/csv",
            use_container_width=True
        )

if __name__ == "__main__":
    main()