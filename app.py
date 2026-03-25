"""
Streamlit Web App - Geo-Based Restaurant Intelligence & Location Recommendation System
======================================================================================
An interactive web application for restaurant analysis and location recommendations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

# Set page configuration
st.set_page_config(
    page_title="Restaurant Intelligence System",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
        padding: 10px 20px;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    .highlight {
        background-color: #e8f5e9;
        padding: 15px;
        border-radius: 5px;
        border-left: 4px solid #4CAF50;
        color: #333333;
    }
    .recommendation-card {
        background-color: white;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #ddd;
        margin: 10px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .recommendation-card strong {
        color: #2E7D32;
    }
    .recommendation-card small {
        color: #555555;
    }
    .title {
        font-size: 36px;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 30px;
    }
    .subtitle {
        font-size: 24px;
        font-weight: bold;
        color: #1565C0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DATA LOADING AND PROCESSING FUNCTIONS
# ============================================================================

@st.cache_data
def load_data():
    """Load and preprocess the restaurant data."""
    try:
        df = pd.read_csv('Dataset .csv')
    except:
        # If processed data doesn't exist, load original
        df = pd.read_csv('Dataset .csv')
    
    # Preprocessing
    numeric_cols = ['Average Cost for two', 'Aggregate rating', 'Votes', 
                    'Longitude', 'Latitude', 'Price range']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())
    
    categorical_cols = ['City', 'Locality', 'Cuisines', 'Restaurant Name']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Cuisines processing
    df['Cuisines_List'] = df['Cuisines'].apply(
        lambda x: [c.strip() for c in str(x).split(',')] if pd.notna(x) else []
    )
    df['Cuisine_Count'] = df['Cuisines_List'].apply(len)
    
    # Feature engineering
    locality_density = df.groupby('Locality').size().reset_index(name='Restaurant_Count')
    df = df.merge(locality_density, on='Locality', how='left')
    
    locality_rating = df.groupby('Locality')['Aggregate rating'].mean().reset_index(
        name='Avg_Rating_Locality'
    )
    df = df.merge(locality_rating, on='Locality', how='left')
    
    # Cuisine diversity
    locality_diversity = df.groupby('Locality').apply(
        lambda x: x['Cuisines_List'].explode().nunique()
    ).reset_index(name='Cuisine_Diversity')
    df = df.merge(locality_diversity, on='Locality', how='left')
    
    # Price level
    df['Price_Level'] = df['Price range'].apply(
        lambda x: 'Budget' if x <= 2 else ('Premium' if x >= 4 else 'Mid-Range')
    )
    
    # Opportunity score calculation
    locality_opp = df.groupby('Locality').agg({
        'Aggregate rating': 'mean',
        'Restaurant_Count': 'first',
        'Cuisine_Diversity': 'first',
        'Average Cost for two': 'mean',
        'City': 'first'
    }).reset_index()
    
    locality_opp['Density_Score'] = 1 - (
        (locality_opp['Restaurant_Count'] - locality_opp['Restaurant_Count'].min()) /
        (locality_opp['Restaurant_Count'].max() - locality_opp['Restaurant_Count'].min() + 1)
    )
    locality_opp['Rating_Score'] = (
        (locality_opp['Aggregate rating'] - locality_opp['Aggregate rating'].min()) /
        (locality_opp['Aggregate rating'].max() - locality_opp['Aggregate rating'].min() + 1)
    )
    locality_opp['Diversity_Score'] = 1 - (
        (locality_opp['Cuisine_Diversity'] - locality_opp['Cuisine_Diversity'].min()) /
        (locality_opp['Cuisine_Diversity'].max() - locality_opp['Cuisine_Diversity'].min() + 1)
    )
    locality_opp['Opportunity_Score'] = (
        0.4 * locality_opp['Density_Score'] +
        0.3 * locality_opp['Rating_Score'] +
        0.3 * locality_opp['Diversity_Score']
    ) * 100
    
    df = df.merge(locality_opp[['Locality', 'Opportunity_Score']], on='Locality', how='left')
    
    return df, locality_opp

@st.cache_data
def perform_clustering(df):
    """Perform KMeans clustering on localities."""
    locality_features = df.groupby('Locality').agg({
        'Aggregate rating': 'mean',
        'Average Cost for two': 'mean',
        'Restaurant_Count': 'first',
        'Cuisine_Diversity': 'first',
    }).reset_index()
    
    features = ['Aggregate rating', 'Average Cost for two', 'Restaurant_Count', 'Cuisine_Diversity']
    X = locality_features[features].fillna(0)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    locality_features['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # Assign labels
    cluster_means = locality_features.groupby('Cluster')[features].mean()
    cluster_labels = {}
    
    for cluster in range(4):
        cluster_data = cluster_means.loc[cluster]
        if cluster_data['Average Cost for two'] > cluster_means['Average Cost for two'].median():
            if cluster_data['Aggregate rating'] > cluster_means['Aggregate rating'].median():
                cluster_labels[cluster] = 'Premium Dining 💎'
            else:
                cluster_labels[cluster] = 'Budget Food Hubs 🍔'
        else:
            if cluster_data['Restaurant_Count'] > cluster_means['Restaurant_Count'].median():
                cluster_labels[cluster] = 'Delivery Areas 🚚'
            else:
                cluster_labels[cluster] = 'Underserved 🌱'
    
    locality_features['Cluster_Label'] = locality_features['Cluster'].map(cluster_labels)
    
    return locality_features, cluster_labels

# ============================================================================
# SIDEBAR FILTERS
# ============================================================================

def create_sidebar_filters(df):
    """Create sidebar filters for the app."""
    st.sidebar.title("🍽️ Filters")
    
    # City filter
    cities = ['All'] + sorted(df['City'].unique().tolist())
    selected_city = st.sidebar.selectbox('Select City', cities)
    
    # Cuisine filter
    all_cuisines = df['Cuisines_List'].explode().unique()
    all_cuisines = sorted([c for c in all_cuisines if pd.notna(c)])
    cuisines = ['All'] + all_cuisines
    selected_cuisine = st.sidebar.selectbox('Select Cuisine', cuisines)
    
    # Price range filter
    price_ranges = ['All', 'Budget (1-2)', 'Mid-Range (3)', 'Premium (4)']
    selected_price = st.sidebar.selectbox('Price Range', price_ranges)
    
    # Rating filter
    min_rating = st.sidebar.slider('Minimum Rating', 0.0, 5.0, 0.0, 0.1)
    
    return {
        'city': selected_city,
        'cuisine': selected_cuisine,
        'price': selected_price,
        'min_rating': min_rating
    }

def apply_filters(df, filters):
    """Apply filters to the dataframe."""
    filtered_df = df.copy()
    
    if filters['city'] != 'All':
        filtered_df = filtered_df[filtered_df['City'] == filters['city']]
    
    if filters['cuisine'] != 'All':
        filtered_df = filtered_df[
            filtered_df['Cuisines'].str.contains(filters['cuisine'], case=False, na=False)
        ]
    
    if filters['price'] != 'All':
        if filters['price'] == 'Budget (1-2)':
            filtered_df = filtered_df[filtered_df['Price range'] <= 2]
        elif filters['price'] == 'Mid-Range (3)':
            filtered_df = filtered_df[filtered_df['Price range'] == 3]
        elif filters['price'] == 'Premium (4)':
            filtered_df = filtered_df[filtered_df['Price range'] >= 4]
    
    filtered_df = filtered_df[filtered_df['Aggregate rating'] >= filters['min_rating']]
    
    return filtered_df

# ============================================================================
# MAIN PAGE SECTIONS
# ============================================================================

def show_home_page(df, filters):
    """Show the home/dashboard page."""
    st.markdown('<p class="title">🍽️ Restaurant Intelligence System</p>', unsafe_allow_html=True)
    
    # Apply filters
    filtered_df = apply_filters(df, filters)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Restaurants", f"{len(filtered_df):,}")
    with col2:
        st.metric("Cities", filtered_df['City'].nunique())
    with col3:
        st.metric("Avg Rating", f"{filtered_df['Aggregate rating'].mean():.2f}")
    with col4:
        st.metric("Localities", filtered_df['Locality'].nunique())
    
    st.markdown("---")
    
    # Interactive Map
    st.markdown('<p class="subtitle">🗺️ Restaurant Density Map</p>', unsafe_allow_html=True)
    
    # Create map
    valid_coords = filtered_df[
        (filtered_df['Latitude'].notna()) & 
        (filtered_df['Longitude'].notna()) &
        (filtered_df['Latitude'] != 0) &
        (filtered_df['Longitude'] != 0)
    ]
    
    if len(valid_coords) > 0:
        center_lat = valid_coords['Latitude'].mean()
        center_lon = valid_coords['Longitude'].mean()
        
        # Map type selection
        map_type = st.radio("Map Type", ["Heatmap", "Markers"], horizontal=True)
        
        if map_type == "Heatmap":
            m = folium.Map(location=[center_lat, center_lon], zoom_start=11)
            heat_data = valid_coords[['Latitude', 'Longitude']].values.tolist()
            HeatMap(heat_data, radius=15, blur=10).add_to(m)
            st_folium(m, width=800, height=500)
        else:
            m = folium.Map(location=[center_lat, center_lon], zoom_start=11)
            marker_cluster = MarkerCluster().add_to(m)
            
            # Add markers for top restaurants
            top_restaurants = valid_coords.nlargest(50, 'Aggregate rating')
            for idx, row in top_restaurants.iterrows():
                popup_text = f"""
                <b>{row['Restaurant Name']}</b><br>
                ⭐ Rating: {row['Aggregate rating']}<br>
                🍽️ Cuisine: {row['Cuisines']}<br>
                💰 Cost: {row['Average Cost for two']}<br>
                📍 {row['Locality']}
                """
                folium.Marker(
                    location=[row['Latitude'], row['Longitude']],
                    popup=folium.Popup(popup_text, max_width=300),
                    icon=folium.Icon(color='green', icon='star')
                ).add_to(marker_cluster)
            
            st_folium(m, width=800, height=500)
    
    st.markdown("---")
    
    # Top Restaurants
    st.markdown('<p class="subtitle">🏆 Top Rated Restaurants</p>', unsafe_allow_html=True)
    
    top_restaurants = filtered_df.nlargest(10, 'Aggregate rating')[
        ['Restaurant Name', 'City', 'Cuisines', 'Aggregate rating', 'Average Cost for two', 'Locality']
    ]
    
    # Display as cards
    for idx, row in top_restaurants.iterrows():
        with st.container():
            st.markdown(f"""
            <div class="recommendation-card">
                <strong>{row['Restaurant Name']}</strong> ⭐ {row['Aggregate rating']}<br>
                <small>{row['Cuisines']} | 💰 {row['Average Cost for two']}</small><br>
                <small>📍 {row['Locality']}, {row['City']}</small>
            </div>
            """, unsafe_allow_html=True)

def show_opportunity_page(df, locality_opp):
    """Show the opportunity analysis page."""
    st.markdown('<p class="subtitle">🎯 Best Areas to Open a Restaurant</p>', unsafe_allow_html=True)
    
    # Get top opportunities
    top_opportunities = locality_opp.nlargest(20, 'Opportunity_Score')
    
    # Display as table
    st.dataframe(
        top_opportunities[['Locality', 'City', 'Opportunity_Score', 'Restaurant_Count', 
                          'Aggregate rating', 'Cuisine_Diversity']].rename(columns={
            'Locality': 'Area',
            'Opportunity_Score': 'Score',
            'Restaurant_Count': 'Restaurants',
            'Aggregate rating': 'Avg Rating',
            'Cuisine_Diversity': 'Cuisine Types'
        }),
        use_container_width=True
    )
    
    st.markdown("---")
    
    # Visualization
    col1, col2 = st.columns(2)
    
    with col1:
        # Top 10 bar chart
        top_10 = top_opportunities.head(10)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(top_10['Locality'][::-1], top_10['Opportunity_Score'][::-1], color='green')
        ax.set_xlabel('Opportunity Score')
        ax.set_title('Top 10 Best Locations')
        st.pyplot(fig)
    
    with col2:
        # Score distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(locality_opp['Opportunity_Score'], bins=20, color='steelblue', edgecolor='white')
        ax.set_xlabel('Opportunity Score')
        ax.set_ylabel('Number of Areas')
        ax.set_title('Opportunity Score Distribution')
        st.pyplot(fig)

def show_clustering_page(df, locality_features, cluster_labels):
    """Show the clustering analysis page."""
    st.markdown('<p class="subtitle">📊 Area Clustering Analysis</p>', unsafe_allow_html=True)
    
    # Cluster summary
    st.write("### Cluster Categories")
    
    for cluster, label in cluster_labels.items():
        cluster_data = locality_features[locality_features['Cluster'] == cluster]
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Cluster", label)
        with col2:
            st.metric("Areas", len(cluster_data))
        with col3:
            st.metric("Avg Rating", f"{cluster_data['Aggregate rating'].mean():.2f}")
        with col4:
            st.metric("Avg Cost", f"${cluster_data['Average Cost for two'].mean():.0f}")
    
    st.markdown("---")
    
    # Cluster visualization
    col1, col2 = st.columns(2)
    
    with col1:
        # Rating vs Price
        fig, ax = plt.subplots(figsize=(10, 6))
        scatter = ax.scatter(
            locality_features['Average Cost for two'],
            locality_features['Aggregate rating'],
            c=locality_features['Cluster'],
            cmap='viridis',
            alpha=0.6
        )
        ax.set_xlabel('Average Cost for Two')
        ax.set_ylabel('Average Rating')
        ax.set_title('Rating vs Price by Cluster')
        st.pyplot(fig)
    
    with col2:
        # Cluster distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        cluster_counts = locality_features['Cluster_Label'].value_counts()
        ax.barh(cluster_counts.index, cluster_counts.values, color='steelblue')
        ax.set_xlabel('Number of Localities')
        ax.set_title('Cluster Distribution')
        st.pyplot(fig)
    
    st.markdown("---")
    
    # Areas by cluster
    st.write("### Localities by Cluster")
    selected_cluster = st.selectbox("Select Cluster", list(cluster_labels.values()))
    
    cluster_areas = locality_features[locality_features['Cluster_Label'] == selected_cluster].head(10)
    st.dataframe(
        cluster_areas[['Locality', 'Aggregate rating', 'Average Cost for two', 
                      'Restaurant_Count', 'Cuisine_Diversity']].rename(columns={
            'Aggregate rating': 'Rating',
            'Average Cost for two': 'Cost',
            'Restaurant_Count': 'Count',
            'Cuisine_Diversity': 'Diversity'
        }),
        use_container_width=True
    )

def show_cuisine_page(df):
    """Show cuisine distribution analysis."""
    st.markdown('<p class="subtitle">🍜 Cuisine Distribution Analysis</p>', unsafe_allow_html=True)
    
    # Most popular cuisines
    all_cuisines = df['Cuisines_List'].explode()
    cuisine_counts = all_cuisines.value_counts().head(15)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(cuisine_counts.index[::-1], cuisine_counts.values[::-1], color='steelblue')
        ax.set_xlabel('Number of Restaurants')
        ax.set_title('Top 15 Most Popular Cuisines')
        st.pyplot(fig)
    
    with col2:
        # Pie chart
        fig, ax = plt.subplots(figsize=(10, 6))
        top_10 = cuisine_counts.head(10)
        ax.pie(top_10.values, labels=top_10.index, autopct='%1.1f%%', startangle=90)
        ax.set_title('Cuisine Distribution (Top 10)')
        st.pyplot(fig)
    
    st.markdown("---")
    
    # Cuisine by city
    st.write("### Most Popular Cuisine by City")
    
    city_cuisine = df.groupby('City').apply(
        lambda x: x['Cuisines_List'].explode().value_counts().head(1).to_dict()
    )
    
    city_data = []
    for city, cuisine_dict in city_cuisine.items():
        if cuisine_dict:
            cuisine = list(cuisine_dict.keys())[0]
            count = list(cuisine_dict.values())[0]
            city_data.append({'City': city, 'Top Cuisine': cuisine, 'Count': count})
    
    city_cuisine_df = pd.DataFrame(city_data).sort_values('Count', ascending=False).head(15)
    st.dataframe(city_cuisine_df, use_container_width=True)

def show_market_gap_page(df):
    """Show market gap analysis - identify missing cuisines in specific cities."""
    st.markdown('<p class="subtitle">🔎 Market Gap Analysis</p>', unsafe_allow_html=True)
    st.write("Identify cuisines that are missing or underrepresented in specific cities - these represent business opportunities!")
    
    # Get all cuisines
    all_cuisines = sorted(df['Cuisines_List'].explode().unique())
    all_cuisines = [c for c in all_cuisines if pd.notna(c) and c != 'Unknown']
    
    # Select city
    selected_city = st.selectbox("Select City to Analyze", sorted(df['City'].unique()))
    
    st.markdown("---")
    
    # Get cuisines present in selected city
    city_df = df[df['City'] == selected_city]
    present_cuisines = set(city_df['Cuisines_List'].explode().unique())
    present_cuisines.discard('Unknown')
    present_cuisines.discard(np.nan)
    
    # Get cuisine counts in the city
    city_cuisine_counts = city_df['Cuisines_List'].explode().value_counts()
    
    st.write(f"### 📊 Cuisines Present in {selected_city}")
    st.write(f"**{len(present_cuisines)}** different cuisines found in this city")
    
    # Show present cuisines
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("#### Top Cuisines in City")
        top_cuisines = city_cuisine_counts.head(15)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(top_cuisines.index[::-1], top_cuisines.values[::-1], color='steelblue')
        ax.set_xlabel('Number of Restaurants')
        ax.set_title(f'Top Cuisines in {selected_city}')
        st.pyplot(fig)
    
    with col2:
        st.write("#### Market Share")
        fig, ax = plt.subplots(figsize=(10, 6))
        top_8 = city_cuisine_counts.head(8)
        other_count = city_cuisine_counts.iloc[8:].sum() if len(city_cuisine_counts) > 8 else 0
        if other_count > 0:
            pie_data = list(top_8.values) + [other_count]
            pie_labels = list(top_8.index) + ['Others']
        else:
            pie_data = list(top_8.values)
            pie_labels = list(top_8.index)
        ax.pie(pie_data, labels=pie_labels, autopct='%1.1f%%', startangle=90)
        ax.set_title(f'Cuisine Market Share in {selected_city}')
        st.pyplot(fig)
    
    st.markdown("---")
    
    # Find missing cuisines (gaps)
    st.write(f"### 🎯 Market Gaps in {selected_city}")
    
    # Calculate cuisine presence across all cities
    global_cuisine_count = df['Cuisines_List'].explode().value_counts()
    
    # Find cuisines that are popular globally but missing in this city
    missing_opportunities = []
    
    for cuisine in all_cuisines:
        if cuisine not in present_cuisines:
            # This cuisine is missing in the city
            global_popularity = global_cuisine_count.get(cuisine, 0)
            # Find cities where this cuisine is most popular
            cuisine_cities = df[df['Cuisines_List'].apply(lambda x: cuisine in x)].groupby('City').size()
            top_cities = cuisine_cities.sort_values(ascending=False).head(5) if len(cuisine_cities) > 0 else pd.Series()
            
            missing_opportunities.append({
                'Cuisine': cuisine,
                'Global Popularity': global_popularity,
                'Cities with Most': ', '.join(top_cities.index.tolist()) if len(top_cities) > 0 else 'N/A',
                'Opportunity': 'High' if global_popularity > 500 else ('Medium' if global_popularity > 100 else 'Low')
            })
    
    # Create dataframe and sort by global popularity
    gap_df = pd.DataFrame(missing_opportunities)
    gap_df = gap_df.sort_values('Global Popularity', ascending=False)
    
    # Show high opportunity gaps
    high_opp = gap_df[gap_df['Opportunity'] == 'High'].head(20)
    
    if len(high_opp) > 0:
        st.write("#### 🚀 High Opportunity Cuisines (Popular globally but missing here)")
        st.dataframe(
            high_opp[['Cuisine', 'Global Popularity', 'Cities with Most', 'Opportunity']],
            use_container_width=True
        )
        
        # Visualization
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.barh(high_opp['Cuisine'].head(15)[::-1], high_opp['Global Popularity'].head(15)[::-1], color='green')
        ax.set_xlabel('Global Number of Restaurants')
        ax.set_title(f'High Opportunity Missing Cuisines in {selected_city}')
        st.pyplot(fig)
    
    st.markdown("---")
    
    # Compare with other cities
    st.write(f"### 🏙️ Compare with Other Cities")
    
    compare_cities = st.multiselect(
        "Select cities to compare cuisine diversity",
        sorted(df['City'].unique()),
        default=[selected_city, df['City'].unique()[0]] if len(df['City'].unique()) > 1 else [selected_city]
    )
    
    if compare_cities:
        # Create comparison data
        comparison_data = []
        for city in compare_cities:
            city_cuisines = df[df['City'] == city]['Cuisines_List'].explode().nunique()
            city_restaurants = len(df[df['City'] == city])
            city_avg_rating = df[df['City'] == city]['Aggregate rating'].mean()
            comparison_data.append({
                'City': city,
                'Total Restaurants': city_restaurants,
                'Unique Cuisines': city_cuisines,
                'Avg Rating': round(city_avg_rating, 2)
            })
        
        comp_df = pd.DataFrame(comparison_data)
        st.dataframe(comp_df, use_container_width=True)
        
        # Visualize comparison
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].bar(comp_df['City'], comp_df['Unique Cuisines'], color='steelblue')
        axes[0].set_xlabel('City')
        axes[0].set_ylabel('Number of Unique Cuisines')
        axes[0].set_title('Cuisine Diversity by City')
        axes[0].tick_params(axis='x', rotation=45)
        
        axes[1].bar(comp_df['City'], comp_df['Total Restaurants'], color='green')
        axes[1].set_xlabel('City')
        axes[1].set_ylabel('Number of Restaurants')
        axes[1].set_title('Restaurant Count by City')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    st.markdown("---")
    
    # Under-served areas in the city
    st.write(f"### 📍 Under-Served Areas in {selected_city}")
    
    city_localities = city_df.groupby('Locality').agg({
        'Restaurant ID': 'count',
        'Aggregate rating': 'mean',
        'Cuisine_Count': 'mean'
    }).reset_index()
    city_localities.columns = ['Locality', 'Restaurant Count', 'Avg Rating', 'Avg Cuisines']
    
    # Low restaurant count areas
    low_density = city_localities[city_localities['Restaurant Count'] <= 3].sort_values('Restaurant Count')
    
    if len(low_density) > 0:
        st.write("#### 🎯 Low Competition Areas (3 or fewer restaurants)")
        st.dataframe(
            low_density[['Locality', 'Restaurant Count', 'Avg Rating', 'Avg Cuisines']],
            use_container_width=True
        )
        
        st.info("💡 These areas have low competition and could be good locations for new restaurants!")
    else:
        st.write("No low-density areas found in this city.")

def show_recommendation_page(df, locality_opp):
    """Show the recommendation system page."""
    st.markdown('<p class="subtitle">🔍 Restaurant & Location Recommendations</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Find Restaurants")
        rec_cuisine = st.selectbox("Preferred Cuisine", ['All'] + sorted(df['Cuisines_List'].explode().unique()))
        rec_budget = st.selectbox("Budget", ['All', 'Budget (1-2)', 'Mid-Range (3)', 'Premium (4)'])
        rec_city = st.selectbox("City", ['All'] + sorted(df['City'].unique()))
    
    with col2:
        st.write("### Find Location")
        loc_cuisine = st.selectbox("Cuisine Interest", ['All'] + sorted(df['Cuisines_List'].explode().unique()))
        loc_city = st.selectbox("Target City", ['All'] + sorted(df['City'].unique()))
    
    st.markdown("---")
    
    # Restaurant recommendations
    st.write("### 🍽️ Restaurant Recommendations")
    
    rec_df = df.copy()
    if rec_cuisine != 'All':
        rec_df = rec_df[rec_df['Cuisines'].str.contains(rec_cuisine, case=False, na=False)]
    if rec_budget != 'All':
        if rec_budget == 'Budget (1-2)':
            rec_df = rec_df[rec_df['Price range'] <= 2]
        elif rec_budget == 'Mid-Range (3)':
            rec_df = rec_df[rec_df['Price range'] == 3]
        elif rec_budget == 'Premium (4)':
            rec_df = rec_df[rec_df['Price range'] >= 4]
    if rec_city != 'All':
        rec_df = rec_df[rec_df['City'] == rec_city]
    
    rec_df = rec_df.sort_values(['Aggregate rating', 'Votes'], ascending=[False, False]).head(10)
    
    for idx, row in rec_df.iterrows():
        st.markdown(f"""
        <div class="recommendation-card">
            <strong>{row['Restaurant Name']}</strong> ⭐ {row['Aggregate rating']} | 🗳️ {row['Votes']} votes<br>
            <small>{row['Cuisines']} | 💰 {row['Average Cost for two']} | {row['Price_Level']}</small><br>
            <small>📍 {row['Locality']}, {row['City']}</small>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Location recommendations
    st.write("### 📍 Best Areas to Open a Restaurant")
    
    loc_df = locality_opp.copy()
    if loc_city != 'All':
        loc_df = loc_df[loc_df['City'] == loc_city]
    
    loc_df = loc_df.sort_values('Opportunity_Score', ascending=False).head(10)
    
    st.dataframe(
        loc_df[['Locality', 'City', 'Opportunity_Score', 'Restaurant_Count', 
                'Aggregate rating', 'Cuisine_Diversity']].rename(columns={
            'Locality': 'Area',
            'Opportunity_Score': 'Score',
            'Restaurant_Count': 'Restaurants',
            'Aggregate rating': 'Avg Rating',
            'Cuisine_Diversity': 'Cuisine Types'
        }),
        use_container_width=True
    )

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    """Main Streamlit app."""
    # Load data
    df, locality_opp = load_data()
    locality_features, cluster_labels = perform_clustering(df)
    
    # Create sidebar
    filters = create_sidebar_filters(df)
    
    # Navigation
    pages = {
        'Home': show_home_page,
        'Opportunity Analysis': show_opportunity_page,
        'Clustering': show_clustering_page,
        'Cuisine Analysis': show_cuisine_page,
        'Market Gap Analysis': show_market_gap_page,
        'Recommendations': show_recommendation_page
    }
    
    selected_page = st.sidebar.radio("Navigation", list(pages.keys()))
    
    # Show selected page
    if selected_page == 'Home':
        show_home_page(df, filters)
    elif selected_page == 'Opportunity Analysis':
        show_opportunity_page(df, locality_opp)
    elif selected_page == 'Clustering':
        show_clustering_page(df, locality_features, cluster_labels)
    elif selected_page == 'Cuisine Analysis':
        show_cuisine_page(df)
    elif selected_page == 'Market Gap Analysis':
        show_market_gap_page(df)
    elif selected_page == 'Recommendations':
        show_recommendation_page(df, locality_opp)

if __name__ == "__main__":
    main()
