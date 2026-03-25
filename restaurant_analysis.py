"""
Geo-Based Restaurant Intelligence & Location Recommendation System
====================================================================
A comprehensive data-driven system that analyzes restaurant distribution
using geospatial data to identify opportunities and recommend locations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import HeatMap, MarkerCluster
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
import os

warnings.filterwarnings('ignore')

# Set visualization style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ============================================================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================================================

def load_and_preprocess_data(filepath):
    """Load and preprocess the restaurant dataset."""
    print("=" * 60)
    print("LOADING AND PREPROCESSING DATA")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv(filepath)
    print(f"Original dataset shape: {df.shape}")
    print(f"\nColumn names:\n{df.columns.tolist()}")
    print(f"\nData types:\n{df.dtypes}")
    
    # Display missing values
    print(f"\nMissing values:\n{df.isnull().sum()}")
    
    # Handle missing values
    # Fill numeric columns with median
    numeric_cols = ['Average Cost for two', 'Aggregate rating', 'Votes', 
                    'Longitude', 'Latitude', 'Price range']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())
    
    # Fill categorical columns with mode or 'Unknown'
    categorical_cols = ['City', 'Locality', 'Cuisines', 'Restaurant Name']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
    
    # Remove duplicates
    initial_count = len(df)
    df = df.drop_duplicates()
    print(f"\nRemoved {initial_count - len(df)} duplicate rows")
    
    # Convert cuisines to list format
    df['Cuisines_List'] = df['Cuisines'].apply(
        lambda x: [c.strip() for c in str(x).split(',')] if pd.notna(x) else []
    )
    
    # Count number of cuisines
    df['Cuisine_Count'] = df['Cuisines_List'].apply(len)
    
    # Convert categorical columns
    df['Has Table booking'] = df['Has Table booking'].map({'Yes': 1, 'No': 0})
    df['Has Online delivery'] = df['Has Online delivery'].map({'Yes': 1, 'No': 0})
    df['Is delivering now'] = df['Is delivering now'].map({'Yes': 1, 'No': 0})
    
    # Fill any remaining NaN values
    df = df.fillna(0)
    
    print(f"\nFinal dataset shape: {df.shape}")
    print(f"\nPreprocessing complete!")
    
    return df

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

def engineer_features(df):
    """Create new features for analysis."""
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)
    
    # Restaurant Density per Area (locality)
    locality_density = df.groupby('Locality').size().reset_index(name='Restaurant_Count')
    df = df.merge(locality_density, on='Locality', how='left')
    
    # Average Rating per Area
    locality_rating = df.groupby('Locality')['Aggregate rating'].mean().reset_index(
        name='Avg_Rating_Locality'
    )
    df = df.merge(locality_rating, on='Locality', how='left')
    
    # Cuisine Diversity Score (unique cuisines per locality)
    def get_unique_cuisines(locality):
        cuisines = df[df['Locality'] == locality]['Cuisines_List'].explode()
        return cuisines.nunique()
    
    locality_diversity = df.groupby('Locality').apply(
        lambda x: x['Cuisines_List'].explode().nunique()
    ).reset_index(name='Cuisine_Diversity')
    df = df.merge(locality_diversity, on='Locality', how='left')
    
    # Price Level Indicator
    df['Price_Level'] = df['Price range'].apply(
        lambda x: 'Budget' if x <= 2 else ('Premium' if x >= 4 else 'Mid-Range')
    )
    
    # Average price per locality
    locality_price = df.groupby('Locality')['Average Cost for two'].mean().reset_index(
        name='Avg_Price_Locality'
    )
    df = df.merge(locality_price, on='Locality', how='left')
    
    # City-level aggregations
    city_stats = df.groupby('City').agg({
        'Restaurant ID': 'count',
        'Aggregate rating': 'mean',
        'Average Cost for two': 'mean'
    }).reset_index()
    city_stats.columns = ['City', 'City_Restaurant_Count', 'City_Avg_Rating', 'City_Avg_Price']
    df = df.merge(city_stats, on='City', how='left')
    
    print(f"Created features: Restaurant_Count, Avg_Rating_Locality, Cuisine_Diversity, Price_Level, Avg_Price_Locality, City-level stats")
    print(f"Dataset shape after feature engineering: {df.shape}")
    
    return df

# ============================================================================
# 3. GEOSPATIAL VISUALIZATION
# ============================================================================

def create_heatmap(df, output_path='heatmap.html'):
    """Create a heatmap of restaurant density."""
    print("\n" + "=" * 60)
    print("CREATING HEATMAP")
    print("=" * 60)
    
    # Filter valid coordinates
    valid_coords = df[(df['Latitude'].notna()) & (df['Longitude'].notna())]
    valid_coords = valid_coords[(valid_coords['Latitude'] != 0) & (valid_coords['Longitude'] != 0)]
    
    # Calculate center
    center_lat = valid_coords['Latitude'].mean()
    center_lon = valid_coords['Longitude'].mean()
    
    # Create map
    m = folium.Map(location=[center_lat, center_lon], zoom_start=10)
    
    # Prepare heat data
    heat_data = valid_coords[['Latitude', 'Longitude']].values.tolist()
    
    # Add heatmap
    HeatMap(heat_data, radius=15, blur=10).add_to(m)
    
    # Save map
    m.save(output_path)
    print(f"Heatmap saved to {output_path}")
    
    return m

def create_marker_map(df, output_path='marker_map.html', top_n=50):
    """Create a marker map showing top-rated restaurants."""
    print("\n" + "=" * 60)
    print("CREATING MARKER MAP")
    print("=" * 60)
    
    # Get top-rated restaurants
    top_rated = df.nlargest(top_n, 'Aggregate rating')
    valid_coords = top_rated[(top_rated['Latitude'].notna()) & (top_rated['Longitude'].notna())]
    valid_coords = valid_coords[(valid_coords['Latitude'] != 0) & (valid_coords['Longitude'] != 0)]
    
    # Calculate center
    center_lat = valid_coords['Latitude'].mean()
    center_lon = valid_coords['Longitude'].mean()
    
    # Create map
    m = folium.Map(location=[center_lat, center_lon], zoom_start=10)
    
    # Add markers
    for idx, row in valid_coords.iterrows():
        popup_text = f"""
        <b>{row['Restaurant Name']}</b><br>
        Rating: {row['Aggregate rating']}<br>
        Cuisine: {row['Cuisines']}<br>
        Cost for two: {row['Average Cost for two']}<br>
        Locality: {row['Locality']}
        """
        folium.Marker(
            location=[row['Latitude'], row['Longitude']],
            popup=folium.Popup(popup_text, max_width=300),
            icon=folium.Icon(color='green', icon='star')
        ).add_to(m)
    
    # Save map
    m.save(output_path)
    print(f"Marker map saved to {output_path}")
    
    return m

# ============================================================================
# 4. CUISINE DISTRIBUTION ANALYSIS
# ============================================================================

def analyze_cuisine_distribution(df):
    """Analyze cuisine distribution across locations."""
    print("\n" + "=" * 60)
    print("CUISINE DISTRIBUTION ANALYSIS")
    print("=" * 60)
    
    # Most popular cuisines overall
    all_cuisines = df['Cuisines_List'].explode()
    cuisine_counts = all_cuisines.value_counts().head(20)
    print("\nTop 20 Most Popular Cuisines:")
    print(cuisine_counts)
    
    # Most popular cuisine per city
    print("\nMost Popular Cuisine per City:")
    for city in df['City'].unique()[:10]:  # Top 10 cities
        city_df = df[df['City'] == city]
        city_cuisines = city_df['Cuisines_List'].explode()
        if len(city_cuisines) > 0:
            top_cuisine = city_cuisines.value_counts().head(1)
            print(f"  {city}: {top_cuisine.index[0]} ({top_cuisine.values[0]} restaurants)")
    
    # Cuisine distribution by city
    city_cuisine = df.groupby('City').apply(
        lambda x: x['Cuisines_List'].explode().value_counts().head(3).to_dict()
    ).to_dict()
    
    return cuisine_counts, city_cuisine

def visualize_cuisine_distribution(df):
    """Create visualizations for cuisine distribution."""
    print("\n" + "=" * 60)
    print("VISUALIZING CUISINE DISTRIBUTION")
    print("=" * 60)
    
    # Most popular cuisines
    all_cuisines = df['Cuisines_List'].explode()
    cuisine_counts = all_cuisines.value_counts().head(15)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar chart
    axes[0].barh(cuisine_counts.index[::-1], cuisine_counts.values[::-1], color='steelblue')
    axes[0].set_xlabel('Number of Restaurants')
    axes[0].set_title('Top 15 Most Popular Cuisines')
    
    # Pie chart (top 10)
    top_10 = cuisine_counts.head(10)
    axes[1].pie(top_10.values, labels=top_10.index, autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Cuisine Distribution (Top 10)')
    
    plt.tight_layout()
    plt.savefig('cuisine_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Cuisine distribution chart saved to cuisine_distribution.png")
    
    return cuisine_counts

# ============================================================================
# 5. AREA CLUSTERING (MACHINE LEARNING)
# ============================================================================

def cluster_areas(df):
    """Cluster areas into business categories using KMeans."""
    print("\n" + "=" * 60)
    print("AREA CLUSTERING (KMEANS)")
    print("=" * 60)
    
    # Aggregate data by locality
    locality_features = df.groupby('Locality').agg({
        'Aggregate rating': 'mean',
        'Average Cost for two': 'mean',
        'Restaurant_Count': 'first',
        'Cuisine_Diversity': 'first',
        'Has Online delivery': 'mean',
        'Has Table booking': 'mean',
        'Votes': 'mean'
    }).reset_index()
    
    # Select features for clustering
    features = ['Aggregate rating', 'Average Cost for two', 'Restaurant_Count', 
                'Cuisine_Diversity', 'Has Online delivery', 'Has Table booking']
    
    X = locality_features[features].fillna(0)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply KMeans with 4 clusters
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    locality_features['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # Analyze clusters
    cluster_analysis = locality_features.groupby('Cluster').agg({
        'Aggregate rating': 'mean',
        'Average Cost for two': 'mean',
        'Restaurant_Count': 'mean',
        'Cuisine_Diversity': 'mean',
        'Has Online delivery': 'mean',
        'Has Table booking': 'mean'
    })
    
    print("\nCluster Analysis:")
    print(cluster_analysis)
    
    # Assign meaningful labels based on cluster characteristics
    cluster_labels = {}
    for cluster in range(4):
        cluster_data = cluster_analysis.loc[cluster]
        
        if cluster_data['Average Cost for two'] > cluster_analysis['Average Cost for two'].median():
            if cluster_data['Aggregate rating'] > cluster_analysis['Aggregate rating'].median():
                cluster_labels[cluster] = 'Premium Dining Zones 💎'
            else:
                cluster_labels[cluster] = 'Budget Food Hubs 🍔'
        else:
            if cluster_data['Has Online delivery'] > cluster_analysis['Has Online delivery'].median():
                cluster_labels[cluster] = 'Delivery-Oriented Areas 🚚'
            else:
                cluster_labels[cluster] = 'Underserved Locations 🌱'
    
    locality_features['Cluster_Label'] = locality_features['Cluster'].map(cluster_labels)
    
    print("\nCluster Labels:")
    for cluster, label in cluster_labels.items():
        count = (locality_features['Cluster'] == cluster).sum()
        print(f"  Cluster {cluster}: {label} ({count} localities)")
    
    # Merge back to main dataframe
    df = df.merge(locality_features[['Locality', 'Cluster', 'Cluster_Label']], on='Locality', how='left')
    
    return df, locality_features, cluster_labels

def visualize_clusters(locality_features):
    """Visualize clustering results."""
    print("\n" + "=" * 60)
    print("VISUALIZING CLUSTERS")
    print("=" * 60)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Rating vs Price
    scatter = axes[0, 0].scatter(
        locality_features['Average Cost for two'],
        locality_features['Aggregate rating'],
        c=locality_features['Cluster'],
        cmap='viridis',
        alpha=0.6
    )
    axes[0, 0].set_xlabel('Average Cost for Two')
    axes[0, 0].set_ylabel('Average Rating')
    axes[0, 0].set_title('Rating vs Price by Cluster')
    
    # Restaurant Count vs Cuisine Diversity
    axes[0, 1].scatter(
        locality_features['Restaurant_Count'],
        locality_features['Cuisine_Diversity'],
        c=locality_features['Cluster'],
        cmap='viridis',
        alpha=0.6
    )
    axes[0, 1].set_xlabel('Restaurant Count')
    axes[0, 1].set_ylabel('Cuisine Diversity')
    axes[0, 1].set_title('Density vs Cuisine Diversity')
    
    # Cluster distribution
    cluster_counts = locality_features['Cluster_Label'].value_counts()
    axes[1, 0].barh(cluster_counts.index, cluster_counts.values, color='steelblue')
    axes[1, 0].set_xlabel('Number of Localities')
    axes[1, 0].set_title('Cluster Distribution')
    
    # Online delivery vs Table booking
    for cluster in locality_features['Cluster'].unique():
        cluster_data = locality_features[locality_features['Cluster'] == cluster]
        axes[1, 1].scatter(
            cluster_data['Has Online delivery'],
            cluster_data['Has Table booking'],
            label=f'Cluster {cluster}',
            alpha=0.6
        )
    axes[1, 1].set_xlabel('Online Delivery Rate')
    axes[1, 1].set_ylabel('Table Booking Rate')
    axes[1, 1].set_title('Service Features by Cluster')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('cluster_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Cluster visualization saved to cluster_visualization.png")
    
    return fig

# ============================================================================
# 6. OPPORTUNITY SCORE
# ============================================================================

def calculate_opportunity_score(df):
    """Calculate opportunity score for each locality."""
    print("\n" + "=" * 60)
    print("CALCULATING OPPORTUNITY SCORES")
    print("=" * 60)
    
    # Aggregate by locality
    locality_opportunity = df.groupby('Locality').agg({
        'Aggregate rating': 'mean',
        'Restaurant_Count': 'first',
        'Cuisine_Diversity': 'first',
        'Average Cost for two': 'mean',
        'City': 'first'
    }).reset_index()
    
    # Normalize each factor to 0-1 scale
    # Lower density is better (more opportunity)
    locality_opportunity['Density_Score'] = 1 - (
        (locality_opportunity['Restaurant_Count'] - locality_opportunity['Restaurant_Count'].min()) /
        (locality_opportunity['Restaurant_Count'].max() - locality_opportunity['Restaurant_Count'].min() + 1)
    )
    
    # Higher rating is better (quality market)
    locality_opportunity['Rating_Score'] = (
        (locality_opportunity['Aggregate rating'] - locality_opportunity['Aggregate rating'].min()) /
        (locality_opportunity['Aggregate rating'].max() - locality_opportunity['Aggregate rating'].min() + 1)
    )
    
    # Lower cuisine diversity = more opportunity (less competition in specific cuisines)
    locality_opportunity['Diversity_Score'] = 1 - (
        (locality_opportunity['Cuisine_Diversity'] - locality_opportunity['Cuisine_Diversity'].min()) /
        (locality_opportunity['Cuisine_Diversity'].max() - locality_opportunity['Cuisine_Diversity'].min() + 1)
    )
    
    # Calculate final opportunity score
    # Weights: Density (40%), Rating (30%), Diversity (30%)
    locality_opportunity['Opportunity_Score'] = (
        0.4 * locality_opportunity['Density_Score'] +
        0.3 * locality_opportunity['Rating_Score'] +
        0.3 * locality_opportunity['Diversity_Score']
    ) * 100
    
    # Rank localities
    locality_opportunity['Rank'] = locality_opportunity['Opportunity_Score'].rank(ascending=False)
    
    # Get top opportunities
    top_opportunities = locality_opportunity.nlargest(20, 'Opportunity_Score')
    
    print("\nTop 20 Best Locations to Open a Restaurant:")
    print(top_opportunities[['Locality', 'City', 'Opportunity_Score', 'Restaurant_Count', 'Aggregate rating']].to_string())
    
    # Merge back to main dataframe
    df = df.merge(
        locality_opportunity[['Locality', 'Opportunity_Score', 'Rank']], 
        on='Locality', 
        how='left'
    )
    
    return df, locality_opportunity

def visualize_opportunity_scores(locality_opportunity):
    """Visualize opportunity scores."""
    print("\n" + "=" * 60)
    print("VISUALIZING OPPORTUNITY SCORES")
    print("=" * 60)
    
    # Top 20 opportunities
    top_20 = locality_opportunity.nlargest(20, 'Opportunity_Score')
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Bar chart of top opportunities
    axes[0].barh(top_20['Locality'][::-1], top_20['Opportunity_Score'][::-1], color='green')
    axes[0].set_xlabel('Opportunity Score')
    axes[0].set_title('Top 20 Best Locations to Open a Restaurant')
    
    # Scatter plot: Opportunity vs Density
    axes[1].scatter(
        locality_opportunity['Restaurant_Count'],
        locality_opportunity['Opportunity_Score'],
        c=locality_opportunity['Aggregate rating'],
        cmap='RdYlGn',
        alpha=0.6
    )
    axes[1].set_xlabel('Restaurant Density')
    axes[1].set_ylabel('Opportunity Score')
    axes[1].set_title('Opportunity Score vs Restaurant Density\n(Color = Avg Rating)')
    
    plt.tight_layout()
    plt.savefig('opportunity_scores.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Opportunity scores visualization saved to opportunity_scores.png")
    
    return fig

# ============================================================================
# 7. RECOMMENDATION SYSTEM
# ============================================================================

def recommend_restaurants(df, cuisine=None, budget=None, city=None, top_n=10):
    """Recommend restaurants based on user preferences."""
    print("\n" + "=" * 60)
    print("RESTAURANT RECOMMENDATIONS")
    print("=" * 60)
    
    recommendations = df.copy()
    
    # Filter by cuisine
    if cuisine:
        recommendations = recommendations[
            recommendations['Cuisines'].str.contains(cuisine, case=False, na=False)
        ]
    
    # Filter by budget (price range)
    if budget:
        if budget == 'low':
            recommendations = recommendations[recommendations['Price range'] <= 2]
        elif budget == 'medium':
            recommendations = recommendations[(recommendations['Price range'] > 2) & (recommendations['Price range'] < 4)]
        elif budget == 'high':
            recommendations = recommendations[recommendations['Price range'] >= 4]
    
    # Filter by city
    if city:
        recommendations = recommendations[recommendations['City'] == city]
    
    # Sort by rating and votes
    recommendations = recommendations.sort_values(
        by=['Aggregate rating', 'Votes'], 
        ascending=[False, False]
    ).head(top_n)
    
    print(f"\nFound {len(recommendations)} recommendations")
    if len(recommendations) > 0:
        print(recommendations[['Restaurant Name', 'City', 'Cuisines', 'Aggregate rating', 'Average Cost for two']].to_string())
    
    return recommendations

def recommend_areas(locality_opportunity, cuisine=None, city=None, top_n=5):
    """Recommend areas to open a new restaurant."""
    print("\n" + "=" * 60)
    print("AREA RECOMMENDATIONS")
    print("=" * 60)
    
    areas = locality_opportunity.copy()
    
    # Filter by city
    if city:
        areas = areas[areas['City'] == city]
    
    # Sort by opportunity score
    areas = areas.sort_values('Opportunity_Score', ascending=False).head(top_n)
    
    print(f"\nTop {top_n} recommended areas:")
    print(areas[['Locality', 'City', 'Opportunity_Score', 'Restaurant_Count', 'Aggregate rating']].to_string())
    
    return areas

# ============================================================================
# 8. MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("GEO-BASED RESTAURANT INTELLIGENCE & LOCATION RECOMMENDATION SYSTEM")
    print("=" * 80)
    
    # Load and preprocess data
    df = load_and_preprocess_data('Dataset .csv')
    
    # Feature engineering
    df = engineer_features(df)
    
    # Geospatial visualization
    create_heatmap(df, 'restaurant_heatmap.html')
    create_marker_map(df, 'restaurant_markers.html')
    
    # Cuisine distribution analysis
    cuisine_counts, city_cuisine = analyze_cuisine_distribution(df)
    visualize_cuisine_distribution(df)
    
    # Area clustering
    df, locality_features, cluster_labels = cluster_areas(df)
    visualize_clusters(locality_features)
    
    # Opportunity score
    df, locality_opportunity = calculate_opportunity_score(df)
    visualize_opportunity_scores(locality_opportunity)
    
    # Example recommendations
    print("\n" + "=" * 80)
    print("EXAMPLE RECOMMENDATIONS")
    print("=" * 80)
    
    # Recommend restaurants
    recs = recommend_restaurants(df, cuisine='Italian', budget='medium', city='Makati City')
    
    # Recommend areas
    areas = recommend_areas(locality_opportunity, city='Makati City')
    
    # Save processed data
    df.to_csv('processed_restaurant_data.csv', index=False)
    locality_opportunity.to_csv('locality_opportunity_scores.csv', index=False)
    locality_features.to_csv('locality_clusters.csv', index=False)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - restaurant_heatmap.html (Interactive heatmap)")
    print("  - restaurant_markers.html (Top restaurants marker map)")
    print("  - cuisine_distribution.png (Cuisine distribution charts)")
    print("  - cluster_visualization.png (Cluster analysis charts)")
    print("  - opportunity_scores.png (Opportunity score charts)")
    print("  - processed_restaurant_data.csv (Processed dataset)")
    print("  - locality_opportunity_scores.csv (Opportunity scores by locality)")
    print("  - locality_clusters.csv (Cluster assignments)")
    
    return df, locality_opportunity, locality_features

if __name__ == "__main__":
    df, locality_opportunity, locality_features = main()
