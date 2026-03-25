# 🍽️ Geo-Based Restaurant Intelligence & Location Recommendation System

A comprehensive data-driven system that analyzes restaurant distribution using geospatial data (latitude & longitude) to identify high-density and low-density food areas, analyze cuisine distribution, cluster areas into business categories, and recommend the best locations to open a new restaurant based on opportunity scores.

## 📊 Project Overview

This project provides:
- **Data Preprocessing**: Handle missing values, convert cuisines, normalize data, remove duplicates
- **Feature Engineering**: Restaurant density, cuisine diversity, price levels, ratings
- **Geospatial Visualization**: Interactive heatmaps and marker maps using Folium
- **Cuisine Distribution Analysis**: Most popular cuisines per city/locality
- **Area Clustering**: KMeans clustering to identify Premium, Budget, Delivery, and Underserved areas
- **Opportunity Score**: Calculate the best locations to open a restaurant
- **Recommendation System**: Find restaurants and locations based on preferences
- **Interactive Web App**: Streamlit-based UI with filters and visualizations

## 🛠️ Tech Stack

- **Python**: Core programming language
- **Pandas & NumPy**: Data processing
- **Matplotlib & Seaborn**: Static visualizations
- **Plotly**: Interactive charts
- **Folium**: Maps and heatmaps
- **Scikit-learn**: Machine learning (KMeans clustering)
- **Streamlit**: Web application interface

## 📁 Project Structure

```
/Users/ashwinkallaje/Documents/tp/rest/
├── Dataset .csv                    # Original restaurant dataset
├── restaurant_analysis.py          # Main analysis script
├── app.py                          # Streamlit web application
├── venv/                           # Virtual environment
├── restaurant_heatmap.html         # Generated heatmap
├── restaurant_markers.html         # Generated marker map
├── cuisine_distribution.png        # Cuisine analysis chart
├── cluster_visualization.png       # Cluster analysis chart
├── opportunity_scores.png          # Opportunity score chart
├── processed_restaurant_data.csv   # Processed dataset
├── locality_opportunity_scores.csv # Opportunity scores by locality
├── locality_clusters.csv           # Cluster assignments
└── README.md                       # This file
```

## 🚀 Installation & Setup

### 1. Create Virtual Environment (if not already created)

```bash
cd /Users/ashwinkallaje/Documents/tp/rest
python3 -m venv venv
```

### 2. Activate Virtual Environment

```bash
# On macOS/Linux
source venv/bin/activate

# On Windows
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn plotly folium scikit-learn streamlit streamlit-folium
```

## 📊 Running the Analysis

### Option 1: Run the Analysis Script

This will perform all analysis and generate visualizations:

```bash
source venv/bin/activate
python restaurant_analysis.py
```

**Generated Outputs:**
- `restaurant_heatmap.html` - Interactive heatmap of restaurant density
- `restaurant_markers.html` - Marker map with top-rated restaurants
- `cuisine_distribution.png` - Cuisine distribution charts
- `cluster_visualization.png` - Cluster analysis visualizations
- `opportunity_scores.png` - Opportunity score charts
- `processed_restaurant_data.csv` - Processed dataset with features
- `locality_opportunity_scores.csv` - Opportunity scores by locality
- `locality_clusters.csv` - Cluster assignments

### Option 2: Run the Streamlit Web App

Start the interactive web application:

```bash
source venv/bin/activate
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 🎯 Features of the Streamlit App

### 1. Home Page
- Dashboard with key metrics (total restaurants, cities, avg rating)
- Interactive map with heatmap and marker views
- Top-rated restaurants display

### 2. Opportunity Analysis
- Best areas to open a restaurant ranked by opportunity score
- Visual charts showing opportunity distribution

### 3. Clustering Analysis
- Four cluster categories:
  - 💎 Premium Dining Zones
  - 🍔 Budget Food Hubs
  - 🚚 Delivery-Oriented Areas
  - 🌱 Underserved Locations
- Cluster visualization and locality breakdown

### 4. Cuisine Analysis
- Most popular cuisines visualization
- Top cuisine by city

### 5. Recommendations
- Find restaurants by cuisine, budget, and city
- Find best areas to open a restaurant based on opportunity score

## 🔍 How to Use the Recommendation System

### Finding Restaurants
1. Select "Recommendations" from the sidebar
2. Choose preferred cuisine (or "All")
3. Select budget range (Budget/Mid-Range/Premium)
4. Select city
5. View top matching restaurants

### Finding Location to Open
1. Select "Recommendations" from the sidebar
2. Choose cuisine interest
3. Select target city
4. View top areas ranked by opportunity score

## 📈 Key Metrics & Formulas

### Opportunity Score Formula
```
Opportunity Score = (0.4 × Density_Score) + (0.3 × Rating_Score) + (0.3 × Diversity_Score) × 100

Where:
- Density_Score = 1 - normalized restaurant count (lower density = higher score)
- Rating_Score = normalized average rating (higher rating = higher score)
- Diversity_Score = 1 - normalized cuisine diversity (less diversity = higher opportunity)
```

### Cluster Labels
- **Premium Dining**: High cost + High rating
- **Budget Food Hubs**: High cost + Low rating
- **Delivery-Oriented**: Low cost + High delivery rate
- **Underserved**: Low cost + Low density

## 📊 Dataset Description

The dataset contains 9,551 restaurants with:
- Restaurant details (name, cuisines, cost, rating, votes)
- Location data (latitude, longitude, city, locality)
- Services (online delivery, table booking)
- Price range (1-4)

## 🧪 Testing

To verify the system is working correctly:

1. **Run Analysis Script**:
   ```bash
   python restaurant_analysis.py
   ```
   Should complete without errors and generate all output files.

2. **Run Streamlit App**:
   ```bash
   streamlit run app.py
   ```
   Should open in browser without errors.

3. **Test Filters**:
   - Try different city filters
   - Try different cuisine filters
   - Try different price range filters

4. **Test Recommendations**:
   - Search for specific cuisines
   - Check opportunity scores for different cities

## 🔧 Troubleshooting

### Common Issues

1. **Module not found**: Ensure virtual environment is activated
2. **Map not loading**: Check internet connection for map tiles
3. **Slow performance**: Use filters to reduce data scope
4. **Encoding issues**: Dataset uses UTF-8 encoding

### Performance Tips

- Use filters to narrow down data
- The app caches data for faster reloads
- Large datasets may take time to process

## 📝 License

This project is for educational and demonstration purposes.

## 👨‍💻 Author

Created as a comprehensive data science project demonstrating geospatial analysis, machine learning clustering, and interactive web application development.

## 🎉 Bonus Features Implemented

- ✅ Interactive heatmap and marker maps
- ✅ Top-rated restaurants with popup information
- ✅ Cuisine distribution analysis with visualizations
- ✅ Area clustering with KMeans
- ✅ Opportunity score calculation
- ✅ Restaurant and location recommendation system
- ✅ Streamlit web app with sidebar filters
- ✅ Multiple visualization charts

## THE DATASET IS FROM KAGGLE AND I DON"T OWN THOSE DATA
---

**Happy Analyzing! 🍽️**
