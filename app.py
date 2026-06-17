import os
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# File path for the local dataset
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'customer_data.csv')

# Preprocessing cache to avoid repeating scaling fits
_preprocessed_cache = {}

def generate_synthetic_data(num_samples=500, add_missing=True):
    """
    Generates synthetic customer data with distinct segments:
    1. Premium: High spending, high frequency, low recency, high order value, middle-aged.
    2. Loyal: Medium-high spending, medium-high frequency, moderate recency, medium order value, mid-30s.
    3. Budget: Low spending, low frequency, high recency, lower order value, younger.
    """
    np.random.seed(42)
    
    # Calculate sizes for each segment (approx equal or slightly different)
    n_premium = int(num_samples * 0.3)
    n_loyal = int(num_samples * 0.4)
    n_budget = num_samples - n_premium - n_loyal
    
    # Locations list and mappings
    locations = ['Tier-1 Metros', 'Tier-2 Cities', 'Tier-3 Towns', 'Rural']
    
    # Premium Customers
    premium_data = {
        'Spending': np.random.normal(350000, 40000, n_premium),
        'Frequency': np.random.normal(45, 4, n_premium).astype(int),
        'Recency': np.random.normal(12, 4, n_premium).astype(int),
        'AvgOrderValue': np.random.normal(8500, 1200, n_premium),
        'Age': np.random.normal(42, 6, n_premium).astype(int),
        'Location': np.random.choice(locations, n_premium, p=[0.6, 0.3, 0.08, 0.02])
    }
    
    # Loyal Customers
    loyal_data = {
        'Spending': np.random.normal(160000, 20000, n_loyal),
        'Frequency': np.random.normal(28, 3, n_loyal).astype(int),
        'Recency': np.random.normal(25, 6, n_loyal).astype(int),
        'AvgOrderValue': np.random.normal(4500, 800, n_loyal),
        'Age': np.random.normal(36, 5, n_loyal).astype(int),
        'Location': np.random.choice(locations, n_loyal, p=[0.2, 0.5, 0.2, 0.1])
    }
    
    # Budget Customers
    budget_data = {
        'Spending': np.random.normal(20000, 6000, n_budget),
        'Frequency': np.random.normal(3, 1, n_budget).astype(int),
        'Recency': np.random.normal(90, 15, n_budget).astype(int),
        'AvgOrderValue': np.random.normal(1200, 300, n_budget), # Budget orders might be less frequent but slightly larger relative to their total spending
        'Age': np.random.normal(26, 4, n_budget).astype(int),
        'Location': np.random.choice(locations, n_budget, p=[0.05, 0.15, 0.5, 0.3])
    }
    
    # Combine into dataframes
    df_p = pd.DataFrame(premium_data)
    df_l = pd.DataFrame(loyal_data)
    df_b = pd.DataFrame(budget_data)
    
    df = pd.concat([df_p, df_l, df_b], ignore_index=True)
    
    # Enforce realistic bounds
    df['Spending'] = df['Spending'].clip(lower=1000)
    df['Frequency'] = df['Frequency'].clip(lower=1)
    df['Recency'] = df['Recency'].clip(lower=1)
    df['AvgOrderValue'] = df['AvgOrderValue'].clip(lower=100)
    df['Age'] = df['Age'].clip(lower=18, upper=80)
    
    # Add index as CustomerID
    df.insert(0, 'CustomerID', [f"CUST-{1000 + i}" for i in range(len(df))])
    
    # Introduce some missing values (approx 5% for Age and Recency) to demonstrate preprocessing
    if add_missing:
        age_missing_idx = np.random.choice(df.index, size=int(num_samples * 0.05), replace=False)
        recency_missing_idx = np.random.choice(df.index, size=int(num_samples * 0.04), replace=False)
        
        df.loc[age_missing_idx, 'Age'] = np.nan
        df.loc[recency_missing_idx, 'Recency'] = np.nan
        
    # Save to CSV
    df.to_csv(DATA_PATH, index=False)
    return df

def get_or_create_dataset():
    """Retrieves current dataset or generates a new one if it doesn't exist."""
    if not os.path.exists(DATA_PATH):
        return generate_synthetic_data()
    return pd.read_csv(DATA_PATH)

def get_preprocessed_data():
    """Returns cached preprocessed data or computes it if missing."""
    if 'cleaned_df' not in _preprocessed_cache:
        df = get_or_create_dataset()
        cleaned_df = df.copy()
        
        # 1. Handle missing values
        age_median = cleaned_df['Age'].median()
        recency_median = cleaned_df['Recency'].median()
        cleaned_df['Age'] = cleaned_df['Age'].fillna(age_median)
        cleaned_df['Recency'] = cleaned_df['Recency'].fillna(recency_median)
        
        # 2. Encode categorical features
        loc_mapping = {'Rural': 0, 'Tier-3 Towns': 1, 'Tier-2 Cities': 2, 'Tier-1 Metros': 3}
        cleaned_df['Location_Val'] = cleaned_df['Location'].map(loc_mapping).fillna(1)
        
        features = ['Spending', 'Frequency', 'Recency', 'AvgOrderValue', 'Age', 'Location_Val']
        X = cleaned_df[features].values
        
        # 3. Normalize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 4. Compute PCA (Cache for extreme efficiency)
        pca_2d = PCA(n_components=2, random_state=42)
        coords_2d = pca_2d.fit_transform(X_scaled)
        
        pca_3d = PCA(n_components=3, random_state=42)
        coords_3d = pca_3d.fit_transform(X_scaled)
        
        cleaned_df['pca_x'] = coords_2d[:, 0]
        cleaned_df['pca_y'] = coords_2d[:, 1]
        cleaned_df['pca_x3'] = coords_3d[:, 0]
        cleaned_df['pca_y3'] = coords_3d[:, 1]
        cleaned_df['pca_z3'] = coords_3d[:, 2]
        
        _preprocessed_cache['scaler'] = scaler
        _preprocessed_cache['features'] = features
        _preprocessed_cache['loc_mapping'] = loc_mapping
        _preprocessed_cache['cleaned_df'] = cleaned_df
        _preprocessed_cache['X_scaled'] = X_scaled
        _preprocessed_cache['pca_2d'] = pca_2d
        _preprocessed_cache['pca_3d'] = pca_3d
        
    return _preprocessed_cache['cleaned_df'].copy(), _preprocessed_cache['X_scaled'], _preprocessed_cache['features']

@app.route('/')
def home():
    """Serves the main frontend dashboard."""
    return render_template('index.html')

@app.route('/api/status', methods=['GET'])
def get_status():
    """Check dataset status and return overview statistics."""
    df = get_or_create_dataset()
    
    # Missing values count before imputation
    missing_info = df.isnull().sum().to_dict()
    
    stats_summary = df.describe(include='all').to_dict()
    # Format description to be JSON serializable
    formatted_stats = {}
    for col in df.columns:
        if col == 'CustomerID':
            continue
        col_stats = stats_summary[col]
        # filter out nan keys or values
        formatted_stats[col] = {k: (v if not pd.isna(v) else None) for k, v in col_stats.items()}

    # Data preview
    preview = df.head(15).to_dict(orient='records')
    # replace NaN in preview for JSON output
    for row in preview:
        for k, v in row.items():
            if pd.isna(v):
                row[k] = None
                
    return jsonify({
        'status': 'loaded',
        'shape': df.shape,
        'missing_values': missing_info,
        'statistics': formatted_stats,
        'preview': preview
    })

@app.route('/api/generate', methods=['POST'])
def regenerate_data():
    """Route to regenerate synthetic dataset."""
    req_data = request.get_json() or {}
    num_samples = req_data.get('num_samples', 500)
    
    generate_synthetic_data(num_samples=num_samples, add_missing=True)
    _preprocessed_cache.clear()
    return jsonify({'message': f'Successfully generated new dataset with {num_samples} samples.', 'success': True})

@app.route('/api/elbow', methods=['GET'])
def run_elbow():
    """Calculates inertia for K=1 to 10."""
    cleaned_df, X_scaled, _ = get_preprocessed_data()
    
    if 'elbow_inertias' not in _preprocessed_cache:
        inertias = []
        k_range = list(range(1, 11))
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(float(kmeans.inertia_))
            
        _preprocessed_cache['elbow_inertias'] = inertias
        _preprocessed_cache['elbow_k_range'] = k_range
        
    return jsonify({
        'k_range': _preprocessed_cache['elbow_k_range'],
        'inertias': _preprocessed_cache['elbow_inertias']
    })

@app.route('/api/cluster', methods=['POST'])
def run_clustering():
    """Runs KMeans clustering with chosen K and calculates metrics/PCA."""
    req_data = request.get_json() or {}
    k = int(req_data.get('k', 3))
    
    cleaned_df, X_scaled, features = get_preprocessed_data()
    
    # Train KMeans
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    # Assign clusters to dataframe
    cleaned_df['Cluster'] = cluster_labels
    
    # Also save the assigned cluster back to the main file for consistency
    df = get_or_create_dataset()
    df['Cluster'] = cluster_labels
    df.to_csv(DATA_PATH, index=False)
    
    # PCA coordinates are already appended to cleaned_df in get_preprocessed_data
    pca_2d = _preprocessed_cache['pca_2d']
    pca_3d = _preprocessed_cache['pca_3d']
    
    # Compute Cluster Segment Profiles
    # Group by cluster
    segment_profiles = []
    
    # Find overall cluster size mapping
    cluster_sizes = cleaned_df['Cluster'].value_counts().to_dict()
    
    # Generate business profiles based on averages
    # We can rank clusters by Average Spending to give them intuitive labels
    cluster_spending_means = cleaned_df.groupby('Cluster')['Spending'].mean().to_dict()
    # Sort cluster IDs by average spending
    sorted_clusters_by_spending = sorted(cluster_spending_means.keys(), key=lambda c: cluster_spending_means[c])
    
    # Let's map cluster indices based on spending rank
    # Lowest spending -> Budget, Highest spending -> Premium, Mid spending(s) -> Loyal / Regular
    cluster_labels_mapping = {}
    if k == 3:
        cluster_labels_mapping[sorted_clusters_by_spending[0]] = {
            'label': 'Budget Customers',
            'action': 'Discount campaigns',
            'badge': 'Budget',
            'color': 'amber',
            'description': 'Price-sensitive shoppers with low spending and low purchase frequency. Highly responsive to sales, coupons, and seasonal discounts.'
        }
        cluster_labels_mapping[sorted_clusters_by_spending[1]] = {
            'label': 'Loyal Customers',
            'action': 'VIP early access',
            'badge': 'Loyal',
            'color': 'blue',
            'description': 'Consistent customer base with moderate-to-high spending and regular purchase cycles. Value early access to new lines and direct customer support.'
        }
        cluster_labels_mapping[sorted_clusters_by_spending[2]] = {
            'label': 'Premium Customers',
            'action': 'Loyalty rewards program',
            'badge': 'Premium',
            'color': 'emerald',
            'description': 'High-value elite shoppers generating maximum revenue. They exhibit high purchase frequencies and respond strongly to VIP loyalty rewards, exclusive perks, and high-touch concierge service.'
        }
    else:
        # Dynamic mapping for other K values
        colors_list = ['amber', 'blue', 'emerald', 'purple', 'pink', 'indigo', 'cyan', 'violet']
        for idx, cluster_id in enumerate(sorted_clusters_by_spending):
            color = colors_list[idx % len(colors_list)]
            if idx == 0:
                cluster_labels_mapping[cluster_id] = {
                    'label': f'Segment {cluster_id}: Budget Customers',
                    'action': 'Targeted discount campaigns',
                    'badge': 'Budget',
                    'color': color,
                    'description': 'Lower spending tier. Price-sensitive shoppers with low spending and low purchase frequency.'
                }
            elif idx == k - 1:
                cluster_labels_mapping[cluster_id] = {
                    'label': f'Segment {cluster_id}: Premium VIP Customers',
                    'action': 'Exquisite Loyalty rewards & direct contact',
                    'badge': 'VIP',
                    'color': color,
                    'description': 'Top tier revenue contributors. Provide exclusive high-end services, early product previews, and personal account managers.'
                }
            else:
                cluster_labels_mapping[cluster_id] = {
                    'label': f'Segment {cluster_id}: Tier {idx} Customers',
                    'action': f'Nurture via updates & Tier {idx} rewards',
                    'badge': f'Tier {idx}',
                    'color': color,
                    'description': f'Intermediate spending segment with moderate purchase cycles and regular activity. Focus on growing their lifetime value.'
                }


    # Store labels mapping in cache for prediction use
    _preprocessed_cache['cluster_labels_mapping'] = cluster_labels_mapping
    _preprocessed_cache['kmeans_model'] = kmeans
    
    # Calculate detailed statistics per cluster
    for c_id in range(k):
        c_data = cleaned_df[cleaned_df['Cluster'] == c_id]
        
        # Calculate mode of categorical Location
        loc_counts = c_data['Location'].value_counts()
        top_location = loc_counts.index[0] if not loc_counts.empty else "N/A"
        
        profile = {
            'cluster_id': c_id,
            'size': int(cluster_sizes.get(c_id, 0)),
            'percentage': round((int(cluster_sizes.get(c_id, 0)) / len(cleaned_df)) * 100, 1),
            'avg_spending': round(float(c_data['Spending'].mean()), 2),
            'avg_frequency': round(float(c_data['Frequency'].mean()), 1),
            'avg_recency': round(float(c_data['Recency'].mean()), 1),
            'avg_order_value': round(float(c_data['AvgOrderValue'].mean()), 2),
            'avg_age': round(float(c_data['Age'].mean()), 1),
            'top_location': top_location,
            'label': cluster_labels_mapping[c_id]['label'],
            'action': cluster_labels_mapping[c_id]['action'],
            'badge': cluster_labels_mapping[c_id]['badge'],
            'color': cluster_labels_mapping[c_id]['color'],
            'description': cluster_labels_mapping[c_id]['description']
        }
        segment_profiles.append(profile)
        
    # Get cluster centers in original scale for response
    centers_scaled = kmeans.cluster_centers_
    centers_original = _preprocessed_cache['scaler'].inverse_transform(centers_scaled)
    
    centers_list = []
    for c_id in range(k):
        centers_list.append({
            'cluster_id': c_id,
            'label': cluster_labels_mapping[c_id]['label'],
            'features': {features[i]: float(centers_original[c_id][i]) for i in range(len(features))}
        })
        
    # Prepare points data for visualization
    points = []
    for idx, row in cleaned_df.iterrows():
        points.append({
            'CustomerID': row['CustomerID'],
            'Spending': float(row['Spending']),
            'Frequency': int(row['Frequency']),
            'Recency': int(row['Recency']),
            'AvgOrderValue': float(row['AvgOrderValue']),
            'Age': int(row['Age']),
            'Location': row['Location'],
            'Cluster': int(row['Cluster']),
            'color': cluster_labels_mapping[row['Cluster']]['color'],
            'label': cluster_labels_mapping[row['Cluster']]['label'],
            'pca_x': float(row['pca_x']),
            'pca_y': float(row['pca_y']),
            'pca_x3': float(row['pca_x3']),
            'pca_y3': float(row['pca_y3']),
            'pca_z3': float(row['pca_z3'])
        })
        
    return jsonify({
        'segments': segment_profiles,
        'centroids': centers_list,
        'points': points,
        'pca_variance_2d': [float(x) for x in pca_2d.explained_variance_ratio_],
        'pca_variance_3d': [float(x) for x in pca_3d.explained_variance_ratio_]
    })

@app.route('/api/predict', methods=['POST'])
def predict_segment():
    """Predicts segment for user input features."""
    # Ensure standard components are trained and cached
    if 'scaler' not in _preprocessed_cache or 'kmeans_model' not in _preprocessed_cache:
        get_preprocessed_data()
        run_clustering() # Run once to set labels mapping and model fully
        
    req_data = request.get_json() or {}
    
    try:
        # Features: Spending, Frequency, Recency, AvgOrderValue, Age, Location
        spending = float(req_data.get('Spending', 150000))
        frequency = float(req_data.get('Frequency', 20))
        recency = float(req_data.get('Recency', 30))
        avg_order_val = float(req_data.get('AvgOrderValue', 4500))
        age = float(req_data.get('Age', 35))
        location = req_data.get('Location', 'Tier-2 Cities')
        
        # Process location encoding
        loc_mapping = _preprocessed_cache['loc_mapping']
        location_val = loc_mapping.get(location, 2) # Default Tier-2 Cities
        
        # Prepare vector
        input_vector = np.array([[spending, frequency, recency, avg_order_val, age, location_val]])
        
        # Scale input
        scaler = _preprocessed_cache['scaler']
        scaled_vector = scaler.transform(input_vector)
        
        # Predict
        kmeans = _preprocessed_cache['kmeans_model']
        cluster_idx = int(kmeans.predict(scaled_vector)[0])
        
        # Fetch labels mapping
        mapping = _preprocessed_cache['cluster_labels_mapping'][cluster_idx]
        
        return jsonify({
            'success': True,
            'cluster_id': cluster_idx,
            'label': mapping['label'],
            'action': mapping['action'],
            'badge': mapping['badge'],
            'color': mapping['color'],
            'description': mapping['description']
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    # Initialize data file on startup if not present
    get_or_create_dataset()
    app.run(debug=True, use_reloader=False, port=5000)
