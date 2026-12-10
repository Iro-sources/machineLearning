from sklearn.metrics import make_scorer, silhouette_score
from sklearn.cluster import KMeans
from sklearn.model_selection import GridSearchCV

# Create a custom scorer based on the silhouette score
scorer = make_scorer(silhouette_score, metric='euclidean')

# Set up a parameter grid to search for the best number of clusters and n_init values
param_grid = {
    'n_clusters': [2, 3, 4, 5, 6, 7, 8, 9, 10],  # Vary the number of clusters
    'n_init': [10, 20, 30],  # Test different numbers of centroid initializations
    'max_iter': [300, 500]  # Test different iteration limits
}

# Initialize the KMeans model
kmeans = KMeans(init='k-means++', random_state=42)

# Use GridSearchCV to find the best combination of parameters
grid_search = GridSearchCV(kmeans, param_grid, cv=3, scoring=scorer, verbose=1)

# Fit the model
grid_search.fit(df_scaled)

# Extract the best parameters
best_kmeans = grid_search.best_estimator_

# Use the best K-Means model to fit and predict clusters
best_kmeans_labels = best_kmeans.fit_predict(df_scaled)

# Print the best parameters and silhouette score
print("Best Parameters: ", grid_search.best_params_)
print("Best Silhouette Score: ", grid_search.best_score_)
