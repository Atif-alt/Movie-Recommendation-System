import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Convert genres into numbers
cv = CountVectorizer()
count_matrix = cv.fit_transform(movies['genre'])

# Similarity matrix
similarity = cosine_similarity(count_matrix)

# Recommendation function
def recommend(movie_name):

    if movie_name not in movies['title'].values:
        print("Movie not found")
        return

    movie_index = movies[movies['title'] == movie_name].index[0]

    similar_movies = list(enumerate(similarity[movie_index]))

    # Sort movies
    sorted_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:\n")

    count = 0

    for movie in sorted_movies[1:]:

        # Show only similar movies
        if movie[1] > 0:

            print(movies.iloc[movie[0]].title)

            count += 1

        if count == 5:
            break

# User input
movie_name = input("Enter movie name: ")

recommend(movie_name)