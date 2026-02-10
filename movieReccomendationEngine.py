# Umang Gupta 
# Movie Reccomendation Engine using KNN algorithm

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
import re
from collections import Counter
import requests
from io import BytesIO
from PIL import Image
import os
import platform
import subprocess

class MovieRecommender:
    def __init__(self, csv_path='movies.csv', api_key='1ea63fe7'):
        self.movies_df = pd.read_csv(csv_path)
        self.selected_movies = []
        self.current_recommendations = []
        self.search_active = False
        self.previous_recommendations = []
        self.api_key = api_key
        self.movie_cache = {}  
        
        self._preprocess_data()
        
    def _preprocess_data(self):
        self.movies_df['year'] = self.movies_df['title'].apply(self._extract_year)
        
        self.movies_df['clean_title'] = self.movies_df['title'].apply(self._extract_title)
        
        self.movies_df['genres_list'] = self.movies_df['genres'].apply(
            lambda x: [g.strip() for g in x.split('|') if g.strip() and g.strip() != '(no genres listed)']
        )

        self.movies_df['title_words'] = self.movies_df['clean_title'].apply(self._extract_words)
        
    def _extract_year(self, title):
        match = re.search(r'\((\d{4})\)', str(title))
        return int(match.group(1)) if match else None
    
    def _extract_title(self, title):
        return re.sub(r'\s*\(\d{4}\)\s*$', '', str(title)).strip()
    
    def _extract_words(self, title):
        words = re.findall(r'\b\w+\b', title.lower())
        return [w for w in words if len(w) > 2]
    
    def _get_imdb_data(self, imdb_id):
        if imdb_id in self.movie_cache:
            return self.movie_cache[imdb_id]
        
        try:
            formatted_id = f"tt{str(imdb_id).zfill(7)}"
            
            # Call OMDB API
            url = f"http://www.omdbapi.com/?i={formatted_id}&apikey={self.api_key}"
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                
                if data.get('Response') == 'True':
                    rating = data.get('imdbRating', 'N/A')
                    poster_url = data.get('Poster', 'N/A')
                    
                    # Cache the result
                    self.movie_cache[imdb_id] = {
                        'rating': rating,
                        'poster_url': poster_url
                    }
                    
                    return self.movie_cache[imdb_id]
        except Exception as e:
            print(f"Error fetching IMDB data: {e}")
        
        return {'rating': 'N/A', 'poster_url': 'N/A'}
    
    def _download_poster(self, poster_url, movie_title):
        if poster_url == 'N/A':
            return False
        
        try:
            if not os.path.exists('posters'):
                os.makedirs('posters')
            
            safe_title = re.sub(r'[^\w\s-]', '', movie_title)
            safe_title = re.sub(r'\s+', '_', safe_title)[:50]
            filename = f"posters/{safe_title}.jpg"

            if not os.path.exists(filename):
                response = requests.get(poster_url, timeout=5)
                if response.status_code == 200:
                    img = Image.open(BytesIO(response.content))
                    img.save(filename)
                    return filename
            else:
                return filename
                
        except Exception as e:
            print(f"Error downloading poster: {e}")
        
        return False
    
    def _open_poster(self, poster_path):
        if not poster_path or not os.path.exists(poster_path):
            return False
        
        try:
            abs_path = os.path.abspath(poster_path)
            
            system = platform.system()
            if system == 'Windows':
                os.startfile(abs_path)
            elif system == 'Darwin':  
                subprocess.run(['open', abs_path])
            else:  
                subprocess.run(['xdg-open', abs_path])
            return True
        except Exception as e:
            print(f"Could not open poster: {e}")
            return False
    
    def _calculate_similarity(self, movie1_idx, movie2_idx):
        movie1 = self.movies_df.iloc[movie1_idx]
        movie2 = self.movies_df.iloc[movie2_idx]
        
        distance = 0
    
        if movie1['year'] and movie2['year']:
            distance += abs(movie1['year'] - movie2['year']) / 100
        else:
            distance += 1

        genres1 = set(movie1['genres_list'])
        genres2 = set(movie2['genres_list'])
        if genres1 or genres2:
            intersection = len(genres1 & genres2)
            union = len(genres1 | genres2)
            genre_similarity = intersection / union if union > 0 else 0
            distance += (1 - genre_similarity) * 2  
        else:
            distance += 2
        
        words1 = set(movie1['title_words'])
        words2 = set(movie2['title_words'])
        if words1 or words2:
            intersection = len(words1 & words2)
            union = len(words1 | words2)
            word_similarity = intersection / union if union > 0 else 0
            distance += (1 - word_similarity)
        else:
            distance += 1
        
        return distance
    
    def get_knn_recommendations(self, k=10):

        if not self.selected_movies:
            random_indices = np.random.choice(len(self.movies_df), size=min(k, len(self.movies_df)), replace=False)
            return self.movies_df.iloc[random_indices].index.tolist()
        
        selected_indices = [m['index'] for m in self.selected_movies]
        available_indices = [i for i in range(len(self.movies_df)) if i not in selected_indices]
        
        distances = []
        for idx in available_indices:
            total_distance = sum(self._calculate_similarity(idx, sel_idx) for sel_idx in selected_indices)
            avg_distance = total_distance / len(selected_indices)
            distances.append((idx, avg_distance))
        
        distances.sort(key=lambda x: x[1])
        top_k_indices = [idx for idx, _ in distances[:k]]
        
        return top_k_indices
    
    def search_movies(self, query):
            query_lower = query.lower()
            mask = self.movies_df['title'].str.lower().str.contains(query_lower, na=False, regex=False)
            results = self.movies_df[mask]
    
            num_results = max(10, len(results)) if len(results) < 10 else 10
            return results.head(num_results).index.tolist()
    
    def select_movie(self, movie_idx):
        movie = self.movies_df.iloc[movie_idx]
        self.selected_movies.append({
            'index': movie_idx,
            'title': movie['title']
        })

        if not self.search_active:
            self.current_recommendations = self.get_knn_recommendations()
    
    def display_movies(self, movie_indices):
        print("\n" + "="*80)
        for i, idx in enumerate(movie_indices, 1):
            movie = self.movies_df.iloc[idx]
            
            imdb_id = movie.get('imdbId')
            
            if pd.notna(imdb_id):
                imdb_data = self._get_imdb_data(int(imdb_id))
                rating = imdb_data['rating']
                poster_url = imdb_data['poster_url']
            else:
                rating = 'N/A'
                poster_url = 'N/A'
            
            print(f"\n{i}. {movie['title']}")
            print(f"   Genres: {movie['genres']}")
            if movie['year']:
                print(f"   Year: {movie['year']}")
            print(f" IMDB Rating: {rating}")
            
            if poster_url != 'N/A':
                print(f"  Poster: Available (use 'v {i}' to view)")
            else:
                print(f"  Poster: Not available")
                    
        print("="*80 + "\n")
    
    def display_selected_movies(self):
        if self.selected_movies:
            print("\n" + "-"*80)
            print("YOUR SELECTED MOVIES:")
            for i, movie in enumerate(self.selected_movies, 1):
                print(f"  {i}. {movie['title']}")
            print("-"*80 + "\n")
    
    def view_poster(self, movie_idx):
        movie = self.movies_df.iloc[movie_idx]
        imdb_id = movie.get('imdbId')
        
        if pd.notna(imdb_id):
            imdb_data = self._get_imdb_data(int(imdb_id))
            poster_url = imdb_data['poster_url']
            
            if poster_url != 'N/A':
                poster_path = self._download_poster(poster_url, movie['title'])
                if poster_path:
                    print(f"\n Opening poster for: {movie['title']}")
                    self._open_poster(poster_path)
                    return True
        
        print(f"\n Poster not available for: {movie['title']}")
        return False
    
    def run(self):
        print("="*80)
        print(" "*20 + "MOVIE RECOMMENDATION ENGINE")
        print(" "*15 + "K-Nearest Neighbors Algorithm (k=10)")
        print(" "*18 + "with IMDB Ratings & Posters")
        print("="*80)
        
        self.current_recommendations = self.get_knn_recommendations()
        
        while True:
            self.display_selected_movies()
            
            if self.search_active:
                print("SEARCH RESULTS:")
            else:
                if self.selected_movies:
                    print("PERSONALIZED RECOMMENDATIONS (Based on KNN Algorithm):")
                else:
                    print("RANDOM RECOMMENDATIONS:")
            
            self.display_movies(self.current_recommendations)
            
            print("\nOPTIONS:")
            print("  1-10: Select a movie by number")
            print("  v [number]: View poster for a movie (e.g., 'v 3')")
            print("  s: Search for a movie")
            if self.search_active:
                print("  c: Clear search results")
            print("  q: Quit")
            
            choice = input("\nEnter your choice: ").strip().lower()
            
            if choice == 'q':
                print("\nThank you for using the Movie Recommendation Engine!")
                break
            elif choice == 's':
                query = input("Enter movie title to search: ").strip()
                if query:
                    self.previous_recommendations = self.current_recommendations.copy()
                    self.current_recommendations = self.search_movies(query)
                    self.search_active = True
                    if not self.current_recommendations:
                        print("\nNo movies found. Try a different search term.")
                        self.search_active = False
                        self.current_recommendations = self.previous_recommendations

            elif choice == 'c' and self.search_active:
                 self.current_recommendations = self.previous_recommendations  
                 self.search_active = False

            elif choice.startswith('v '):
                try:
                    num = int(choice.split()[1])
                    if 1 <= num <= len(self.current_recommendations):
                        movie_idx = self.current_recommendations[num - 1]
                        self.view_poster(movie_idx)
                    else:
                        print("\nInvalid selection. Please choose a number from the list.")
                except (ValueError, IndexError):
                    print("\nInvalid format. Use 'v [number]' (e.g., 'v 3')")
            elif choice.isdigit():
                num = int(choice)
                if 1 <= num <= len(self.current_recommendations):
                    movie_idx = self.current_recommendations[num - 1]
                    self.select_movie(movie_idx)
                    print(f"\n✓ Selected: {self.movies_df.iloc[movie_idx]['title']}")
                else:
                    print("\nInvalid selection. Please choose a number from the list.")
            else:
                print("\nInvalid option. Please try again.")


if __name__ == "__main__":
    API_KEY = '1ea63fe7'
    
    recommender = MovieRecommender('movies.csv', api_key=API_KEY)
    recommender.run()
