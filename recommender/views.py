"""
Movie Recommendation System Views
Integrates with advanced TMDB model training system
"""
import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional
from difflib import get_close_matches

import pandas as pd
import numpy as np
from scipy.sparse import load_npz
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods

logger = logging.getLogger(__name__)

# Global cache for recommender system
_RECOMMENDER = None
_MODEL_LOADING = False
_MODEL_LOAD_PROGRESS = 0
_LOADING_THREAD = None
_LOAD_ERROR = None

REQUIRED_MODEL_FILES = (
    'movie_metadata.parquet',
    'title_to_idx.json',
    'config.json',
)


def _has_model_artifacts(model_dir: Path) -> bool:
    return (
        model_dir.is_dir()
        and all((model_dir / name).exists() for name in REQUIRED_MODEL_FILES)
        and ((model_dir / 'similarity_matrix.npz').exists() or (model_dir / 'similarity_matrix.npy').exists())
    )


def _demo_movies() -> pd.DataFrame:
    movies = pd.DataFrame([
        {
            'id': 1,
            'title': 'Inception',
            'release_date': '2010-07-16',
            'primary_company': 'Warner Bros. Pictures',
            'genres': ['Action', 'Science Fiction', 'Thriller'],
            'vote_average': 8.8,
            'vote_count': 32000,
            'popularity': 120.0,
            'overview': 'A thief steals information by entering dreams and is given one last job.',
            'imdb_id': 'tt1375666',
            'poster_path': '/qkGz2xM3k8q4Hn6J1x8dV9b9d7M.jpg',
        },
        {
            'id': 2,
            'title': 'The Matrix',
            'release_date': '1999-03-31',
            'primary_company': 'Village Roadshow Pictures',
            'genres': ['Action', 'Science Fiction'],
            'vote_average': 8.7,
            'vote_count': 25000,
            'popularity': 115.0,
            'overview': 'A hacker learns the world is a simulated reality and joins a rebellion.',
            'imdb_id': 'tt0133093',
            'poster_path': '/f89U3ADr1oiB1s9GkdPOEpXUk5H.jpg',
        },
        {
            'id': 3,
            'title': 'Interstellar',
            'release_date': '2014-11-07',
            'primary_company': 'Legendary Pictures',
            'genres': ['Adventure', 'Drama', 'Science Fiction'],
            'vote_average': 8.6,
            'vote_count': 22000,
            'popularity': 110.0,
            'overview': 'A team travels through a wormhole to find a home for humanity.',
            'imdb_id': 'tt0816692',
            'poster_path': '/gEU2QniE6E77NI6lCU6MxlNBvIx.jpg',
        },
        {
            'id': 4,
            'title': 'The Dark Knight',
            'release_date': '2008-07-18',
            'primary_company': 'DC Entertainment',
            'genres': ['Action', 'Crime', 'Drama'],
            'vote_average': 9.0,
            'vote_count': 29000,
            'popularity': 130.0,
            'overview': 'Batman faces a chaotic criminal mastermind terrorizing Gotham.',
            'imdb_id': 'tt0468569',
            'poster_path': '/qJ2tW6WMUDux911r6m7haRef0WH.jpg',
        },
        {
            'id': 5,
            'title': 'Parasite',
            'release_date': '2019-05-30',
            'primary_company': 'Barunson E&A',
            'genres': ['Comedy', 'Drama', 'Thriller'],
            'vote_average': 8.5,
            'vote_count': 18000,
            'popularity': 100.0,
            'overview': 'A poor family becomes entangled with a wealthy household.',
            'imdb_id': 'tt6751668',
            'poster_path': '/7IiTTgloJzvGI1TAYymCfbfl3vT.jpg',
        },
        {
            'id': 6,
            'title': 'Spirited Away',
            'release_date': '2001-07-20',
            'primary_company': 'Studio Ghibli',
            'genres': ['Animation', 'Family', 'Fantasy'],
            'vote_average': 8.5,
            'vote_count': 15000,
            'popularity': 95.0,
            'overview': 'A girl enters a magical world and must save her parents.',
            'imdb_id': 'tt0245429',
            'poster_path': '/39wmItIWsg5sZMyRUHLkWBcuVCM.jpg',
        },
        {
            'id': 7,
            'title': 'Toy Story',
            'release_date': '1995-11-22',
            'primary_company': 'Pixar',
            'genres': ['Animation', 'Adventure', 'Comedy'],
            'vote_average': 8.3,
            'vote_count': 17000,
            'popularity': 92.0,
            'overview': 'Toys come to life and form an unlikely friendship.',
            'imdb_id': 'tt0114709',
            'poster_path': '/uXDfjJbdP4ijW5hWSBrPrlKpxab.jpg',
        },
        {
            'id': 8,
            'title': 'Finding Nemo',
            'release_date': '2003-05-30',
            'primary_company': 'Pixar',
            'genres': ['Animation', 'Adventure', 'Family'],
            'vote_average': 8.2,
            'vote_count': 16000,
            'popularity': 90.0,
            'overview': 'A clownfish crosses the ocean to find his son.',
            'imdb_id': 'tt0266543',
            'poster_path': '/eHuGQ10FUzK1mdOY69wF5pGgEf5.jpg',
        },
        {
            'id': 9,
            'title': 'The Godfather',
            'release_date': '1972-03-24',
            'primary_company': 'Paramount Pictures',
            'genres': ['Crime', 'Drama'],
            'vote_average': 9.2,
            'vote_count': 21000,
            'popularity': 125.0,
            'overview': 'The aging patriarch of an organized crime dynasty transfers control to his son.',
            'imdb_id': 'tt0068646',
            'poster_path': '/3bhkrj58Vtu7enYsRolD1fZdja1.jpg',
        },
        {
            'id': 10,
            'title': 'Pulp Fiction',
            'release_date': '1994-10-14',
            'primary_company': 'Miramax',
            'genres': ['Crime', 'Drama'],
            'vote_average': 8.9,
            'vote_count': 23000,
            'popularity': 118.0,
            'overview': 'The lives of two mob hitmen and others intertwine in Los Angeles.',
            'imdb_id': 'tt0110912',
            'poster_path': '/d5iIlFn5s0ImszYzBPb8JPIfbXD.jpg',
        },
        {
            'id': 11,
            'title': 'La La Land',
            'release_date': '2016-12-09',
            'primary_company': 'Summit Entertainment',
            'genres': ['Comedy', 'Drama', 'Music'],
            'vote_average': 8.0,
            'vote_count': 14000,
            'popularity': 88.0,
            'overview': 'A pianist and actress chase their dreams in Los Angeles.',
            'imdb_id': 'tt3783958',
            'poster_path': '/uDO8zWDhfWwoFdKS4fzkUJt0Rf0.jpg',
        },
        {
            'id': 12,
            'title': 'Gladiator',
            'release_date': '2000-05-05',
            'primary_company': 'DreamWorks Pictures',
            'genres': ['Action', 'Adventure', 'Drama'],
            'vote_average': 8.5,
            'vote_count': 18000,
            'popularity': 102.0,
            'overview': 'A betrayed Roman general fights as a gladiator to seek revenge.',
            'imdb_id': 'tt0172495',
            'poster_path': '/ty8TGRuvJLPUmAR1H1nRIsgwvim.jpg',
        },
        {
            'id': 13,
            'title': 'Whiplash',
            'release_date': '2014-10-10',
            'primary_company': 'Bold Films',
            'genres': ['Drama', 'Music'],
            'vote_average': 8.5,
            'vote_count': 15000,
            'popularity': 85.0,
            'overview': 'An ambitious drummer trains under a demanding jazz instructor.',
            'imdb_id': 'tt2582802',
            'poster_path': '/6uSPcdGNA2Q5HJCH2A0aaJ7Jyeu.jpg',
        },
        {
            'id': 14,
            'title': 'Avengers: Endgame',
            'release_date': '2019-04-26',
            'primary_company': 'Marvel Studios',
            'genres': ['Action', 'Adventure', 'Science Fiction'],
            'vote_average': 8.4,
            'vote_count': 20000,
            'popularity': 128.0,
            'overview': 'The Avengers assemble for one last mission to undo a catastrophic event.',
            'imdb_id': 'tt4154796',
            'poster_path': '/ulzhLuWrPK07P1YkdWQLZnQh1JL.jpg',
        },
        {
            'id': 15,
            'title': 'The Lion King',
            'release_date': '1994-06-24',
            'primary_company': 'Walt Disney Pictures',
            'genres': ['Animation', 'Adventure', 'Drama'],
            'vote_average': 8.5,
            'vote_count': 19000,
            'popularity': 105.0,
            'overview': 'A young lion prince flees his kingdom and must reclaim his place.',
            'imdb_id': 'tt0110357',
            'poster_path': '/sKCr78MXSLixwmZ8DyJLrpMsd15.jpg',
        },
    ])

    movies['soup'] = movies.apply(
        lambda row: ' '.join([" ".join(row['genres']), str(row['primary_company']), str(row['overview'])]).lower(),
        axis=1,
    )
    return movies


def _build_demo_model():
    metadata = _demo_movies().reset_index(drop=True)
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(metadata['soup'])
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix).astype(np.float32)
    title_to_idx = pd.Series(metadata.index, index=metadata['title']).to_dict()
    config = {
        'n_movies': len(metadata),
        'use_svd': False,
        'n_components': None,
        'matrix_shape': similarity_matrix.shape,
        'dataset': 'Built-in demo fallback',
    }
    return metadata, similarity_matrix, title_to_idx, config


class MovieRecommender:
    """Integrated recommender system matching training/infer.py logic"""
    
    def __init__(self, model_dir='models', progress_callback=None):
        """Initialize with trained model directory"""
        self.model_dir = Path(model_dir)
        self.metadata = None
        self.similarity_matrix = None
        self.title_to_idx = None
        self.config = None
        self._load_models(progress_callback)

    @classmethod
    def from_demo_model(cls, progress_callback=None):
        instance = cls.__new__(cls)
        instance.model_dir = Path('demo')
        instance.metadata = None
        instance.similarity_matrix = None
        instance.title_to_idx = None
        instance.config = None

        if progress_callback:
            progress_callback(10)

        instance.metadata, instance.similarity_matrix, instance.title_to_idx, instance.config = _build_demo_model()

        if progress_callback:
            progress_callback(100)

        logger.info(f"Loaded built-in demo model with {instance.config['n_movies']:,} movies")
        return instance
    
    def _load_models(self, progress_callback=None):
        """Load all model artifacts with progress tracking"""
        global _MODEL_LOAD_PROGRESS
        logger.info(f"Loading models from {self.model_dir}...")

        metadata_file = self.model_dir / 'movie_metadata.parquet'
        similarity_npz_file = self.model_dir / 'similarity_matrix.npz'
        similarity_npy_file = self.model_dir / 'similarity_matrix.npy'
        title_map_file = self.model_dir / 'title_to_idx.json'
        config_file = self.model_dir / 'config.json'

        if not metadata_file.exists() or not title_map_file.exists() or not config_file.exists() or (
            not similarity_npz_file.exists() and not similarity_npy_file.exists()
        ):
            raise FileNotFoundError(
                f"Missing model artifacts in {self.model_dir}. Expected movie_metadata.parquet, similarity_matrix.npz or similarity_matrix.npy, title_to_idx.json, and config.json"
            )
        
        # Load metadata (25%)
        if progress_callback:
            progress_callback(10)
        self.metadata = pd.read_parquet(metadata_file)
        if progress_callback:
            progress_callback(25)
        
        # Load similarity matrix (sparse or dense) (50%)
        if progress_callback:
            progress_callback(40)
        if similarity_npz_file.exists():
            self.similarity_matrix = load_npz(similarity_npz_file).toarray()
        else:
            self.similarity_matrix = np.load(similarity_npy_file)
        if progress_callback:
            progress_callback(65)
        
        # Load title mapping (75%)
        with open(title_map_file, 'r') as f:
            self.title_to_idx = json.load(f)
        if progress_callback:
            progress_callback(80)
        
        # Load config (100%)
        with open(config_file, 'r') as f:
            self.config = json.load(f)
        if progress_callback:
            progress_callback(100)
        
        logger.info(f"Loaded {self.config['n_movies']:,} movies successfully")
    
    def find_movie(self, title: str) -> Optional[str]:
        """Find closest matching movie title"""
        matches = get_close_matches(title, self.title_to_idx.keys(), n=1, cutoff=0.6)
        return matches[0] if matches else None
    
    def search_movies(self, query: str, n: int = 20) -> List[str]:
        """Search movies by partial title"""
        query_lower = query.lower()
        return [title for title in self.title_to_idx.keys() 
                if query_lower in title.lower()][:n]
    
    def get_recommendations(
        self,
        movie_title: str,
        n: int = 15,
        min_rating: float = None
    ) -> Dict:
        """Get movie recommendations with optional filtering"""
        matched_title = self.find_movie(movie_title)
        if not matched_title:
            return {'error': f"Movie '{movie_title}' not found", 'suggestions': self.search_movies(movie_title, 5)}
        
        movie_idx = self.title_to_idx[matched_title]
        source_movie = self.metadata.iloc[movie_idx]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.similarity_matrix[movie_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:]  # Exclude self
        
        recommendations = []
        for idx, score in sim_scores:
            if len(recommendations) >= n:
                break
            
            movie = self.metadata.iloc[idx]
            
            # Rating filter
            if min_rating and movie['vote_average'] < min_rating:
                continue
            
            recommendations.append({
                'title': movie['title'],
                'release_date': movie['release_date'] if pd.notna(movie['release_date']) else 'Unknown',
                'production': movie['primary_company'] if pd.notna(movie['primary_company']) else 'Unknown',
                'genres': ', '.join(movie['genres'][:3]) if isinstance(movie['genres'], list) else 'N/A',
                'rating': f"{movie['vote_average']:.1f}/10" if pd.notna(movie['vote_average']) else 'N/A',
                'votes': f"{movie['vote_count']:,}" if pd.notna(movie['vote_count']) else 'N/A',
                'similarity_score': f"{score:.3f}",
                'imdb_id': movie['imdb_id'] if pd.notna(movie['imdb_id']) else None,
                'poster_url': f"https://image.tmdb.org/t/p/w500{movie['poster_path']}" if pd.notna(movie['poster_path']) else None,
                'google_link': f"https://www.google.com/search?q={'+'.join(movie['title'].split())}+movie",
                'imdb_link': f"https://www.imdb.com/title/{movie['imdb_id']}" if pd.notna(movie['imdb_id']) else None
            })
        
        return {
            'query_movie': matched_title,
            'source_movie': {
                'production': source_movie['primary_company'] if pd.notna(source_movie['primary_company']) else 'Unknown',
                'rating': f"{source_movie['vote_average']:.1f}/10" if pd.notna(source_movie['vote_average']) else 'N/A',
                'genres': ', '.join(source_movie['genres'][:3]) if isinstance(source_movie['genres'], list) else 'N/A'
            },
            'recommendations': recommendations
        }


def _load_model_in_background():
    """Load model in background thread"""
    global _RECOMMENDER, _MODEL_LOADING, _MODEL_LOAD_PROGRESS, _LOAD_ERROR
    
    _MODEL_LOADING = True
    _MODEL_LOAD_PROGRESS = 0
    _LOAD_ERROR = None
    
    # Check for model directory (configurable via settings or environment)
    candidate_dirs = []
    configured_dir = getattr(settings, 'MODEL_DIR', os.environ.get('MODEL_DIR', 'models'))
    candidate_dirs.append(Path(configured_dir))
    candidate_dirs.append(Path(settings.BASE_DIR) / 'training' / 'models')
    candidate_dirs.append(Path(settings.BASE_DIR) / 'static')

    model_dir = next((candidate for candidate in candidate_dirs if _has_model_artifacts(candidate)), None)
    
    try:
        def progress_callback(progress):
            global _MODEL_LOAD_PROGRESS
            _MODEL_LOAD_PROGRESS = progress
            logger.info(f"Model loading progress: {progress}%")

        if model_dir is not None:
            _RECOMMENDER = MovieRecommender(model_dir, progress_callback)
        else:
            logger.warning("No trained model artifacts found. Using built-in demo model.")
            _RECOMMENDER = MovieRecommender.from_demo_model(progress_callback)
        _MODEL_LOADING = False
        _MODEL_LOAD_PROGRESS = 100
        logger.info("Model loaded successfully")
    except Exception as e:
        _MODEL_LOADING = False
        _LOAD_ERROR = str(e)
        logger.error(f"Failed to load recommender: {e}")


def _start_model_loading():
    """Start model loading in background if not already started"""
    global _LOADING_THREAD, _RECOMMENDER, _MODEL_LOADING
    
    if _RECOMMENDER is None and not _MODEL_LOADING:
        if _LOADING_THREAD is None or not _LOADING_THREAD.is_alive():
            logger.info("Starting model loading in background...")
            _LOADING_THREAD = threading.Thread(target=_load_model_in_background, daemon=True)
            _LOADING_THREAD.start()


def _get_recommender():
    """Get or initialize the recommender singleton"""
    global _RECOMMENDER, _LOAD_ERROR
    
    if _RECOMMENDER is None:
        _start_model_loading()
        if _LOAD_ERROR:
            raise Exception(_LOAD_ERROR)
        return None
    
    return _RECOMMENDER


@require_http_methods(["GET", "POST"])
def main(request):
    """
    Main view for movie recommendation system.
    GET: Display search interface
    POST: Process search and display recommendations
    """
    # Start loading model if not already loading/loaded
    _start_model_loading()
    
    recommender = _get_recommender()
    
    # If model is still loading, show the page with loading state
    if recommender is None:
        if request.method == 'GET':
            return render(request, 'recommender/index.html', {
                'all_movie_names': [],
                'total_movies': 0,
            })
        else:
            # For POST requests, return error if model not ready
            return render(request, 'recommender/index.html', {
                'all_movie_names': [],
                'total_movies': 0,
                'error_message': 'Model is still loading. Please wait a moment and try again.',
            })
    
    # Model is loaded, proceed normally
    titles_list = list(recommender.title_to_idx.keys())
    
    if request.method == 'GET':
        return render(
            request,
            'recommender/index.html',
            {
                'all_movie_names': titles_list,
                'total_movies': len(titles_list),
            }
        )
    
    # POST request - process search
    movie_name = request.POST.get('movie_name', '').strip()
    
    if not movie_name:
        return render(
            request,
            'recommender/index.html',
            {
                'all_movie_names': titles_list,
                'total_movies': len(titles_list),
                'error_message': 'Please enter a movie name.',
            }
        )
    
    # Get recommendations
    result = recommender.get_recommendations(movie_name, n=15)
    
    if 'error' in result:
        return render(
            request,
            'recommender/index.html',
            {
                'all_movie_names': titles_list,
                'total_movies': len(titles_list),
                'input_movie_name': movie_name,
                'error_message': result['error'],
                'suggestions': result.get('suggestions', [])
            }
        )
    
    return render(
        request,
        'recommender/result.html',
        {
            'all_movie_names': titles_list,
            'input_movie_name': result['query_movie'],
            'source_movie': result['source_movie'],
            'recommended_movies': result['recommendations'],
            'total_recommendations': len(result['recommendations']),
        }
    )


@require_http_methods(["GET"])
def search_movies(request):
    """API endpoint for searching movies (autocomplete)"""
    query = request.GET.get('q', '').strip()
    
    if len(query) < 2:
        return JsonResponse({'movies': [], 'count': 0})
    
    try:
        recommender = _get_recommender()
        
        if recommender is None:
            return JsonResponse({'movies': [], 'count': 0, 'loading': True})
        
        matching_movies = recommender.search_movies(query, n=20)
        
        return JsonResponse({
            'movies': matching_movies,
            'count': len(matching_movies)
        })
        
    except Exception as e:
        logger.error(f"Error in search: {e}")
        return JsonResponse({'error': 'Search failed'}, status=500)


@require_http_methods(["GET"])
def model_status(request):
    """API endpoint to check model loading status"""
    global _RECOMMENDER, _MODEL_LOADING, _MODEL_LOAD_PROGRESS, _LOAD_ERROR
    
    # Start loading if not already started
    _start_model_loading()
    
    if _LOAD_ERROR:
        return JsonResponse({
            'loaded': False,
            'progress': 0,
            'status': 'error',
            'error': _LOAD_ERROR
        })
    elif _RECOMMENDER is not None:
        return JsonResponse({
            'loaded': True,
            'progress': 100,
            'status': 'ready'
        })
    elif _MODEL_LOADING:
        return JsonResponse({
            'loaded': False,
            'progress': _MODEL_LOAD_PROGRESS,
            'status': 'loading'
        })
    else:
        return JsonResponse({
            'loaded': False,
            'progress': 0,
            'status': 'initializing'
        })


@require_http_methods(["GET"])
def health_check(request):
    """Health check endpoint for monitoring"""
    try:
        recommender = _get_recommender()
        return JsonResponse({
            'status': 'healthy',
            'movies_loaded': recommender.config['n_movies'],
            'model_dir': str(recommender.model_dir),
            'model_loaded': True
        })
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JsonResponse({
            'status': 'unhealthy',
            'error': str(e)
        }, status=503)
