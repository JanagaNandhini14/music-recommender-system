# music_recommender.py
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# 🎵 Example dataset (you can later replace with Spotify/Kaggle dataset)
data = {
    'song': [
        'Shape of You', 'Believer', 'Someone Like You', 'Faded',
        'Thunder', 'Despacito', 'Counting Stars', 'Perfect',
        'Radioactive', 'Closer'
    ],
    'artist': [
        'Ed Sheeran', 'Imagine Dragons', 'Adele', 'Alan Walker',
        'Imagine Dragons', 'Luis Fonsi', 'OneRepublic', 'Ed Sheeran',
        'Imagine Dragons', 'Chainsmokers'
    ],
    'genre': [
        'Pop', 'Rock', 'Pop', 'EDM',
        'Rock', 'Latin', 'Pop', 'Pop',
        'Rock', 'Pop'
    ]
}
df = pd.DataFrame(data)

# 🔹 Feature Engineering: combine artist + genre
cv = CountVectorizer()
count_matrix = cv.fit_transform(df['artist'] + " " + df['genre'])

# 🔹 Compute similarity matrix
cos_sim = cosine_similarity(count_matrix)

# 🔹 Recommendation function
def recommend(song_name, top_n=3):
    if song_name not in df['song'].values:
        return f"❌ Song '{song_name}' not found in the dataset."
    
    idx = df[df['song'] == song_name].index[0]
    sim_scores = list(enumerate(cos_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]  # Skip itself
    
    recommendations = [df.iloc[i[0]]['song'] for i in sim_scores]
    return recommendations

# 🎶 Try it out
if __name__ == "__main__":
    print("🎵 Welcome to Music Recommender 🎵")
    print("Available songs:", list(df['song']))
    user_song = input("\nEnter a song name from above list: ")
    
    print("\nRecommended Songs:", recommend(user_song))
