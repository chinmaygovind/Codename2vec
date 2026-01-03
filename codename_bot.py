import gensim
import gensim.downloader as api
import wordfreq
import os
import numpy as np
import scipy
import logging
import tqdm
from itertools import combinations, chain

from constants import *
from codename import Codename

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('codename_bot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)



class CodenameBot:
    

    def __init__(self, game: Codename):
        self.game = game
        # load word2vec model
        if os.path.exists(WORD2VEC_PATH):
            print(f"Loading model from {WORD2VEC_PATH}...")
            self.wv = gensim.models.KeyedVectors.load_word2vec_format(WORD2VEC_PATH, binary=True)
        else:
            print(f"Downloading model {WORD2VEC_MODEL}")
            self.wv = api.load(WORD2VEC_MODEL)
            print(f"Saving model to {WORD2VEC_PATH}...")
            self.wv.save_word2vec_format(WORD2VEC_PATH, binary=True)

        print(f"Model loaded. Vocabulary size: {len(self.wv.index_to_key)}")
        print("Loading word embeddings for game wordlist...")
        self.board_word_embeddings = self.load_word_embeddings()

    def load_word_embeddings(self):
        word_embeddings = {}
        for word in self.game.wordlist:
            if " " not in word: # single word entry
                if word not in self.wv:
                    logger.warning(f"Word '{word}' not in word2vec vocabulary.")
                word_embeddings[word] = self.wv[word]
            else: 
                words = word.split(" ")
                valid_embeddings = [self.wv[w] for w in words if w in self.wv]
                if valid_embeddings and len(valid_embeddings) == len(words):
                    avg_vector = sum(valid_embeddings) / len(valid_embeddings)
                    word_embeddings[word] = avg_vector
                else:
                    logger.warning(f"Phrase '{word}' has missing embedding in word2vec vocabulary.")
        return word_embeddings
    
    def find_best_clue(self, game: Codename, team: str):
        score_fn = self.get_game_score_function(game, team)
        candidates = []
        for word in tqdm.tqdm(self.wv.index_to_key, desc="Scoring candidate clues"):
            if word in game.board:
                continue  # skip board words
            score = score_fn(self.wv[word])
            candidates.append((word, score))
        candidates.sort(key=lambda x: x[1], reverse=True)
        # print t5
        print(game)
        print(f"Top clues for team '{team}':")
        for (word, score) in candidates[:10]:
            self.analyze_clue(word, game, team)


    def _normalize(self, vec):
        norm = np.linalg.norm(vec)
        return vec if norm == 0 else vec / norm

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def _cosine_sim(self, a, b):
        return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))
    
    def _transfer(self, x):
        return pow(x, 1)  # sharpen differences
    
    def get_game_score_function(self, game: Codename, team: str):
        targets = game.blue_clues if team == "blue" else game.red_clues
        opponents = game.red_clues if team == "blue" else game.blue_clues
        neutrals = game.neutral_clues
        blacks = game.black_clues

        weights = {
            "target": 10.0,
            "opponent": -3.0,
            "neutral": -1.0,
            "black": -3.0,
        }

        def score_fn(vec: np.ndarray) -> float:
            v = self._normalize(vec)
            total = 0.0
            for w in targets:
                total += weights["target"] * self._transfer(self._cosine_sim(v, self.board_word_embeddings[w]))
            for w in opponents:
                total += weights["opponent"] * self._transfer(self._cosine_sim(v, self.board_word_embeddings[w]))
            for w in neutrals:
                total += weights["neutral"] * self._transfer(self._cosine_sim(v, self.board_word_embeddings[w]))
            for w in blacks:
                total += weights["black"] * self._transfer(self._cosine_sim(v, self.board_word_embeddings[w]))
            return float(total)
        
        return score_fn
    
    def analyze_clue(self, clue, game: Codename, team: str):
        # show the similarity of a clue to all words on the board, sorting target and opponent clues w/ high similarities
        clue_vec = self.wv[clue]
        similarities = []
        for word in game.board:
            word_type = game.word_types[word]
            sim = self._cosine_sim(clue_vec, self.board_word_embeddings[word])
            similarities.append((word, word_type, sim))
        similarities.sort(key=lambda x: x[2], reverse=True)
        print(f"Clue: {clue}, top similarities: {similarities[:5]}")

if __name__ == "__main__":
    game = Codename("Test Game")
    logger.info("Initialized game: " + str(game))
    bot = CodenameBot(game)
    bot.find_best_clue(game, team="blue")