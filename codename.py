from constants import *
import random

class Codename:

    def __init__(self, name: str):
        self.name = name
        print(f"Initializing Codename game: {name}")
        self.wordlist = self.read_wordlist()
        self.board = random.sample(self.wordlist, BOARD_CLUES) # take 25 w/o replacement
        self.blue_clues = random.sample(self.board, BLUE_CLUES)
        remaining_for_red = [word for word in self.board if word not in self.blue_clues]
        self.red_clues = random.sample(remaining_for_red, RED_CLUES)
        remaining_for_black = [word for word in remaining_for_red if word not in self.red_clues]
        self.black_clues = random.sample(remaining_for_black, BLACK_CLUE)
        remaining = [word for word in self.board if word not in self.blue_clues and word not in self.red_clues and word not in self.black_clues]
        self.neutral_clues = remaining

        self.word_types = {}
        for word in self.board:
            if word in self.blue_clues:
                self.word_types[word] = "blue"
            elif word in self.red_clues:
                self.word_types[word] = "red"
            elif word in self.black_clues:
                self.word_types[word] = "black"
            else:
                self.word_types[word] = "neutral"


    def read_wordlist(self):
        with open(WORDLIST, 'r') as file:
            words = [line.strip().lower() for line in file.readlines()]
        return words
    
    def __str__(self):
        return f"Codename Game: {self.name}\nBoard: {self.board}\nBlue Clues: {self.blue_clues}\nRed Clues: {self.red_clues}\nBlack Clue: {self.black_clues}"
    

if __name__ == "__main__":
    game = Codename("Test Game")
    print(game)