from __future__ import annotations

import re
import string
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Tuple

import requests
import matplotlib.pyplot as plt 

def get_text(url: str, timeout: int = 20) -> str:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.text

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)

def normalize_and_tokenize(text: str) -> List[str]:
    text = text.lower().translate(_PUNCT_TABLE)
    tokens = re.findall(r"[a-z]+", text)
    return tokens

def map_function(word: str) -> Tuple[str, int]:
    return word, 1


def shuffle_function(mapped: Iterable[Tuple[str, int]]) -> Iterable[Tuple[str, List[int]]]:
    grouped: Dict[str, List[int]] = defaultdict(list)
    for key, value in mapped:
        grouped[key].append(value)
    return grouped.items()


def reduce_function(kv: Tuple[str, List[int]]) -> Tuple[str, int]:
    key, values = kv
    return key, sum(values)


def map_reduce(words: List[str]) -> Dict[str, int]:
    with ThreadPoolExecutor() as ex:
        mapped = list(ex.map(map_function, words))

    shuffled = shuffle_function(mapped)

    with ThreadPoolExecutor() as ex:
        reduced = list(ex.map(reduce_function, shuffled))

    return dict(reduced)

def top_n(freqs: Dict[str, int], n: int = 10) -> List[Tuple[str, int]]:
    return Counter(freqs).most_common(n)


def visualize_top_words(freqs: Dict[str, int], n: int = 10, title: str = "Top Most Frequent Words") -> None:
    top = top_n(freqs, n)
    if not top:
        print("Nothing to plot: empty frequencies.")
        return

    words, counts = zip(*top)
    y_pos = range(len(words))

    plt.figure(figsize=(10, 6))
    plt.barh(y_pos, counts)
    plt.yticks(y_pos, words)
    plt.xlabel("Frequency")
    plt.ylabel("Words")
    plt.title(title)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    URL = "https://gutenberg.net.au/ebooks01/0100021.txt"

    try:
        raw_text = get_text(URL)
    except requests.RequestException as exc:
        raise SystemExit(f"Failed to download text: {exc}")

    words = normalize_and_tokenize(raw_text)
    freqs = map_reduce(words)
    
    visualize_top_words(freqs, n=10, title="Top 10 Most Frequent Words")