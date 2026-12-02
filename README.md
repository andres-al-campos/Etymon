# Etymon

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=FFD43B)
[![License](https://img.shields.io/github/license/andres-al-campos/Etymon?color=2a8f3a)](LICENSE)

![Etymon finding the words that connect spring, summer and winter, with the path to each](docs/demo.webp)

Give it cat and lion and it finds the words close to both, with the path it walked to each: lion, leopard, cats. It's for word games, brainstorming, or naming the category a list belongs to. It runs a quick overlap of nearest neighbors and a deeper walk through a graph of word embeddings, then ranks every candidate by its weakest link.

## Why Etymon

[Missing Links](https://www.the-crossword-solver.com/missing) finds a word that makes a compound or phrase with two others. [OneLook](https://www.onelook.com/thesaurus/) finds more words like your examples. Etymon looks for a word close in meaning to every word you give:

- **As many words as you like.** Each answer is scored by its weakest link, so a word close to only some of yours ranks lower.
- **It shows how it got there.** You see the path from each word to the answer.
- **It runs on your own computer**, with no account.

## Features

### Connecting words

- **Two searches, merged.** One finds words near all of yours. The other walks outward from each word, up to 2 steps and 500 words, taking the 15 closest at each step, and keeps the words they all reach. The best answers from both are ranked together.
- **Paths.** When the second search found the answer, its path is shown, such as lion → leopard → cats.
- **Exclude words.** Name answers you don't want.

### Exploring

- **Neighbors.** The words nearest to a word, with how close each is. In the browser, click one to see its own neighbors.

### Where you use it

- **Browser.** A page with both of the above.
- **Terminal.** The same, [below](#command-line).
- **JSON API.** `/api/search`, `/api/neighbors`, `/api/similarity` and `/api/stats`.

### Settings

- **Vocabulary** (`--vocab`). How many of the most common words to use. Words of one letter, or with anything but letters, are left out.
- **Neighbors per word** (`--top-k`). More gives bigger leaps and more noise.

## Compatibility

- **Computer:** Python 3.10 or later with [uv](https://docs.astral.sh/uv/).
- **Words:** English, from [GloVe](https://github.com/stanfordnlp/GloVe), a Stanford dataset of how words are used together.
- **Network:** the server also answers other devices on your network, so stop it on a network you don't trust.

## Getting Started

```bash
git clone https://github.com/andres-al-campos/Etymon.git
cd Etymon
uv run server.py
```

Then open http://localhost:8080. The first run downloads GloVe, about 822 MB, and builds the word graph from it. Later runs reuse that graph.

## Command Line

```bash
uv run graph.py search cat lion tiger --avoid king   # words that link these; --limit sets how many
uv run graph.py neighbors engine --n 50              # words nearest to one
uv run graph.py build --vocab 75000 --top-k 200      # build again with other settings
uv run graph.py build path/to/glove.6B.300d.txt      # build from your own copy of GloVe
```

## Project Structure

```
Etymon/
├── graph.py         # building the word graph, and both searches
├── server.py        # the local server and its JSON API
├── ui.html          # the page
└── graph_data/      # the graph, made on the first run
```

## License

[AGPL-3.0](LICENSE). How the search works is in [development](docs/development.md).
