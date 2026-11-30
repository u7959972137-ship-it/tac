"""Prétraitement de sents.txt pour word2vec (TP3).

Même traitement que module4/s3_word_embeddings.ipynb (minuscules, unidecode,
wordpunct_tokenize, bigrammes puis trigrammes avec Phrases), mais :
  1. tokenisation parallélisée (multiprocessing) -> data/sents_tok.txt
  2. apprentissage des Phrases sur le fichier tokenisé (streaming)
  3. application des n-grammes en parallèle -> data/sents_ngrams.txt
Le corpus final (une phrase par ligne, tokens séparés par des espaces) est
ensuite utilisé en streaming par Word2Vec(corpus_file=...).
"""
import os
import time
from multiprocessing import Pool

from gensim.models.phrases import Phrases, Phraser
from gensim.models.word2vec import LineSentence
from nltk.tokenize import wordpunct_tokenize
from unidecode import unidecode

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data")
INFILE = f"{DATA}/sents.txt"
TOKFILE = f"{DATA}/sents_tok.txt"
OUTFILE = f"{DATA}/sents_ngrams.txt"
WORKERS = 4


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tokenize(line):
    return " ".join(unidecode(w.lower()) for w in wordpunct_tokenize(line))


_bigram = _trigram = None


def _init(bigram_path, trigram_path):
    global _bigram, _trigram
    _bigram = Phraser.load(bigram_path)
    _trigram = Phraser.load(trigram_path)


def apply_ngrams(line):
    return " ".join(_trigram[_bigram[line.split()]])


def main():
    if not os.path.exists(TOKFILE):
        log("1/3 tokenisation...")
        with open(INFILE, encoding="utf-8", errors="backslashreplace") as f, \
             open(TOKFILE + ".tmp", "w", encoding="utf-8") as out, Pool(WORKERS) as pool:
            for i, tok in enumerate(pool.imap(tokenize, f, chunksize=5000)):
                if tok:
                    out.write(tok + "\n")
                if i % 1_000_000 == 0:
                    log(f"   {i:,} phrases")
        os.rename(TOKFILE + ".tmp", TOKFILE)

    bigram_path, trigram_path = f"{DATA}/bigram_phraser.pkl", f"{DATA}/trigram_phraser.pkl"
    if not os.path.exists(trigram_path):
        log("2/3 bigrammes...")
        bigram = Phraser(Phrases(LineSentence(TOKFILE), max_vocab_size=10_000_000))
        bigram.save(bigram_path)
        log("    trigrammes...")
        trigram = Phraser(Phrases(bigram[LineSentence(TOKFILE)], max_vocab_size=10_000_000))
        trigram.save(trigram_path)

    log("3/3 application des n-grammes...")
    with open(TOKFILE, encoding="utf-8") as f, open(OUTFILE + ".tmp", "w", encoding="utf-8") as out, \
         Pool(WORKERS, initializer=_init, initargs=(bigram_path, trigram_path)) as pool:
        for i, sent in enumerate(pool.imap(apply_ngrams, f, chunksize=5000)):
            out.write(sent + "\n")
            if i % 1_000_000 == 0:
                log(f"   {i:,} phrases")
    os.rename(OUTFILE + ".tmp", OUTFILE)
    log("terminé")


if __name__ == "__main__":
    main()
