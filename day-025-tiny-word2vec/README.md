# Day 025: tiny-word2vec

**Date:** 2026-12-03

## What it does

`tiny-word2vec` is word2vec written from scratch in NumPy: skip-gram with negative sampling (SGNS) and CBOW, with every gradient written by hand and checked numerically. There is no gensim and no PyTorch in the package. A `w2v` CLI trains a model, finds nearest neighbours, solves analogies with 3CosAdd and 3CosMul, scores the Google analogy set and WordSim-353, draws a 2-D PCA map, benchmarks training speed and exports the plain word2vec text format.

```bash
w2v train --corpus data/text8 --model sgns --dim 100 --window 5 --neg 5 --epochs 10 --sample 1e-3 --out runs/sgns.npz
w2v neighbors runs/sgns.npz father --k 5
w2v analogy runs/sgns.npz he his she
```

```
!! using the FALLBACK tinyshakespeare (bundled, public domain, 184k words)
...
 0.8237  son
 0.8008  meaning
 0.7999  brother
 0.7980  kinsman
 0.7815  princely

he : his :: she : ?   (3CosAdd)
   0.7926  her
   0.6810  fair
   0.6634  tender
```

**Which corpus the results come from:** text8 could not be downloaded where this was built (its host was not reachable), so every number in this README comes from the bundled fallback, **tinyshakespeare** (184k words of Shakespeare, public domain). The CLI says so on every run, and the corpus name is saved inside each model and printed by `w2v eval`. With text8 present in `data/` the same commands train on text8.

## Why I built it

Word vectors are where "meaning as geometry" started, and I wanted to see the whole thing with nothing hidden: how a sliding window turns plain text into training pairs, why negative sampling makes it cheap, and whether a few hundred lines of NumPy really learn that *father* sits next to *son*. The bar was the gradient check (analytic gradients matching finite differences to 1e-6) and matching gensim's accuracy on the same corpus with the same settings.

## Tech used

- Python 3.10+, NumPy (vectorised minibatch SGD, sort plus `reduceat` scatter-adds, SVD)
- matplotlib for the PCA map
- pytest and pytest-cov
- gensim only in `scripts/gensim_oracle.py`, as an optional oracle; the `w2v` package never imports it

## How to run

```bash
cd day-025-tiny-word2vec
pip install -e ".[dev]"

# fetch text8, the Google analogy set and WordSim-353 (checksummed);
# if text8 can't be fetched, training falls back to the bundled corpus and says so
w2v download

# train, then explore
w2v train --corpus data/text8 --model sgns --dim 100 --window 5 --neg 5 --epochs 3 --out runs/sgns.npz
w2v train --corpus data/text8 --model cbow --out runs/cbow.npz
w2v neighbors runs/sgns.npz king --k 10
w2v analogy runs/sgns.npz man king woman          # man is to king as woman is to ?
w2v eval runs/sgns.npz --analogies data/questions-words.txt --similarity data/wordsim353.tsv
w2v plot runs/sgns.npz --words "king queen man woman paris france berlin germany" --out plots/map.png
w2v bench --corpus data/text8 --tokens 1000000
w2v export runs/sgns.npz runs/sgns.txt            # plain word2vec text format

# optional: gensim on the same tokens and settings, scored the same way
pip install gensim
python scripts/gensim_oracle.py --corpus data/text8 --model sgns --epochs 3

# tests and coverage
python -m pytest --cov
```

`--corpus` takes any text file, `data/text8`, or `tinyshakespeare` for the bundled corpus. `python -m w2v ...` works too.

| Module | What is in it |
|---|---|
| `w2v/corpus.py` | tokenizer, vocabulary with `min_count`, frequent-word subsampling |
| `w2v/sampling.py` | unigram^0.75 noise table, dynamic window, skip-gram pairs and CBOW context matrices |
| `w2v/model.py` | SGNS and CBOW loss and hand-written gradients, numerical gradient check |
| `w2v/train.py` | chunked, minibatched, vectorised SGD with linear learning-rate decay and a seeded RNG |
| `w2v/evaluate.py` | cosine neighbours, 3CosAdd and 3CosMul, analogy accuracy, Spearman on WordSim-353 |
| `w2v/viz.py` | PCA from scratch with SVD, 2-D scatter |
| `w2v/store.py` | `.npz` save/load (vectors, vocab, hyperparameters, corpus, stats), word2vec text export |
| `w2v/data.py` | downloads with SHA-256 checks, text8 size check, bundled fallback corpus |
| `w2v/cli.py` | the `w2v` command |

## How word2vec works

**1. Slide a window over the text.** Every word takes a turn as the centre, and the words around it are its context. The window is *dynamic*: for each centre a size `b` is drawn from 1 to `window`, so close words are used more often than far ones (a word at distance d is used with probability `(window - d + 1) / window`).

```
           b = 2 for this centre
        |<----------------------->|
 ...  the   old   king   of   england   was ...
       c-2   c-1  CENTRE  c+1   c+2
```

**2. Turn the window into examples.** Skip-gram makes one example per (centre, context) pair and predicts the context from the centre. CBOW makes one example per centre and predicts the centre from the average of its context.

```
skip-gram:  king -> old     king -> the     king -> of     king -> england
CBOW:       mean(the, old, of, england) -> king
```

Before this, frequent words are thinned out: a word with frequency `f` is kept with probability `sqrt(t/f) + t/f` (the word2vec C code's version of the paper's `1 - sqrt(t/f)` discard rule). *the* and *and* lose most of their copies, rare words keep all of theirs.

**3. Positive and negative pairs.** Predicting the right word out of the whole vocabulary needs a softmax over every word. Negative sampling replaces that with K small yes/no questions: is (king, england) a real pair? Yes. Are (king, sauce), (king, therefore), (king, swim) real? No. The fake words are drawn from the unigram distribution raised to 0.75, which gives rare words a better chance than their raw frequency would.

```
positive:  (king, england)         label 1
negatives: (king, sauce)           label 0
           (king, therefore)       label 0     K = neg per positive
           (king, swim)            label 0
```

**4. Two matrices.** Every word has two vectors: an input vector in `W_in` (used when it is the centre, or part of a CBOW context) and an output vector in `W_out` (used when it is the word being predicted). Only the input vectors are kept as the embeddings.

```
            W_in (V x D)                    W_out (V x D)
          +-------------+                 +-------------+
 king --> | h = v_king  |  dot product    | u_england   | <-- england (positive)
          +-------------+ -------------> | u_sauce     | <-- sauce   (negative)
                                          | u_swim      | <-- swim    (negative)
                                          +-------------+
```

**5. The sigmoid update.** With `s` the logistic sigmoid, the loss for one example is

```
L = -log s(u_o . h)  -  sum_k log s(-u_k . h)

g_o = s(u_o . h) - 1        (negative: pull u_o and h together)
g_k = s(u_k . h)            (positive: push u_k and h apart)

dL/dh   = g_o u_o + sum_k g_k u_k
dL/du_o = g_o h
dL/du_k = g_k h
```

and every touched row takes a step `row -= lr * gradient`, with `lr` falling linearly to almost zero over training. Words that keep turning up in the same contexts get pulled towards the same output vectors, so their input vectors end up close together. `w2v.model.gradient_check` compares these formulas with central finite differences on a tiny random problem; the relative error is about 1e-10 for both models (the test requires under 1e-6).

**Training in NumPy.** The C code updates one pair at a time. Here a chunk of 100k tokens is subsampled, turned into all of its pairs at once, shuffled, and trained in minibatches of 1,024: one batched dot product for all positives and negatives, then the row gradients are summed per word with a sort and `np.add.reduceat` and applied in one step.

**Analogies.** For *a : b :: c : ?* (man : king :: woman : ?), 3CosAdd picks the word `x` with the largest `cos(x, b) - cos(x, a) + cos(x, c)`, and 3CosMul (Levy and Goldberg) the largest `cos'(x, b) * cos'(x, c) / (cos'(x, a) + 0.001)` with `cos' = (cos + 1) / 2`, which stops one large similarity from dominating. The three query words are never allowed as answers.

## Results

All on the **fallback tinyshakespeare corpus** (183,599 tokens, 3,125 words with count of at least 5), `dim 100, window 5, neg 5, 10 epochs, sample 1e-3`, seed 0, single-threaded, on a 4-core cloud machine. Full output is in [`docs/results.md`](docs/results.md).

| | SGNS | CBOW |
|---|---|---|
| Training time (10 epochs) | 36.2 s | 11.9 s |
| Words/sec | 46,711 | 142,153 |
| Final loss (per example) | 2.545 | 2.342 |
| Analogies, 3CosAdd: all / semantic / syntactic | 3.2% / 11.3% / 0.8% | 3.9% / 11.3% / 1.7% |
| Analogies, 3CosMul: all / semantic / syntactic | 3.2% / 12.8% / 0.4% | 2.6% / 8.5% / 0.8% |
| WordSim-353 Spearman | 0.382 (45 pairs) | 0.344 (45 pairs) |

Only 616 of the 19,544 Google analogy questions (3.2%) have all four words in a vocabulary this small and this old, and only 45 of the 353 WordSim pairs, so these numbers are about Shakespeare, not about how good the method is. text8 (17M words) is the corpus that gives the well-known results.

**Against gensim** (gensim 4.4.0, 1 thread, same tokens and settings, scored by the same code):

| | seconds | 3CosAdd | semantic | syntactic | 3CosMul | WS353 |
|---|---|---|---|---|---|---|
| tiny-word2vec SGNS | 38.3 | 3.2% | 11.3% | 0.8% | 3.2% | 0.382 |
| gensim SGNS | 4.2 | 3.6% | 12.1% | 1.1% | 3.1% | 0.360 |
| tiny-word2vec CBOW | 10.5 | 3.9% | 11.3% | 1.7% | 2.6% | 0.344 |
| gensim CBOW | 1.2 | 4.1% | 15.6% | 0.6% | 3.2% | 0.364 |

Same quality, about 9 times slower than gensim's Cython loop.

**Nearest neighbours (SGNS):**

| word | top 5 |
|---|---|
| king | henry, lewis, edward, lawful, richard |
| love | heart's, hate, suitors, love's, pure |
| father | son, meaning, brother, kinsman, princely |
| death | banishment, pain, behold, curse, exile |
| night | morning, wedding, morrow, church, feast |

**Analogies (SGNS, 3CosAdd, top 3):**

- he : his :: she : ? gives **her**, fair, tender.
- good : better :: great : ? gives less, **greater**, report.
- man : king :: woman : ? gives lewis, england's, edward's. *Queen* is not in the top 3: in the history plays *king* sits next to names and countries far more than next to *man*. (lord : lady :: king : ? does put **queen** second, after *bona*, Lady Bona from Henry VI.)

**Bench** (`w2v bench`, one epoch over all 183,599 tokens, as the corpus is smaller than the 1M asked for):

```
sample 1e-3
model   batch  seconds   words/sec  examples/sec    loss
sgns      256     3.84      44,020       189,610   3.007
sgns     1024     3.48      48,588       209,284   3.013
sgns     4096     4.20      40,227       173,270   3.036
cbow      256     1.21     139,935       100,384   3.062
cbow     1024     1.01     166,477       119,424   3.102
cbow     4096     1.61     105,236        75,492   3.283
```

With the default `--sample 1e-5` the same bench runs 4 to 5 times faster in words/sec, because on a corpus this small that setting throws away 85% of the tokens.

**2-D map** (SGNS, first two principal components of 23 words): family words cluster on the left, time-of-day and life/death words on the right, titles (king, duke, lord) at the top.

![PCA map](docs/map.png)

## What I learned

- The whole of word2vec's maths is four lines (the gradients in step 5). The gradient check made them trustworthy before any training ran: after that, a slow loss curve pointed at the data or the settings, never at the maths.
- word2vec.c and gensim do not use the true CBOW gradient. Each context word gets the full `dL/dh`, not `dL/dh / n`. With a window of 5 a centre has about 6 context words on average, so my exact version moved the input vectors about 6 times less per step and scored 0.07 on WordSim-353 against gensim's 0.36; switching to the C code's update (the default, `--cbow-update exact` keeps the true gradient) brought it to 0.34.
- On a small corpus the `t = 1e-5` subsampling the papers use for billions of words removes 85% of all tokens and every word gets thinned. `1e-3` keeps 72%.
- Corpus cleaning matters as much as the model. Play scripts start every speech with a speaker line like `KING RICHARD II:`; left in, *king*'s neighbours were *ii*, *xi* and *plantagenet*. Dropping those lines raised WordSim-353 from 0.34 to 0.38.
- Minibatching works because most rows a batch touches are different words: summing the per-row gradients with one sort and `reduceat` costs about the same as `np.add.at` and is faster when a few words dominate the batch.

## Ideas to extend

- Train on text8 (or a Wikipedia dump) to get the classic 60%+ analogy accuracy and check the king/queen example properly.
- Hierarchical softmax as the alternative to negative sampling.
- fastText-style subword vectors, so unseen words still get a vector.
- Phrases (*new_york*) from bigram scores before training.
- Multiprocessing with shared-memory matrices, Hogwild style, to close some of the gap to gensim.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
