# Day 025 demo output

Everything below came from the **FALLBACK tinyshakespeare** corpus (184k words of Shakespeare's plays, bundled, public domain, speaker labels removed). text8 could not be downloaded in the environment where this was run, so none of these numbers are text8 numbers.

Settings for both models: `--dim 100 --window 5 --neg 5 --epochs 10 --sample 1e-3 --min-count 5`, seed 0, on a 4-core cloud machine (single-threaded NumPy loop). The gensim rows use gensim 4.4.0 with 1 worker thread on the same tokens and settings.

Commands:

```bash
w2v train --corpus data/text8 --model sgns --dim 100 --window 5 --neg 5 --epochs 10 --sample 1e-3 --out runs/sgns.npz
w2v train --corpus data/text8 --model cbow --dim 100 --window 5 --neg 5 --epochs 10 --sample 1e-3 --out runs/cbow.npz
w2v eval runs/sgns.npz --analogies data/questions-words.txt --similarity data/wordsim353.tsv
w2v neighbors runs/sgns.npz king --k 8
w2v analogy runs/sgns.npz man king woman --k 3
w2v bench --corpus data/text8 --tokens 1000000 --sample 1e-3
python scripts/gensim_oracle.py --corpus tinyshakespeare --model sgns --epochs 10 --sample 1e-3
w2v plot runs/sgns.npz --words "king queen prince duke lord lady man woman father mother son daughter brother sister husband wife day night morning love hate death life" --out docs/map.png
```

```
### train sgns
!! using the FALLBACK tinyshakespeare (bundled, public domain, 184k words)
!! reason: text8 download failed: <urlopen error [Errno -2] Name or service not known>
corpus: FALLBACK tinyshakespeare (bundled, public domain, 184k words) | 183,599 tokens, 168,932 in vocab, 3,125 words (min_count 5)
epoch 1/10: loss 2.9460, 727,647 examples, 3.8s
epoch 10/10: loss 2.5449, 726,547 examples, 36.2s
trained sgns on FALLBACK tinyshakespeare (bundled, public domain, 184k words): 36.2s, 46,711 words/sec, final loss 2.5449
saved runs/sgns.npz (3,125 words x 100)
### eval sgns
model: sgns | corpus: FALLBACK tinyshakespeare (bundled, public domain, 184k words)
analogies: 616 of 19,544 questions in the top 3,125 words (3.2% coverage)
  3CosAdd: all 3.2% | semantic 11.3% | syntactic 0.8%
  3CosMul: all 3.2% | semantic 12.8% | syntactic 0.4%
wordsim: Spearman 0.382 on 45 of 353 pairs
### train cbow
!! using the FALLBACK tinyshakespeare (bundled, public domain, 184k words)
!! reason: text8 download failed: <urlopen error [Errno -2] Name or service not known>
corpus: FALLBACK tinyshakespeare (bundled, public domain, 184k words) | 183,599 tokens, 168,932 in vocab, 3,125 words (min_count 5)
epoch 1/10: loss 3.0864, 121,185 examples, 1.3s
epoch 10/10: loss 2.3423, 121,007 examples, 11.9s
trained cbow on FALLBACK tinyshakespeare (bundled, public domain, 184k words): 11.9s, 142,153 words/sec, final loss 2.3423
saved runs/cbow.npz (3,125 words x 100)
### eval cbow
model: cbow | corpus: FALLBACK tinyshakespeare (bundled, public domain, 184k words)
analogies: 616 of 19,544 questions in the top 3,125 words (3.2% coverage)
  3CosAdd: all 3.9% | semantic 11.3% | syntactic 1.7%
  3CosMul: all 2.6% | semantic 8.5% | syntactic 0.8%
wordsim: Spearman 0.344 on 45 of 353 pairs
### neighbors king
 0.7892  henry
 0.7595  lewis
 0.7575  edward
 0.7544  lawful
 0.7488  richard
 0.7462  england's
 0.7275  fourth
 0.7211  vi
### neighbors love
 0.7801  heart's
 0.7575  hate
 0.7036  suitors
 0.7031  love's
 0.6980  pure
 0.6943  ease
 0.6795  perfect
 0.6734  mild
### neighbors father
 0.8237  son
 0.8008  meaning
 0.7999  brother
 0.7980  kinsman
 0.7815  princely
 0.7701  exeter
 0.7642  youngest
 0.7636  ghostly
### neighbors death
 0.7380  banishment
 0.7298  pain
 0.7191  behold
 0.7137  curse
 0.7107  exile
 0.7067  wretched
 0.6996  sight
 0.6991  doom
### neighbors night
 0.7579  morning
 0.7526  wedding
 0.7282  morrow
 0.7064  church
 0.6943  feast
 0.6893  room
 0.6858  nights
 0.6732  peter
### analogy man king woman
man : king :: woman : ?   (3CosAdd)
   0.8610  lewis
   0.8594  england's
   0.8391  edward's
man : king :: woman : ?   (3CosMul)
   0.9461  edward's
   0.9450  england's
   0.9423  lewis
### analogy he his she
he : his :: she : ?   (3CosAdd)
   0.7926  her
   0.6810  fair
   0.6634  tender
he : his :: she : ?   (3CosMul)
   0.9106  her
   0.8597  fair
   0.8478  tender
### analogy good better great
good : better :: great : ?   (3CosAdd)
   1.0158  less
   0.9698  greater
   0.9449  report
good : better :: great : ?   (3CosMul)
   1.0430  less
   1.0056  greater
   1.0034  report
### analogy lord lady king
lord : lady :: king : ?   (3CosAdd)
   0.9332  bona
   0.9179  queen
   0.8984  virtuous
lord : lady :: king : ?   (3CosMul)
   0.9786  bona
   0.9728  queen
   0.9620  virtuous
### cbow neighbors
## king
 0.8248  richard
 0.8168  henry
 0.8065  edward
 0.7514  warwick
 0.7471  duke
## love
 0.7384  hate
 0.6280  heart's
 0.6197  ease
 0.6143  teach
 0.5859  heart
## father
 0.8722  son
 0.8307  brother
 0.8061  mother
 0.7712  husband
 0.7651  sovereign
## death
 0.7407  sight
 0.7350  earth
 0.6900  cruel
 0.6857  deadly
 0.6749  pain
## night
 0.7326  morning
 0.6898  morrow
 0.6891  anon
 0.6542  church
 0.6309  wedding
### bench t=1e-3
!! using the FALLBACK tinyshakespeare (bundled, public domain, 184k words)
!! reason: text8 download failed: <urlopen error [Errno -2] Name or service not known>
bench on FALLBACK tinyshakespeare (bundled, public domain, 184k words), 183,599 tokens, dim 100, window 5, neg 5, 1 epoch
model   batch  seconds   words/sec  examples/sec    loss
sgns      256     3.84      44,020       189,610   3.007
sgns     1024     3.48      48,588       209,284   3.013
sgns     4096     4.20      40,227       173,270   3.036
cbow      256     1.21     139,935       100,384   3.062
cbow     1024     1.01     166,477       119,424   3.102
cbow     4096     1.61     105,236        75,492   3.283
### bench t=1e-5
!! using the FALLBACK tinyshakespeare (bundled, public domain, 184k words)
!! reason: text8 download failed: <urlopen error [Errno -2] Name or service not known>
bench on FALLBACK tinyshakespeare (bundled, public domain, 184k words), 183,599 tokens, dim 100, window 5, neg 5, 1 epoch
model   batch  seconds   words/sec  examples/sec    loss
sgns      256     0.78     217,666       194,035   4.153
sgns     1024     0.84     200,774       178,977   4.154
sgns     4096     0.81     209,459       186,719   4.156
cbow      256     0.25     684,412       101,630   4.159
cbow     1024     0.25     672,115        99,804   4.159
cbow     4096     0.26     661,995        98,301   4.159
### gensim sgns
corpus: FALLBACK tinyshakespeare (bundled, public domain, 184k words) (183,599 tokens)
sgns, dim 100, window 5, neg 5, epochs 10, sample 0.001
                       seconds  3CosAdd  semantic  syntactic  3CosMul  WS353
tiny-word2vec             38.3     3.2%     11.3%       0.8%     3.2%  0.382
gensim (1 thread)          4.2     3.6%     12.1%       1.1%     3.1%  0.360
analogy questions scored: 616 of 19,544
### gensim cbow
corpus: FALLBACK tinyshakespeare (bundled, public domain, 184k words) (183,599 tokens)
cbow, dim 100, window 5, neg 5, epochs 10, sample 0.001
                       seconds  3CosAdd  semantic  syntactic  3CosMul  WS353
tiny-word2vec             10.5     3.9%     11.3%       1.7%     2.6%  0.344
gensim (1 thread)          1.2     4.1%     15.6%       0.6%     3.2%  0.364
analogy questions scored: 616 of 19,544
```

![2-D PCA map of 23 words](map.png)
