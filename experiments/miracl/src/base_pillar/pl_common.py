"""Shared pieces of our PILLAR re-implementation: a Lucene-EnglishAnalyzer-like analyzer (lowercase, alphanumeric tokens,
possessive 's removed, Lucene's 33 English stop words, Porter stemmer), Pyserini's BM25 (k1 = 0.9, b = 0.4, Lucene idf)
and the paths of our corpora, query subsets and DenseOn vectors."""
import json
import math
import re
from pathlib import Path

import numpy as np

RUNS = Path('/encore/runs')
QUALITY = Path('/encore/archive/miracl/base/pillar/views') / 'quality'
CAMPAIGN = Path('/encore/archive/miracl/base/pillar/views') / 'campaign'
SEEDS = Path('/encore/archive/miracl/base/pillar/views') / 'seeds'
CORPUS = Path('/encore/base/encbench/data')
DATASETS = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
TAGS = ['pub_s1', 'leg_s2', 'leg_s3']
K1, B = 0.9, 0.4

STOP = set('a an and are as at be but by for if in into is it no not of on or such that the their then there these they '
           'this to was will with'.split())
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")
# PILLAR-Bin's strictEnglishAnalyzer (bluge): letter runs, lower case, bluge's 174 English stop words (the Snowball list)
STOP_BLUGE = set("""i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers herself
it its itself they them their theirs themselves what which who whom this that these those am is are was were be been being
have has had having do does did doing would should could ought i'm you're he's she's it's we're they're i've you've we've
they've i'd you'd he'd she'd we'd they'd i'll you'll he'll she'll we'll they'll isn't aren't wasn't weren't hasn't haven't
hadn't doesn't don't didn't won't wouldn't shan't shouldn't can't cannot couldn't mustn't let's that's who's what's here's
there's when's where's why's how's a an the and but if or because as until while of at by for with about against between
into through during before after above below to from up down in out on off over under again further then once here there
when where why how all any both each few more most other some such no nor not only own same so than too very""".split())
LETTERS = re.compile(r"[^\W\d_]+")


class Porter:
    """Martin Porter's 1980 algorithm as in his reference implementation (the one Lucene's PorterStemmer ports)."""

    def __init__(self):
        self.cache = {}

    def cons(self, i):
        c = self.b[i]
        if c in 'aeiou':
            return False
        if c == 'y':
            return i == 0 or not self.cons(i - 1)
        return True

    def m(self):
        n, i = 0, 0
        while True:
            if i > self.j:
                return n
            if not self.cons(i):
                break
            i += 1
        i += 1
        while True:
            while True:
                if i > self.j:
                    return n
                if self.cons(i):
                    break
                i += 1
            i += 1
            n += 1
            while True:
                if i > self.j:
                    return n
                if not self.cons(i):
                    break
                i += 1
            i += 1

    def vowelinstem(self):
        return any(not self.cons(i) for i in range(self.j + 1))

    def doublec(self, j):
        return j >= 1 and self.b[j] == self.b[j - 1] and self.cons(j)

    def cvc(self, i):
        if i < 2 or not self.cons(i) or self.cons(i - 1) or not self.cons(i - 2):
            return False
        return self.b[i] not in 'wxy'

    def ends(self, s):
        n = len(s)
        if n > self.k + 1 or self.b[self.k - n + 1:self.k + 1] != s:
            return False
        self.j = self.k - n
        return True

    def setto(self, s):
        self.b = self.b[:self.j + 1] + s
        self.k = self.j + len(s)

    def r(self, s):
        if self.m() > 0:
            self.setto(s)

    def step1ab(self):
        if self.b[self.k] == 's':
            if self.ends('sses'):
                self.k -= 2
            elif self.ends('ies'):
                self.setto('i')
            elif self.b[self.k - 1] != 's':
                self.k -= 1
        if self.ends('eed'):
            if self.m() > 0:
                self.k -= 1
        elif (self.ends('ed') or self.ends('ing')) and self.vowelinstem():
            self.k = self.j
            if self.ends('at'):
                self.setto('ate')
            elif self.ends('bl'):
                self.setto('ble')
            elif self.ends('iz'):
                self.setto('ize')
            elif self.doublec(self.k):
                self.k -= 1
                if self.b[self.k] in 'lsz':
                    self.k += 1
            elif self.m() == 1 and self.cvc(self.k):
                self.setto('e')

    def step1c(self):
        if self.ends('y') and self.vowelinstem():
            self.b = self.b[:self.k] + 'i' + self.b[self.k + 1:]

    STEP2 = {'a': [('ational', 'ate'), ('tional', 'tion')], 'c': [('enci', 'ence'), ('anci', 'ance')],
             'e': [('izer', 'ize')], 'l': [('bli', 'ble'), ('alli', 'al'), ('entli', 'ent'), ('eli', 'e'), ('ousli', 'ous')],
             'o': [('ization', 'ize'), ('ation', 'ate'), ('ator', 'ate')],
             's': [('alism', 'al'), ('iveness', 'ive'), ('fulness', 'ful'), ('ousness', 'ous')],
             't': [('aliti', 'al'), ('iviti', 'ive'), ('biliti', 'ble')], 'g': [('logi', 'log')]}
    STEP3 = {'e': [('icate', 'ic'), ('ative', ''), ('alize', 'al')], 'i': [('iciti', 'ic')],
             'l': [('ical', 'ic'), ('ful', '')], 's': [('ness', '')]}
    STEP4 = {'a': ['al'], 'c': ['ance', 'ence'], 'e': ['er'], 'i': ['ic'], 'l': ['able', 'ible'],
             'n': ['ant', 'ement', 'ment', 'ent'], 'o': ['ion', 'ou'], 's': ['ism'], 't': ['ate', 'iti'], 'u': ['ous'],
             'v': ['ive'], 'z': ['ize']}

    def step2(self):
        if self.k < 1:
            return
        for suffix, rep in self.STEP2.get(self.b[self.k - 1], []):
            if self.ends(suffix):
                self.r(rep)
                return

    def step3(self):
        for suffix, rep in self.STEP3.get(self.b[self.k], []):
            if self.ends(suffix):
                self.r(rep)
                return

    def step4(self):
        if self.k < 1:
            return
        for suffix in self.STEP4.get(self.b[self.k - 1], []):
            if self.ends(suffix):
                if suffix == 'ion' and not (self.j >= 0 and self.b[self.j] in 'st'):
                    return
                break
        else:
            return
        if self.m() > 1:
            self.k = self.j

    def step5(self):
        self.j = self.k
        if self.b[self.k] == 'e':
            a = self.m()
            if a > 1 or (a == 1 and not self.cvc(self.k - 1)):
                self.k -= 1
        if self.b[self.k] == 'l' and self.doublec(self.k) and self.m() > 1:
            self.k -= 1

    def stem(self, word):
        hit = self.cache.get(word)
        if hit is not None:
            return hit
        if len(word) <= 2:
            self.cache[word] = word
            return word
        self.b, self.k, self.j = word, len(word) - 1, 0
        self.step1ab()
        if self.k > 0:
            self.step1c()
            self.step2()
            self.step3()
            self.step4()
            self.step5()
        out = self.b[:self.k + 1]
        self.cache[word] = out
        return out


def analyze(text, porter):
    out = []
    for t in TOKEN.findall(text.lower()):
        if t.endswith("'s"):
            t = t[:-2]
        if t and t not in STOP:
            out.append(porter.stem(t))
    return out


def analyze_bluge(text, porter):
    """PILLAR-Bin's analyzer with Porter standing in for its Snowball English stemmer; terms of 2-40 letters after
    stemming (bluge's length filter runs last)."""
    out = []
    for t in LETTERS.findall(text.lower()):
        if t not in STOP_BLUGE:
            t = porter.stem(t)
            if 2 <= len(t) <= 40:
                out.append(t)
    return out


def idf(df, n):
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def tf_part(tf, dl, avgdl):
    return tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / avgdl))


def queries(ds):
    q = QUALITY / ds
    return (json.loads((q / 'query_ids.json').read_text()), json.loads((q / 'query_texts.json').read_text()),
            json.loads((q / 'qrels.json').read_text()))


def dense(ds):
    pub = CAMPAIGN / f'fresh_{ds}' / 'fp32_prepared'
    meta = json.loads((pub / 'prepared.done.json').read_text())
    n = meta['N']
    vec = np.memmap(pub / 'vectors_pca.f32', dtype=np.float32, mode='r', shape=(n, 768))
    qv = np.fromfile(pub / 'queries_pca.f32', dtype=np.float32).reshape(-1, 768)
    ids = json.loads((pub / 'doc_ids.json').read_text())
    return n, vec, qv, ids, json.loads((pub / 'query_ids.json').read_text())
