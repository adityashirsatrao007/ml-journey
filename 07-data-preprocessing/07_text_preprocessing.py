import re
import string

# sample texts
texts = [
    "Hello World! This is a TEST sentence.",
    "The cats are running quickly across the field.",
    "I am enjoying machine learning and NLP!",
    "This is NOT a good example... or is it?",
    "The children were playing in the playground.",
    "Natural Language Processing is AMAZING."
]

print("=== original texts ===")
for t in texts:
    print(f"  {t}")

# ---- step 1: lowercasing ----
print("\n--- lowercasing ---")
lower_texts = [t.lower() for t in texts]
for t in lower_texts:
    print(f"  {t}")

# ---- step 2: removing punctuation ----
print("\n--- removing punctuation ---")
no_punct = [t.translate(str.maketrans('', '', string.punctuation)) for t in lower_texts]
for t in no_punct:
    print(f"  {t}")

# ---- step 3: removing numbers ----
print("\n--- removing numbers ---")
no_numbers = [re.sub(r'\d+', '', t) for t in no_punct]
for t in no_numbers:
    print(f"  {t}")

# ---- step 4: tokenization ----
print("\n--- tokenization ---")
tokens_list = [t.split() for t in no_numbers]
for tokens in tokens_list:
    print(f"  {tokens}")

# ---- step 5: removing stopwords ----
print("\n--- removing stopwords ---")
# basic stopword list (nltk has a bigger one)
stopwords = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself',
    'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them',
    'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this',
    'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
    'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
    'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from',
    'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
    'all', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
    'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
    's', 't', 'can', 'will', 'just', 'don', 'should', 'now'
}

no_stopwords = [[w for w in tokens if w not in stopwords] for tokens in tokens_list]
for tokens in no_stopwords:
    print(f"  {tokens}")

# ---- step 6: stemming (crude word reduction) ----
print("\n--- stemming (manual -Porter-ish) ---")
def simple_stem(word):
    """very simplified stemmer just for demo"""
    suffixes = ['ing', 'ly', 'ed', 'ious', 'ies', 'ive', 'es', 's', 'ment']
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word

stemmed = [[simple_stem(w) for w in tokens] for tokens in no_stopwords]
for tokens in stemmed:
    print(f"  {tokens}")
# stemming is rough - "running" → "runn", "happiness" → "happi"
# it's fast but not always accurate

# ---- step 7: lemmatization (proper word reduction) ----
print("\n--- lemmatization ---")
# simplified lemmatization with a dictionary
lemmas = {
    'running': 'run', 'played': 'play', 'playing': 'play',
    'children': 'child', 'cats': 'cat', 'quickly': 'quick',
    'enjoying': 'enjoy', 'amazing': 'amazing', 'machine': 'machine',
    'learning': 'learning', 'language': 'language', 'processing': 'processing',
    'natural': 'natural', 'sentence': 'sentence', 'example': 'example',
    'field': 'field', 'playground': 'playground', 'good': 'good'
}

lemmatized = [[lemmas.get(w, w) for w in tokens] for tokens in no_stopwords]
for tokens in lemmatized:
    print(f"  {tokens}")
# lemmatization uses vocabulary and morphological analysis
# "better" → "good", "running" → "run" (correct root)

# ---- full pipeline function ----
print("\n--- full preprocessing function ---")
def preprocess_text(text, remove_stops=True):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    tokens = text.split()
    if remove_stops:
        tokens = [w for w in tokens if w not in stopwords]
    tokens = [lemmas.get(w, w) for w in tokens]
    return ' '.join(tokens)

sample = "The cats are running quickly across the field!"
print(f"original: {sample}")
print(f"processed: {preprocess_text(sample)}")

# ---- stemming vs lemmatization ----
print("\n--- stemming vs lemmatization ---")
print("stemming: fast, crude, cuts words (runn, happi)")
print("lemmatization: slower, accurate, real words (run, happy)")
print("use stemming: when speed matters, text classification")
print("use lemmatization: when accuracy matters, chatbots, search")

# ---- when to NOT preprocess ----
print("\n--- when NOT to preprocess ---")
print("- sentiment analysis: 'NOT good' loses meaning if you remove 'not'")
print("- authorship detection: capitalization patterns matter")
print("- named entity recognition: case helps identify names")
print("- sometimes stopwords carry meaning in specific domains")

# TODO: install nltk and use WordNetLemmatizer for proper lemmatization
# TODO: try spaCy for much better NLP preprocessing
# TODO: experiment with TF-IDF after preprocessing to see what words matter most
