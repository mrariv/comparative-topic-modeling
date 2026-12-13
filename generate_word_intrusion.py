"""
Regenerates word intrusion stimuli from saved models with improved methodology:
  - BERTopic topic words updated via update_topics() on lemmatized corpus so
    word forms are normalized (no inflection duplicates in Russian)
  - Junk topics filtered by per-topic coherence
  - Intruders drawn from semantically distant topics (max Jaccard distance)
  - No intruder word reused within the same model's stimulus set
  - Frequency-matched intruder selection among candidates
"""

import json
import random
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
from gensim.corpora import Dictionary
from gensim.models import LdaModel, CoherenceModel
from bertopic import BERTopic

from src.config import OUTPUTS_DIR, LEMMATIZATION_DIR, RANDOM_SEED, DATA_PATH
from src.data import load_corpus
from src.modeling import safe_split

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

N_STIMULI = 10       # stimuli per model
TOPN = 5             # topic words per stimulus (excluding intruder)
COHERENCE_PERCENTILE = 40  # drop topics below this percentile of per-topic coherence


# ── helpers ──────────────────────────────────────────────────────────────────

def jaccard_distance(set_a, set_b):
    union = set_a | set_b
    if not union:
        return 1.0
    return 1.0 - len(set_a & set_b) / len(union)


def build_word_frequencies(topics_words):
    counts = Counter(w for t in topics_words for w in t)
    sorted_words = [w for w, _ in counts.most_common()]
    return {w: rank for rank, w in enumerate(sorted_words)}


def select_stimuli(topics_words, per_topic_coherences, n=N_STIMULI, topn=TOPN):
    """
    Select n stimuli from topics_words.

    1. Filter topics below coherence percentile threshold.
    2. Sort remaining by coherence descending, take top n.
    3. For each topic, find the best intruder:
       - candidate pool from the most semantically distant topics (max Jaccard)
       - pick candidate closest in frequency rank to the topic words
       - never reuse an intruder word across stimuli for this model
    """
    scores = np.array(per_topic_coherences)
    threshold = np.percentile(scores, COHERENCE_PERCENTILE)
    valid = [
        (i, t) for i, (t, s) in enumerate(zip(topics_words, per_topic_coherences))
        if s >= threshold and len(set(t)) >= topn
    ]

    if len(valid) < n:
        print(f"  Warning: only {len(valid)} topics pass coherence filter, need {n}. Using all.")

    valid_sorted = sorted(valid, key=lambda x: per_topic_coherences[x[0]], reverse=True)
    selected = valid_sorted[:n]

    word_freq_ranks = build_word_frequencies(topics_words)
    used_intruders = set()
    stimuli = []

    for pos, (topic_idx, topic_words) in enumerate(selected):
        clean = list(dict.fromkeys(topic_words[:topn * 2]))[:topn]
        topic_set = set(clean)
        avg_rank = np.mean([word_freq_ranks.get(w, 9999) for w in clean])

        others = [(j, t) for j_pos, (j, t) in enumerate(selected) if j_pos != pos]
        others_by_distance = sorted(
            others,
            key=lambda x: jaccard_distance(set(x[1][:20]), set(topic_words[:20])),
            reverse=True
        )

        candidates = [
            w for _, t in others_by_distance
            for w in t[:7]
            if w not in topic_set and w not in used_intruders
        ]

        if len(candidates) < 3:
            candidates = [
                w for t in topics_words
                for w in t[:5]
                if w not in topic_set and w not in used_intruders
            ]

        if not candidates:
            print(f"  Warning: no valid intruder for topic_idx={topic_idx}, skipping.")
            continue

        intruder = min(candidates, key=lambda w: abs(word_freq_ranks.get(w, 9999) - avg_rank))
        used_intruders.add(intruder)

        words = clean + [intruder]
        random.shuffle(words)

        stimuli.append({
            "topic_id": int(topic_idx),
            "topic_coherence": float(round(per_topic_coherences[topic_idx], 4)),
            "words": words,
            "intruder": intruder
        })

    return stimuli


def bertopic_topics_to_words(model, dictionary, topn=10):
    """Extract topic words that exist in the given dictionary."""
    topics_dict = model.get_topics()
    result = []
    for topic_id, words in topics_dict.items():
        if topic_id == -1 or not words:
            continue
        clean_words = []
        for w, _ in words[:topn * 2]:
            tokens = (w.replace('«', '').replace('»', '').replace('"', '')
                       .replace('"', '').replace('.', '').replace(',', '')
                       .strip().split())
            for t in tokens:
                if t in dictionary.token2id and len(t) >= 2:
                    clean_words.append(t)
        if clean_words:
            result.append(clean_words[:topn])
    return result


def update_bertopic_with_lemmas(model, lemmatized_docs):
    """
    Refit BERTopic's CountVectorizer/c-TF-IDF on lemmatized documents,
    keeping the original UMAP+HDBSCAN clustering intact.
    Returns the updated model (in-place).
    """
    vectorizer = CountVectorizer(
        tokenizer=safe_split,
        preprocessor=None,
        token_pattern=None,
        lowercase=True,
        min_df=5,
        max_df=0.7,
        ngram_range=(1, 2)
    )
    model.update_topics(lemmatized_docs, vectorizer_model=vectorizer, top_n_words=20)
    return model


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading corpus and lemmatized texts...")
    df = load_corpus(path=DATA_PATH)

    lemmatized = pd.read_csv(f"{LEMMATIZATION_DIR}processed_texts.csv")["processed_text"].fillna("").tolist()

    # Lemmatized docs aligned 1-to-1 with df rows (same 144475 length)
    # Used for: LDA coherence reference, BERTopic update_topics, BERTopic coherence
    tokens_list = [text.split() for text in lemmatized if text.strip()]
    dictionary = Dictionary(tokens_list)
    dictionary.filter_extremes(no_below=10, no_above=0.5)

    print("Loading saved models...")
    lda_model = LdaModel.load(f"{OUTPUTS_DIR}lda_model")
    sbert_model = BERTopic.load(f"{OUTPUTS_DIR}bertopic_sbert")
    openai_model = BERTopic.load(f"{OUTPUTS_DIR}bertopic_openai")

    # Re-fit BERTopic topic word extraction on lemmatized docs.
    # Clustering (UMAP+HDBSCAN) is unchanged — only the vocabulary layer is updated.
    print("Updating BERTopic topic words with lemmatized corpus...")
    update_bertopic_with_lemmas(sbert_model, lemmatized)
    update_bertopic_with_lemmas(openai_model, lemmatized)
    print("  Done.")

    print("Extracting topic words...")
    topics_words_lda = [
        [word for word, _ in lda_model.show_topic(tid, topn=20)]
        for tid in range(lda_model.num_topics)
    ]
    # BERTopic words now filtered against lemmatized dictionary
    topics_words_sbert = bertopic_topics_to_words(sbert_model, dictionary, topn=20)
    topics_words_openai = bertopic_topics_to_words(openai_model, dictionary, topn=20)

    print("Computing per-topic coherences (this may take a few minutes)...")
    lda_per_topic = CoherenceModel(
        topics=topics_words_lda, texts=tokens_list,
        dictionary=dictionary, coherence="c_v"
    ).get_coherence_per_topic()

    sbert_per_topic = CoherenceModel(
        topics=topics_words_sbert, texts=tokens_list,
        dictionary=dictionary, coherence="c_v"
    ).get_coherence_per_topic()

    openai_per_topic = CoherenceModel(
        topics=topics_words_openai, texts=tokens_list,
        dictionary=dictionary, coherence="c_v"
    ).get_coherence_per_topic()

    print("\nGenerating stimuli...")
    print("  LDA:")
    lda_stimuli = select_stimuli(topics_words_lda, lda_per_topic)
    print(f"    {len(lda_stimuli)} stimuli generated")

    print("  SBERT:")
    sbert_stimuli = select_stimuli(topics_words_sbert, sbert_per_topic)
    print(f"    {len(sbert_stimuli)} stimuli generated")

    print("  OpenAI:")
    openai_stimuli = select_stimuli(topics_words_openai, openai_per_topic)
    print(f"    {len(openai_stimuli)} stimuli generated")

    for s in lda_stimuli:
        s["model"] = "LDA"
    for s in sbert_stimuli:
        s["model"] = "SBERT"
    for s in openai_stimuli:
        s["model"] = "OpenAI"

    all_stimuli = lda_stimuli + sbert_stimuli + openai_stimuli
    random.shuffle(all_stimuli)

    out_path = f"{OUTPUTS_DIR}word_intrusion_stimuli.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_stimuli, f, ensure_ascii=False, indent=2)

    print(f"\nSaved {len(all_stimuli)} stimuli to {out_path}")

    print("\n── Sanity checks ──")
    for model_name, stimuli in [("LDA", lda_stimuli), ("SBERT", sbert_stimuli), ("OpenAI", openai_stimuli)]:
        intruders = [s["intruder"] for s in stimuli]
        duplicates = [w for w, c in Counter(intruders).items() if c > 1]
        # Check for inflection duplicates within each stimulus
        inflection_issues = []
        for s in stimuli:
            stems = [w[:5] for w in s["words"]]
            if len(stems) != len(set(stems)):
                inflection_issues.append(s["topic_id"])
        print(f"  {model_name}: {len(stimuli)} stimuli | "
              f"{'NO duplicate intruders' if not duplicates else f'DUPLICATE intruders: {duplicates}'} | "
              f"{'NO near-duplicate words' if not inflection_issues else f'Possible inflection overlap in topic_ids: {inflection_issues}'}")


if __name__ == "__main__":
    main()
