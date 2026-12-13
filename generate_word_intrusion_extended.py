"""
Generates word intrusion stimuli for topics NOT already covered in
word_intrusion_stimuli.json. Covers all remaining topics without coherence
filtering (so coherence scores span the full range, enabling correlation
analysis with word intrusion scores).

Output: three balanced questionnaire files in outputs/word_intrusion_extended/
  questionnaire_1.json
  questionnaire_2.json
  questionnaire_3.json

Each questionnaire has a balanced mix of LDA / SBERT / OpenAI topics.
Intruder selection follows the same logic as generate_word_intrusion.py:
  - drawn from the most Jaccard-distant other topic (within the same model)
  - frequency-matched among candidates
  - no intruder word reused within the same model's stimulus set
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

TOPN = 5
EXISTING_STIMULI_PATH = f"{OUTPUTS_DIR}word_intrusion_stimuli.json"
OUTPUT_DIR = f"{OUTPUTS_DIR}word_intrusion_extended/"


# ── helpers (same as generate_word_intrusion.py) ─────────────────────────────

def jaccard_distance(set_a, set_b):
    union = set_a | set_b
    if not union:
        return 1.0
    return 1.0 - len(set_a & set_b) / len(union)


def build_word_frequencies(topics_words):
    counts = Counter(w for t in topics_words for w in t)
    sorted_words = [w for w, _ in counts.most_common()]
    return {w: rank for rank, w in enumerate(sorted_words)}


def bertopic_topics_to_words(model, dictionary, topn=10):
    topics_dict = model.get_topics()
    result = {}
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
            result[topic_id] = clean_words[:topn]
    return result


def update_bertopic_with_lemmas(model, lemmatized_docs):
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


def build_stimuli_for_model(
    model_name,
    all_topics_words,   # dict {topic_id: [words]}
    target_topic_ids,   # list of topic_ids to generate stimuli for
    per_topic_coherences,  # dict {topic_id: float}
):
    """
    Generate one stimulus per topic in target_topic_ids.
    Intruders are drawn from the full all_topics_words pool (all topics of this
    model) so even low-coherence topics have a rich candidate set.
    No intruder word is reused within this model's stimulus set.
    """
    word_freq_ranks = build_word_frequencies(list(all_topics_words.values()))
    used_intruders = set()
    stimuli = []

    all_topic_ids = list(all_topics_words.keys())

    for topic_idx in target_topic_ids:
        topic_words = all_topics_words.get(topic_idx)
        if not topic_words or len(set(topic_words)) < TOPN:
            print(f"  [{model_name}] topic_id={topic_idx}: too few words, skipping.")
            continue

        clean = list(dict.fromkeys(topic_words))[:TOPN]
        topic_set = set(clean)
        avg_rank = np.mean([word_freq_ranks.get(w, 9999) for w in clean])

        others = [
            (j, all_topics_words[j])
            for j in all_topic_ids
            if j != topic_idx
        ]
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
                w for t in all_topics_words.values()
                for w in t[:5]
                if w not in topic_set and w not in used_intruders
            ]

        if not candidates:
            print(f"  [{model_name}] topic_id={topic_idx}: no valid intruder, skipping.")
            continue

        intruder = min(candidates, key=lambda w: abs(word_freq_ranks.get(w, 9999) - avg_rank))
        used_intruders.add(intruder)

        words = clean + [intruder]
        random.shuffle(words)

        stimuli.append({
            "model": model_name,
            "topic_id": int(topic_idx),
            "topic_coherence": float(round(per_topic_coherences[topic_idx], 4)),
            "words": words,
            "intruder": intruder,
        })

    return stimuli


def split_into_questionnaires(stimuli, n=3):
    """
    Split stimuli into n balanced questionnaires, stratified by model so each
    questionnaire has a proportional mix of LDA / SBERT / OpenAI.
    """
    by_model = {}
    for s in stimuli:
        by_model.setdefault(s["model"], []).append(s)

    questionnaires = [[] for _ in range(n)]

    for model_name, items in by_model.items():
        random.shuffle(items)
        for i, item in enumerate(items):
            questionnaires[i % n].append(item)

    for q in questionnaires:
        random.shuffle(q)

    return questionnaires


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading existing stimuli to determine covered topics...")
    with open(EXISTING_STIMULI_PATH, encoding="utf-8") as f:
        existing = json.load(f)

    covered = {}
    for s in existing:
        covered.setdefault(s["model"], set()).add(s["topic_id"])
    for m, ids in covered.items():
        print(f"  {m}: already covered topic_ids = {sorted(ids)}")

    print("\nLoading corpus and lemmatized texts...")
    df = load_corpus(path=DATA_PATH)
    lemmatized = pd.read_csv(f"{LEMMATIZATION_DIR}processed_texts.csv")["processed_text"].fillna("").tolist()
    tokens_list = [text.split() for text in lemmatized if text.strip()]
    dictionary = Dictionary(tokens_list)
    dictionary.filter_extremes(no_below=10, no_above=0.5)

    print("Loading saved models...")
    lda_model = LdaModel.load(f"{OUTPUTS_DIR}lda_model")
    sbert_model = BERTopic.load(f"{OUTPUTS_DIR}bertopic_sbert")
    openai_model = BERTopic.load(f"{OUTPUTS_DIR}bertopic_openai")

    print("Updating BERTopic topic words with lemmatized corpus...")
    update_bertopic_with_lemmas(sbert_model, lemmatized)
    update_bertopic_with_lemmas(openai_model, lemmatized)

    print("Extracting topic words (all topics)...")
    lda_topics_words = {
        tid: [w for w, _ in lda_model.show_topic(tid, topn=20)]
        for tid in range(lda_model.num_topics)
    }
    sbert_topics_words = bertopic_topics_to_words(sbert_model, dictionary, topn=20)
    openai_topics_words = bertopic_topics_to_words(openai_model, dictionary, topn=20)

    lda_remaining = sorted(set(lda_topics_words.keys()) - covered.get("LDA", set()))
    sbert_remaining = sorted(set(sbert_topics_words.keys()) - covered.get("SBERT", set()))
    openai_remaining = sorted(set(openai_topics_words.keys()) - covered.get("OpenAI", set()))

    print(f"\nRemaining topics: LDA={len(lda_remaining)}, SBERT={len(sbert_remaining)}, OpenAI={len(openai_remaining)}")

    print("\nComputing per-topic coherences (all topics)...")
    lda_coherences_list = CoherenceModel(
        topics=list(lda_topics_words.values()), texts=tokens_list,
        dictionary=dictionary, coherence="c_v"
    ).get_coherence_per_topic()
    lda_coherences = {tid: lda_coherences_list[i] for i, tid in enumerate(lda_topics_words.keys())}

    sbert_topic_ids = list(sbert_topics_words.keys())
    sbert_coherences_list = CoherenceModel(
        topics=list(sbert_topics_words.values()), texts=tokens_list,
        dictionary=dictionary, coherence="c_v"
    ).get_coherence_per_topic()
    sbert_coherences = {tid: sbert_coherences_list[i] for i, tid in enumerate(sbert_topic_ids)}

    openai_topic_ids = list(openai_topics_words.keys())
    openai_coherences_list = CoherenceModel(
        topics=list(openai_topics_words.values()), texts=tokens_list,
        dictionary=dictionary, coherence="c_v"
    ).get_coherence_per_topic()
    openai_coherences = {tid: openai_coherences_list[i] for i, tid in enumerate(openai_topic_ids)}

    print("\nGenerating stimuli for remaining topics...")
    lda_stimuli = build_stimuli_for_model("LDA", lda_topics_words, lda_remaining, lda_coherences)
    sbert_stimuli = build_stimuli_for_model("SBERT", sbert_topics_words, sbert_remaining, sbert_coherences)
    openai_stimuli = build_stimuli_for_model("OpenAI", openai_topics_words, openai_remaining, openai_coherences)

    print(f"  LDA: {len(lda_stimuli)} stimuli")
    print(f"  SBERT: {len(sbert_stimuli)} stimuli")
    print(f"  OpenAI: {len(openai_stimuli)} stimuli")

    all_stimuli = lda_stimuli + sbert_stimuli + openai_stimuli
    print(f"  Total: {len(all_stimuli)} stimuli")

    print("\nSplitting into 3 questionnaires (stratified by model)...")
    questionnaires = split_into_questionnaires(all_stimuli, n=3)

    for i, q in enumerate(questionnaires, start=1):
        path = f"{OUTPUT_DIR}questionnaire_{i}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(q, f, ensure_ascii=False, indent=2)
        model_counts = Counter(s["model"] for s in q)
        print(f"  Questionnaire {i}: {len(q)} stimuli | {dict(model_counts)} → {path}")

    print("\n── Sanity checks ──")
    for model_name, stimuli in [("LDA", lda_stimuli), ("SBERT", sbert_stimuli), ("OpenAI", openai_stimuli)]:
        intruders = [s["intruder"] for s in stimuli]
        duplicates = [w for w, c in Counter(intruders).items() if c > 1]
        overlap = set(intruders) & covered.get(model_name, set())
        print(f"  {model_name}: "
              f"{'NO duplicate intruders' if not duplicates else f'DUPLICATE intruders: {duplicates}'} | "
              f"{'no overlap with existing' if not overlap else f'OVERLAP with existing stimuli: {overlap}'}")

    # Verify no topic_id overlap with existing stimuli
    print("\n── Coverage check ──")
    for model_name, stimuli in [("LDA", lda_stimuli), ("SBERT", sbert_stimuli), ("OpenAI", openai_stimuli)]:
        new_ids = {s["topic_id"] for s in stimuli}
        overlap = new_ids & covered.get(model_name, set())
        all_ids = new_ids | covered.get(model_name, set())
        print(f"  {model_name}: {len(new_ids)} new + {len(covered.get(model_name, set()))} existing = {len(all_ids)} total | "
              f"{'NO topic_id overlap' if not overlap else f'OVERLAP: {overlap}'}")


if __name__ == "__main__":
    main()
