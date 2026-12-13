from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from sklearn.feature_extraction.text import CountVectorizer
from gensim.models import LdaModel
from gensim.corpora import Dictionary
from src.data import load_corpus
from src.modeling import safe_split
from src.evaluation import compute_coherence, compute_diversity, compute_lda_diversity
from src.config import DATA_PATH, OUTPUTS_DIR, RANDOM_SEED
import pandas as pd
import json
import random
from run_pipeline import bertopic_topics_to_words

if __name__ == '__main__':
    random.seed(RANDOM_SEED)

    df = load_corpus(path=DATA_PATH)

    # Shared lemmatized reference corpus (same as LDA)
    lemmatized_texts = pd.read_csv("lemmatized/processed_texts.csv")["processed_text"].tolist()
    lemmatized_texts = [t if isinstance(t, str) and t.strip() else "" for t in lemmatized_texts]
    tokens_list = [text.split() for text in lemmatized_texts if text.strip()]
    dictionary = Dictionary(tokens_list)
    dictionary.filter_extremes(no_below=10, no_above=0.5)

    # Loading models
    lda_model = LdaModel.load(f"{OUTPUTS_DIR}lda_model")
    sbert_model = BERTopic.load(f"{OUTPUTS_DIR}bertopic_sbert")
    openai_model = BERTopic.load(f"{OUTPUTS_DIR}bertopic_openai")

    # --- Native coherence: BERTopic scored against its own raw vocabulary ---
    docs_original = pd.Series(df['text_for_llm']).fillna("").astype(str)
    original_tokens_list = [safe_split(text) for text in docs_original if text.strip()]
    original_dictionary = Dictionary(original_tokens_list)
    original_dictionary.filter_extremes(no_below=10, no_above=0.5)

    topics_words_sbert_native = bertopic_topics_to_words(sbert_model, original_dictionary, topn=10)
    sbert_coherence_native, _ = compute_coherence(topics_words_sbert_native, original_tokens_list, original_dictionary)

    topics_words_openai_native = bertopic_topics_to_words(openai_model, original_dictionary, topn=10)
    openai_coherence_native, _ = compute_coherence(topics_words_openai_native, original_tokens_list, original_dictionary)

    # --- Comparable coherence: all models scored against the shared lemmatized corpus ---
    lemmatized_vectorizer = CountVectorizer(
        tokenizer=safe_split,
        preprocessor=None,
        token_pattern=None,
        lowercase=True,
        min_df=5,
        max_df=0.7,
        ngram_range=(1, 2),
    )
    ctfidf_model = ClassTfidfTransformer(bm25_weighting=True, reduce_frequent_words=True)

    sbert_model.update_topics(lemmatized_texts, vectorizer_model=lemmatized_vectorizer, ctfidf_model=ctfidf_model)
    openai_model.update_topics(lemmatized_texts, vectorizer_model=lemmatized_vectorizer, ctfidf_model=ctfidf_model)

    topics_words_lda = [
        [word for word, _ in lda_model.show_topic(i, topn=10)]
        for i in range(lda_model.num_topics)
    ]
    lda_coherence, _ = compute_coherence(topics_words_lda, tokens_list, dictionary)
    lda_diversity = compute_lda_diversity(lda_model)

    topics_words_sbert = bertopic_topics_to_words(sbert_model, dictionary, topn=10)
    sbert_coherence, _ = compute_coherence(topics_words_sbert, tokens_list, dictionary)
    sbert_diversity = compute_diversity(sbert_model)

    topics_words_openai = bertopic_topics_to_words(openai_model, dictionary, topn=10)
    openai_coherence, _ = compute_coherence(topics_words_openai, tokens_list, dictionary)
    openai_diversity = compute_diversity(openai_model)

    print("\n=== Native (each model vs its own vocabulary) ===")
    print(f"LDA    — coherence: {lda_coherence:.4f}  (lemmatized, same as comparable)")
    print(f"SBERT  — coherence: {sbert_coherence_native:.4f}")
    print(f"OpenAI — coherence: {openai_coherence_native:.4f}")

    print("\n=== Comparable (all models vs shared lemmatized corpus) ===")
    print(f"LDA    — coherence: {lda_coherence:.4f}, diversity: {lda_diversity:.4f}")
    print(f"SBERT  — coherence: {sbert_coherence:.4f}, diversity: {sbert_diversity:.4f}")
    print(f"OpenAI — coherence: {openai_coherence:.4f}, diversity: {openai_diversity:.4f}")

    results = pd.DataFrame({
        "model": ["LDA", "SBERT", "OpenAI"],
        "coherence_native": [lda_coherence, sbert_coherence_native, openai_coherence_native],
        "coherence_comparable": [lda_coherence, sbert_coherence, openai_coherence],
        "diversity": [lda_diversity, sbert_diversity, openai_diversity],
    })
    results.to_csv(f"{OUTPUTS_DIR}results.csv", index=False)
    print(f"\nResults saved to {OUTPUTS_DIR}results.csv")