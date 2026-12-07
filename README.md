# IR Project: search engine on MS MARCO

Project for the *Multimedia Information Retrieval and Computer Vision* course, MSc in Artificial Intelligence and Data Engineering, University of Pisa.

**Group:** Domenico Lenzerini, Alessandro Lagonegro, Ferdinando Muraca, Carlo Vincenzo Stanzione.

A complete search engine over the MS MARCO passage collection (8.8M passages), written from scratch in Python in the notebook `IR_Project.ipynb`.

- **Data preparation:** repair of the encoding artifacts in the collection (ftfy) and a preprocessing pipeline with normalisation, tokenisation that preserves URLs, emails, numbers and dates, stopword removal and Snowball stemming.
- **Collection statistics:** Zipf's and Heaps' laws on a sample of 100,000 documents.
- **Indexing:** inverted index built with SPIMI and k-way merge, also in a parallel version, compressed with d-gaps and variable byte encoding.
- **Retrieval:** Boolean queries (AND, OR) and ranked retrieval with TF-IDF and BM25, both term-at-a-time and document-at-a-time, plus query expansion with Rocchio.
- **Evaluation:** MS MARCO test queries of 2019 and 2020 (TREC Deep Learning); P@k, R@k, MAP, nDCG@10, RR@10, bpref; Wilcoxon significance tests, precision-recall curves, cache impact on efficiency, comparison with PyTerrier and error analysis.

Intermediate artifacts (repaired collection, indexes, runs) are loaded from Google Drive so the expensive steps can be skipped.
