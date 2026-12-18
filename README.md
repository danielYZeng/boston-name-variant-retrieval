# Retrieving Boston transit and place information from riders' everyday names

CS 4220 final project. Compares BM25, character 4-gram BM25, and LLM query expansion on 20 judged queries (Q1–Q30 written).

- queries.tsv, narratives.md: queries, variant types, narratives
- judgments.csv, qrels.txt: 359 graded judgments (0–3), TREC format in qrels.txt
- expansion_prompt.txt, expansions.tsv: LLM expansion prompt and output
- corpus_documents.csv: the 914-document evaluated corpus (id, title, URL)
- results/: evaluation output quoted in the report
- *.py: collection, search, pooling, and evaluation scripts