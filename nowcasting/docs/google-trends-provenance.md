# Recovering original Google Trends collection (Sprint 1)

Source repository: [Google-Trends-for-economic-sectors](https://github.com/PhuocTri1603/Google-Trends-for-economic-sectors), branch `main`, Python scripts `Get list of topics related to economic sectors` and `Using pytrends to download data from Google Trends` (2021).

## Confirmed historical code

* `TrendReq(hl='en-US', tz=360)` was instantiated from `pytrends.request`.
* Candidate search topics were looked up with `pytrends.suggestions(keyword=name)`; the script selected all entries where `type == "Topic"`, stored returned `mid` identifiers in a CSV, and did **not** consistently require title equivalence. Consequence: suggestions may include semantically unrelated topics; retrieve exact historical mapping before batch collection.
* `pytrends.build_payload([mid], timeframe='all', geo=country, cat=0, gprop='')`, followed by `interest_over_time()[mid]`, downloaded one topic for one country per request.
* Another file contained manually written lists of Google Knowledge Graph MID identifiers; one manually defined `Individual_exact_topics` list was then overwritten using dynamic `EXACT_TOPICS`, so it was not the list actually used at the end of that program.
* Periodic CSVs `WeeklyTopics1.csv`, `WeeklyTopics2.csv`, `Topic.csv`, `ListofTopics.csv`, and country-list `countrieslist.xlsx` were referenced by Windows-local paths and are **not in the provided source repository**.
* Source code uses `pd.concat` to combine downloads; quarterly data was made with `resample('Q').mean()`; other routines included `np.log`, replacement of log(0)=-inf with zero, and `diff(52)` for weekly yearly growth. There is a probable typographical bug: `QTpoic = QTopic.diff(52)` but the following export uses `QTopic` instead, which would not contain the differenced values from that assignment.
* The code has a broad `except: AR[i] = np.NaN`; any future pipeline should instead record exceptions and not confuse request failure with zero search interest.
* The 2021 code `timeframe='all'` is not an assurance of invariant normalization or stable weekly frequency for a request run in 2026.

## Feature registry

`nowcasting/config/features.csv` preserves the 161 original column names and stable internal GT IDs. By the original column order, the first 86 fields (GT001–GT086, Events & Listings through Home Furnishings) correspond to Google Trends category-style labels. Subsequent 75 fields (GT087–GT161, Birthday through 2010 United States foreclosure crisis) correspond to Topic-style titles. This is a *provisional* label-based classification: we **do not** have original category IDs or verified title→MID mapping for all features. Never confuse the internal GT### ID with Google category or topic identifiers; duplicate names such as Bankruptcy/Bankruptcy.1 remain distinct.

## Minimal next steps

1. Build a category-tree ID lookup for first 86 features from `pytrends.categories()`, requiring an exact label/path disambiguation before data fetch.
2. Recover the historical `ListofTopics.csv` if available, or use `suggestions()` with explicit verified title/type/MID mapping and persist all candidate suggestions before choosing.
3. Test **one** category and **one** MID for VN in a small current-time window, persist the unmodified response, request parameters, timezone, retrieval timestamp, and any HTTP errors; do not silently fill missing with zero.
4. Add a controlled refresh with retries/backoff, checkpointing and per-request status; avoid aggressive bulk collection until authorization and rate limits are established.
5. Compare historical and newly collected overlapping periods before joining scaled Trends series. A naive concatenation of independently normalized 0–100 series is invalid.
6. Independently retrieve official quarterly GDP from a source available to each economy, with publication and units metadata.

No data was fetched from Google in this commit, and none of the original data or ANN predictions were modified. 
