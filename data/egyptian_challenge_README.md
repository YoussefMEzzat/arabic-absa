# Egyptian dialect challenge set: instructions for the team

The models were trained on SemEval reviews (mostly MSA and Gulf dialect). This small set checks how they handle
**Egyptian Arabic**. Only humans write and label it. Never fill it with model outputs.

1. Copy `egyptian_challenge_TEMPLATE.csv` to `egyptian_challenge.csv` (same folder).
2. Write about 60 short hotel-review sentences in Egyptian dialect, one row each. Mix positive, negative and a few
   neutral. Include negation (`مش`, `مفيش`, `ما ... ش`), sarcasm, and sentences that mention two aspects.
3. For each row fill:
   - `id`: 1, 2, 3, ...
   - `sentence`: the sentence, e.g. `الأوضة كانت نضيفة بس التكييف مكانش شغال`
   - `category`: ONE SemEval category the sentence talks about, written exactly as one of the 34 names, e.g.
     `ROOMS#CLEANLINESS`, `ROOMS_AMENITIES#QUALITY`, `SERVICE#GENERAL`, `LOCATION#GENERAL`, `FOOD_DRINKS#QUALITY`,
     `HOTEL#PRICES`. If a sentence has two aspects, write two rows with the same sentence.
   - `polarity`: `positive`, `negative` or `neutral`
   - `author`: who wrote and labelled the row
   - `notes`: optional (e.g. "sarcasm", "negation")
4. Ideally a second member re-checks the labels.
5. Re-run notebook section 8.8. It evaluates automatically once the file exists.
