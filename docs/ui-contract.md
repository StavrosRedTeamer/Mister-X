# Engine / UI contract

The UI is built against `tests/ui/sample.json`, which has this shape. The engine must return the same.
```json
{"model": {"name": "", "family": "", "n_rows": 0, "row_dim": 0, "qtype": "", "remote": false, "can_turn_off": true},
 "tokens": [{"text": " France", "id": 0,
             "reads": [{"layer": 1, "ngram": 2, "head": 0, "tokens": [" of", " France"], "row": 0, "norm": 0.0}]}],
 "off": {"before": [["Paris", 0.9]], "after": [["Paris", 0.4]], "swapped": [["Paris", 0.5]],
         "per_token": [{"p": 0.7, "is_upper_bound": false}],
         "swap_text": "Once upon a time there was a small village near the sea."}}
```
- `off` is `null` until requested, and always when `can_turn_off` is false. `layer` is 0-based; `null` = model input (LongCat).
- `norm` is `null` if the row holds invalid numbers.
- `per_token[i].p`: probability of the original top answer with only token `i` turned off. If that answer leaves the returned list,
  `p` is the smallest listed probability and `is_upper_bound` is true.
- `swap_text`: the fixed sentence whose rows, in the same column, replace the swapped ones.
- `GET /api/info`, `POST /api/rows {"text"}`, `POST /api/off {"text"}`. Errors: HTTP 4xx/5xx with `{"error": "..."}`.
- `off` can take minutes the first time (the model loads): the page shows progress and stays usable.
