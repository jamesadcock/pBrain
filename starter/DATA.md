# Offline command benchmark · commands-v1

Use this fixture to check whether a tiny causal model can map a short English request to one of six structured calls, ask for a missing detail or decline an unrelated task. No command is executed. Generation and tests use only Python 3.11+ and the standard library.

From the pBrain project root, run

```sh
python3 starter/make_data.py --out data/commands-v1
python3 -m unittest discover -s starter -p 'test_make_data.py'
```

Reruns retain identical files and refuse to replace different content. The manifest records the version, counts and SHA-256 of every split. Its own expected SHA-256 is `f9b2f31ace028147c20047429502477fabf084d2a854b069927945d7ab7afb79`.

| File | Rows | Each of six tools | Clarify | Unsupported | Distinct phrasing families |
|---|---:|---:|---:|---:|---:|
| train.jsonl | 24,000 | 3,000 | 3,000 | 3,000 | 40 |
| val.jsonl | 1,000 | 125 | 125 | 125 | 22 |
| test.jsonl | 1,000 | 125 | 125 | 125 | 22 |

## Example

The only input text is the value of `prompt`. For “set the kitchen lights to 35%” the expected `target` is

```json
{"tool":"set_light","args":{"room":"kitchen","percent":35}}
```

Each JSONL object also has `id` (first 20 hex digits of the normalised prompt digest), `family` (base pattern identifier) and `category` (`call`, `clarify` or `unsupported`). Keep all three out of the model input. They are for auditing and scoring. Use a single deterministic JSON serialisation of the target in training. Compare parsed objects with strict types and exact field sets at evaluation. Reject duplicate keys, extra text, invalid numbers, or booleans in numeric fields.

## Output contract

| Tool | Required arguments | Interpretation |
|---|---|---|
| `set_timer` | `minutes` integer 1–240 | Relative duration with explicit units |
| `set_light` | `room` string, `percent` integer 0–100 | Absolute brightness |
| `set_heat` | `room` string, `degrees` integer 15–30 | Temperature in Celsius |
| `add_event` | `title`, `day`, `time` strings | Calendar entry |
| `set_alarm` | `day`, `time` strings | One alarm |
| `add_item` | `item` string, `quantity` integer 2–50 | Add items to a shopping list |
| `clarify` | `{}` | Supported request missing a required argument or timer unit |
| `unsupported` | `{}` | Speaker, oven, cancellation, removal or taxi request |

Days are lowercase English weekdays. Time uses 24-hour `HH:MM` at quarter-hour intervals. The closed lists for room, title and item are in `VALUES` in the generator. All values are fictional. No dates or time zones need resolving.

## Interpretation

Each base pattern, including its wrapper and value variants, belongs to just one split. The tests check normalised prompt and family separation, exact types, count balance, paired timer examples and byte reproducibility. Values and some combinations repeat by design. A score measures familiar slots in held-out phrasings. It cannot establish real-world reliability, general language skill or long-context quality.

Train the tokenizer and model exclusively on train. Select settings on validation. Keep test sealed until configurations and decoding are frozen. Review exact calls, argument errors, and the fraction of non-call requests that produce a call. A correct tool name with the wrong time is a failure.

For a stronger check, collect a separate, blinded set of 100–200 human-written commands before reviewing model outputs. Include corrections, colloquial phrasing, unfamiliar combinations, swapped numbers, missing details and unsupported actions that share keywords with valid tools. Agree labels independently, resolve disagreements, and separate genuinely out-of-domain requests. Report human results separately. Never add these examples to the same experiment's training or validation sets.
