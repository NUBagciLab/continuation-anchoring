# Chart data

500 chart families, 1,000 charts, each with and without its printed values (2,000 PNG files). The charts were generated for this
study; all values are invented and describe nothing real.

```text
labeled/     families.jsonl   images.jsonl   images/*.png     percentages printed on the chart
unlabeled/   families.jsonl   images.jsonl   images/*.png     the same charts without them
```

File names give the family, chart type, question type and view: `0001-bar-comparison-a.png` and `-b.png` are the two charts of family
`full-case-0001`.

**families.jsonl**, one line per family:

| Field | Meaning |
|---|---|
| `family_id` | for example `full-case-0001` |
| `chart_type`, `task` | `bar`, `line` or `pie`; `comparison`, `sum`, `difference` or `ranking` |
| `question`, `references` | the question, and its correct answer for chart A and chart B |
| `labels`, `values` | the ordered periods, and their percentages in chart A and chart B |
| `transfer` | the points moved between two periods; these two values differ between the charts |
| `parameters` | the periods or rank that the question asks about |
| `sampling`, `color_names` | how the family was sampled and drawn |

**images.jsonl**, one line per chart: `image_id`, `family_id`, `view_index` (0 for A, 1 for B), `path`, `labeled`, `values`, `sha256`
and `text_regions` (the position of every text on the chart, in pixels).

The charts come from the seed in [configs/charts.json](../configs/charts.json). `python -m anchoring.charts.generate --out runs/data`
writes the same files again, and `python -m anchoring.charts.check` checks them.
