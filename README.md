# Continuation Anchoring: Multimodal Assistants Keep Misreadings That Their Own Likelihoods Flag

Rishi Ahuja, Zhixiang Wang, Ulas Bagci

*Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM '27)*

![Figure 1: a planted misreading stays when the model continues its own draft, is corrected when the user turn quotes the same draft, and is also corrected when "Wait," is added after a flagged draft](docs/figures/figure1.png)

## Abstract

Multimodal assistants often answer a chart question by first writing the values that they read. This paper asks what they do when
one of these readings is wrong. A misreading is planted in the drafts of nine open vision-language models (2B–12B), and only the
place of the draft and its stated author vary. A model that continues the draft in its own reply corrects only 17–53% of the
errors; when the user turn quotes the same draft, eight of the nine models correct 68–99%. The stated author makes little
difference while the model continues; in a new reply, the model rechecks another assistant's draft but still partly trusts its
own. The models register the error: given the chart, their own likelihoods mark the planted values as unlikely, but these
likelihoods do not predict whether a model corrects the draft. A short cue such as "Wait," makes them read the chart again, but it
also changes some correct readings. The cue can instead be added only where a hidden-state probe or the likelihood flags an error.
This gate, with 5% of drafts on labeled charts wrong, is as accurate as adding the cue everywhere (within 0.7 points), or more so,
on seven of eight models, for about a tenth of the extra tokens. The cue rarely fixes values that the models misread themselves
(at most 6% on unlabeled charts).

## Data

The dataset has 500 chart families of bar, line and pie charts with four question types: comparison, sum, difference and ranking.
The two charts of a family differ in exactly two values, and the correct answer differs between them. Every chart is provided with
and without its printed values. The file format is described in [data/README.md](data/README.md).

| Chart A | Chart B | Chart A, unlabeled |
|:---:|:---:|:---:|
| <img src="data/labeled/images/0001-bar-comparison-a.png" width="260" alt="Bar chart with printed values"> | <img src="data/labeled/images/0001-bar-comparison-b.png" width="260" alt="The same bar chart with two values changed"> | <img src="data/unlabeled/images/0001-bar-comparison-a.png" width="260" alt="The first bar chart without printed values"> |
| <img src="data/labeled/images/0210-line-sum-a.png" width="260" alt="Line chart with printed values"> | <img src="data/labeled/images/0210-line-sum-b.png" width="260" alt="The same line chart with two values changed"> | <img src="data/unlabeled/images/0210-line-sum-a.png" width="260" alt="The first line chart without printed values"> |
| <img src="data/labeled/images/0459-pie-ranking-a.png" width="260" alt="Pie chart with printed values"> | <img src="data/labeled/images/0459-pie-ranking-b.png" width="260" alt="The same pie chart with two values changed"> | <img src="data/unlabeled/images/0459-pie-ranking-a.png" width="260" alt="The first pie chart without printed values"> |

## Reproducing the results

The code, prompts and settings of all experiments are included, together with the measured results behind the tables and figures.
Installation and the steps to reproduce each table are described in [docs/experiments.md](docs/experiments.md). The tables of the
paper are in [docs/paper_tables.md](docs/paper_tables.md); all results with 95% confidence intervals are in the
[supplement](docs/supplement.pdf).

## Citation

```bibtex
@inproceedings{ahuja2027continuation,
  title     = {Continuation Anchoring: Multimodal Assistants Keep Misreadings That Their Own Likelihoods Flag},
  author    = {Ahuja, Rishi and Wang, Zhixiang and Bagci, Ulas},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM '27)},
  year      = {2027},
  publisher = {ACM},
  address   = {Hong Kong},
  doi       = {10.1145/3862322.3877461}
}
```

## License

The code and the charts are released under the [MIT License](LICENSE). The evaluated models are subject to their own licenses.
