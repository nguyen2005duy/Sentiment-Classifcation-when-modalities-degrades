# Which speech path changes the decision?

[Four-page manuscript](../paper/crossed/main.pdf) · [Compact verification package](../results/crossed_paper.zip) · [Analysis plan](../experiments/crossed_protocol.md)

A switch means the predicted class changed when only one path changed background between white noise and competing speech at 5 dB. The other path uses each possible background in turn. Average within clip and give equal weight to the two sentiment classes. This measures sensitivity to interference type. It cannot establish which encoder causes more classification errors.

| Corpus and split | Sources | Transcript switches | Audio switches | Difference in points [98.75%] |
|---|---:|---:|---:|---:|
| MOSEI test | 439 | 17.26% | 6.41% | 10.85 [6.41, 15.81] |
| MELD test | 147 | 19.97% | 7.18% | 12.79 [5.64, 20.62] |
| MOSEI validation | 241 | 13.42% | 5.88% | 7.54 [1.97, 13.65] |
| MELD validation | 101 | 22.44% | 7.68% | 14.77 [5.73, 24.64] |

The gap remained positive across all 60 cohort, video and transcript combinations, with 718 of 720 individual architecture and seed comparisons positive. Both exceptions were Softmax with the first beam hypothesis on MOSEI validation. These checks reuse the same sources. The adjusted intervals cover four planned comparisons within an exploratory study informed by previous experiments. The earlier test and validation results for averaging transcripts remain mixed. [Method assessment](beam_decision.md).

[Decision patterns](../results/crossed_patterns.csv) · [Estimates](../results/crossed_effects.csv) · [Interventions](../results/crossed_comparisons.csv) · [Decoder repeats](../results/crossed_repeat.csv) · [All metrics](../results/crossed_metrics.csv)
