# Why does a second transcript help?

Exploratory accounting identity fixed before computing the components. For each clip use binary correctness A and B from each single decode, M from embedding averaging, and first-pass request indicators gA and gB for each possible order. Let r be the request fraction. Then the equal-order advantage over random is

    ((gA+gB)/2-r) * (M-(A+B)/2) + (gA-gB)*(B-A)/4

The first term rewards concentrating calls on clips where mixing improves on an equally likely single decode. The second rewards requesting more often when starting from the wrong side of a disagreement. It is independent of which mixed decision wins. Inspect the second term on the same gates with a fair coin deciding which transcript prediction to retain after a request. This coin control has exactly the second term as its expected advantage over a single decode averaged across orders. Report noise minus unperturbed ASR separately. Use the same source and seed bootstrap. Treat all intervals as exploratory conditional on the computed schedules.
