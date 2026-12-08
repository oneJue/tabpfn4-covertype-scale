# Advent of TabPFN-4 · Day 1

## Title

When does a taxi ETA need two million trips?

## Short description

We tested how much training history helps a rider’s ETA. Across 28,000 later NYC Yellow Taxi trips, increasing TabPFN-4 from 100k to all 2.21M eligible training trips brought 868 rides inside a five-minute error margin and moved 658 outside. On rare routes, average absolute error fell by 2.08 minutes. On the same 1M training rows, TabPFN-4 finished in 34.8 s versus 407.0 s for TabPFN-3.5. A second, seven-class Covertype experiment cut net errors from 4,269 to 2,008. The repository includes measured costs, paired taxi predictions, one-command reproduction and a narrated walkthrough.

## Links

- [Repository and results](https://github.com/oneJue/tabpfn4-covertype-scale)
- [Video](https://github.com/oneJue/tabpfn4-covertype-scale/blob/main/tabpfn4_covertype_story.mp4)
