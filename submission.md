# Day 1 submission · Go Big with TabPFN-4

## Title

When does a taxi ETA need two million trips?

## Short description

We tested TabPFN-4 on 28,000 NYC taxi rides from a later week. Using 2.21M past trips instead of 100k cut average absolute error by just 6.6 seconds overall, but by 2.08 minutes on rarely seen routes. On the same 1M training trips, v4 finished the batch in 34.8 seconds versus 407.0 for v3.5, at twice the token cost. On UCI Covertype, accuracy rose from 96.33% to 98.27% as training grew from 100k to all 464,809 plots.

## Links

- Project: https://github.com/oneJue/tabpfn4-covertype-scale
- Narrated film (MP4, 1:43): https://raw.githubusercontent.com/oneJue/tabpfn4-covertype-scale/b1a50950e7b55602289743527aa69d381a2717d0/tabpfn4_covertype_story.mp4
