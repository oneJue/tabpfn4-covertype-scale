# Advent of TabPFN-4 — Day 1 submission

## Short description (form field)

I measured what extra training rows buy with TabPFN-4 on UCI Covertype. Using one fixed 116,203-row test set, accuracy rises from 96.33% at 100k training rows to 97.62% at 250k and 98.27% with all 464,809 training rows. I also ran TabPFN-3.5 on identical splits to separate model quality from serving efficiency. The repository records measured tokens, end-to-end times, hardware, raw run logs, reproducible commands, and an explainer video.

## Links

- Repository: https://github.com/oneJue/tabpfn4-covertype-scale
- Video: https://github.com/oneJue/tabpfn4-covertype-scale/blob/main/tabpfn4_covertype_story.mp4
