# Midi Beat Tracking Plus

Previously, I did online beat tracking (binary classification) for each onset. This approach however does not address
beat phase issues. We hope a neural model can address this problem better than post-processing.

We are also in the dire need of a better offline model that cleans up transcription error with a proper latency, so that
the users are hopefully then satisfied with the results.

This repo conducts further experiments and evaluations on:

1. Beat phase tracking
    - quantized beat phase classification
    - multi-level phase tracking
2. More extensive comparison with PM2S