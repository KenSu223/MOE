# Engine vs the checkpoint's own code (transformers 4.42.4), llamamoe2_top2

All quantities bit-identical: **True**. Reference: transformers_modules.4f1c13a24d3fdd3f074c965194c5b67870fcbcab.modeling_mixtral.MixtralForCausalLM, attention eager, moe_type modulelist, torch 2.15.0+cu132.

| batch | rows x T | F equal | max abs dF | final residual equal | layers MoE out equal | max abs out | top-k sets equal | weights equal |
|---|---|---|---|---|---|---|---|---|
| simple/batch40 | 40 x 3 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| simple/simple:train:316/A | 1 x 3 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| simple/simple:train:316/B | 1 x 3 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| simple/simple:train:480/A | 1 x 3 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| simple/simple:train:480/B | 1 x 3 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| nounpp/batch40 | 40 x 6 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| nounpp/nounpp:train:965/A | 1 x 6 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| nounpp/nounpp:train:965/B | 1 x 6 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| nounpp/nounpp:train:282/A | 1 x 6 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| nounpp/nounpp:train:282/B | 1 x 6 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| rc/batch40 | 40 x 7 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| rc/rc:train:30305/A | 1 x 7 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| rc/rc:train:30305/B | 1 x 7 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| rc/rc:train:6599/A | 1 x 7 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| rc/rc:train:6599/B | 1 x 7 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| within_rc/batch40 | 40 x 6 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| within_rc/within_rc:train:6796/A | 1 x 6 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| within_rc/within_rc:train:6796/B | 1 x 6 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| within_rc/within_rc:train:8643/A | 1 x 6 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
| within_rc/within_rc:train:8643/B | 1 x 6 | True | 0 | True | 32/32 | 0 | 32/32 | 32/32 |
