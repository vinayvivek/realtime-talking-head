# Visible artefacts: notes (final configuration)

Final configuration:
- **Model:** MuseTalk 1.5 + person-specific LoRA (E4a), TAESD decoder
- **Avatar:** curated idle loop, 720×720 output
- **Streaming:** chunk 100 ms / lookahead 120 ms, idle mode `real`

Each note gives where it shows, the evidence, and the cause or mitigation.

| # | Artefact | Where / when | Evidence | Cause | Status / mitigation |
|---|---|---|---|---|---|
| 1 | **Soft mouth region** (less fine texture than the real footage; teeth less defined) | every generated frame | `figures/before_after_test_a_grid.jpg`; recon LPIPS-mouth 0.294 (vs 0.369 pretrained) | Generation at a 256×256 face crop, then TAESD decode (2.5 dB below SD-VAE round-trip), then upscaled into a ~340×490 px face box | Reduced by LoRA (lips, moustache, beard restored); remains the main quality gap. Next: identity-distilled TAESD (E4d) or a 512 generator |
| 2 | **Texture pop at speech start/stop** | streaming, when VAD switches between generated and real idle frames | texture-jump metric 5.7× normal frame-to-frame change (E2e) | Real idle frames are sharper than generated ones | Kept by user preference (real footage in pauses looked better live). `--idle-mode generate` removes it (1.65×) at the cost of a uniformly softer mouth and +34 ms |
| 3 | **Pretrained model erased the moustache** | BEFORE model only | `figures/before_after_test_a_grid.jpg` (left) | Generic MuseTalk prior (documented weakness) | **Fixed by fine-tuning** (ArcFace 0.848 → 0.930) |
| 4 | **Mouth leads audio by 80 ms** | pretrained model only | SyncNet offset −2 frames (E1) | Model-side timing | Pretrained: +2-frame delay (E2a). LoRA model: natively aligned (offset 0), no delay |
| 5 | **Idle-loop jump** (12.8 px landmark jump once per loop) | original idle bank (two concatenated segments) | landmark displacement at the junction > natural motion maximum (11.9 px) | Concatenating non-contiguous segments | **Fixed:** one contiguous curated segment with ping-pong looping (max 4.4 px) |
| 6 | No head motion driven by speech | always | by design | Base frames come from the idle loop (natural sway and blinks); speech only drives the mouth | Out of scope for the assignment; noted for future work (audio-to-motion) |
| 7 | Streaming sync slightly below offline | streaming only | LSE-C 4.55 stream vs 4.84 offline (−6%) | Whisper's bidirectional encoder lacks right context at the stream edge | Accepted; extra lookahead did not measurably help (E3c) |

**Fixed during development (pipeline bugs, not model artefacts):**
- the 120 ms phone audio latency (E0.5)
- the demo client interleaving two WebSocket streams
- the file-stream regression

See `06_experiments.md`.
