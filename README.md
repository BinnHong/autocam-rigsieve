# AutoCam-RigSieve

**English** · [한국어](README.ko.md)　|　[Results](docs/results.md) · [Reproduction](docs/reproduction.md) · [Licenses](NOTICE.md)

Can a driving planner process fewer views without changing the path it chooses? AutoCam-RigSieve tests this with a frozen [LoRD-S](https://github.com/valeoai/lord) encoder and [DrivoR](https://github.com/valeoai/DrivoR) planner on 100 frames from ten nuScenes Mini scenes. The code supports direct CPU inference, replay from cached tokens and diagnosis of path changes.

**Completed exploratory study.** We kept all four cameras and rendered 36 of 47 virtual views using a fixed list for each calibration. On the same 40 evaluation frames, median CPU latency fell **26.3%** in a follow-up measurement. Mean final displacement error (FDE) at four seconds fell by 0.088 m, but the worst increase was **4.915 m**.

![CPU latency and sensitivity of the mean FDE change to individual frames](docs/figures/latency.png)

Omitting the frame with the largest improvement reverses the mean change to **+0.057 m**. We found no reliable accuracy gain. None of the tested adaptive rules met both the view budget and the error criteria across splits. [Compare the original ten-frame run, all 40 frames and the failure cases](docs/results.md).

## How it works

![The timed path renders selected views and scores 64 trajectories. Offline replay reuses tokens before max pooling.](docs/figures/pipeline.png)

The timed comparison skips work before projection and encoding. Offline, we save the 256 × 384 token array from each view. Taking the elementwise maximum over a different subset lets us check which omissions change the winning path without rerunning the encoder.

| Research question | Code |
| --- | --- |
| Does dropping a miscalibrated camera help? | [Camera removal](experiments/camera_removal/) |
| Which views can be skipped before encoding? | [Fixed view selection](experiments/view_selection/) |
| What made the planner switch paths? | [View restoration and rescoring](experiments/restoration/) |
| Can we tell when to stop adding views? | [Early exit](experiments/early_exit/) · [Cross-scene reference](experiments/omission/protocol.md) |

## Try it without weights or data

From the repository root, check the [aggregate results](results/) with Python 3.10 or later. No packages are required.

```bash
python -m unittest discover -s tests -p "test_results*.py"
```

To redraw the four figures in `runs/figures/`, install Matplotlib and run

```bash
python -m pip install matplotlib
python scripts/plot_results.py
```

The [reproduction guide](docs/reproduction.md) covers full tests, synthetic inference, the data layout and the paired CPU benchmark.

## Scope and credits

This small offline study measures agreement with recorded trajectories. It establishes neither closed-loop performance nor driving safety. Further validation needs independent scenes. We did no additional training.

The project owner set the research questions and constraints. OpenAI Codex assisted with experiment design, implementation, execution, analysis and documentation. The models and data come from the [credited upstream projects](NOTICE.md).

Obtain weights and data separately under their non-commercial terms. Tables and charts derived from nuScenes Mini are covered by the [nuScenes Dataset Terms](https://nuscenes.org/terms-of-use) and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). **No general open-source license is granted for original project material.** Check the [component terms and attribution](NOTICE.md) before reuse.
