# Why the bottle tips in the replay

Open the MP4 on GitHub or download it and play it locally. Each comparison uses wrist footage and simulated states matched on the recording clock for UMI006_20261121T191133Z.

| What to look at | Open |
| --- | --- |
| At 24.83 s the left hand still grips the real bottle. Compare that with the simulated bottle at two table heights. | [Watch the bottle tip](bottle-tip-at-two-heights.mp4) · [Still](bottle-tip-at-24-83s.jpg) |
| The simulated right finger hits the table from 24.99–26.27 s in the reference run. The circle marks the contact point. | [Watch the right wrist and table](../Recorded%20cap%20alignment/table-contact-side-by-side.mp4) · [Still at 25.59 s](table-height-at-25-59s.jpg) |
| At 10.04 s the simulated left pads touch the bottle body 107 and 122 mm above its base. The corresponding camera frame shows where the blue pads sit against the real label. | [Compare the left grasp](left-grasp-on-aquafina.jpg) |
| An earlier fixture run shows the left gripper releasing the bottle around 30.7 s. | [Watch the earlier set-down](../Set-down%20comparison/bottle-release-side-by-side.mp4) |

## What changed when the table moved

All five runs replayed the same 1,777 motor commands. Each height adjustment moved the support surface and the initial bottle placement together. Heights below are relative to the [reference replay](../Recorded%20cap%20alignment/late-mid/feasibility.json). The reference itself is 5 mm below the nominal fixture.

| Additional lowering | Intervals with right gripper/table contact | First bottle tilt past 45° | Cap released |
| ---: | ---: | ---: | :--- |
| 0 mm | 33 | 24.67 s | No |
| 5 mm | 31 | 65.02 s | No |
| 10 mm | 29 | 65.82 s | No |
| 20 mm | 24 | 66.22 s | No |
| 30 mm | 9 | 66.10 s | No |

The bottle starts tipping before the first right-gripper/table contact in the reference run. At 24.83 s the original left fingertips measured 2.57 N and 3.33 N. Neither the reference nor the 5 mm lower simulation registered left-tool/bottle contact between 23.60 and 24.83 s. Lowering the table 5 mm kept the bottle upright through that moment, but the right hand then missed the cap. The height tests used approximate bottle geometry and simulated registration. A physical replay still needs measured fixture and gripper alignment. [All results and command hashes](comparison.csv)

## Reproduce the comparison

From the repository root, run the following command with Python 3. It checks the saved motor commands against one another, reads all five per-waypoint reports, and regenerates the table.

```sh
python3 work/table-contact-review/check_heights.py
```

To render the videos, install the [mounted-gripper simulation dependencies](../UMI%20mounted%20demo/README.md), set `HUNTER_DIR` to Hunter’s extracted MuJoCo asset directory, and activate the simulation Python environment. Provide the source MCAP chunks for this session in recording order. The first two chunks cover both clips.

```sh
python -m pip install av mcap protobuf Pillow
python work/recorded-cap/decode.py /path/to/first_data.mcap /path/to/second_data.mcap
python work/table-contact-review/render_contact.py
python work/table-contact-review/compare_tip.py
python work/table-contact-review/grasp_height.py
```

The uncompressed wrist frames stay in the local frame cache. The earlier set-down comparison uses the same decoder with `--setdown`. The checked-in MP4s work without source data or software installation.
