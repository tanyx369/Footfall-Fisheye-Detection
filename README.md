# Staff detection by name tag on overhead fisheye CCTV

This project detects every person in an overhead fisheye CCTV video and works out which of them are **staff**, by spotting the small name tag that staff wear. For every processed frame it reports whether staff are present and where they are, and it saves an annotated video and plots. **YOLO26m** is used to for human detection, while **YOLO26n** is applied to train the tag detector model. **ByteTrack** is also used in this project to keep track of the detected staff.

It runs as a single Google Colab notebook on a free T4 GPU.

---

## How it works

```mermaid
flowchart LR
    A[Fisheye video] --> B[Rotation person detector<br/>8 rotations, YOLO]
    B --> C[ByteTrack tracking<br/>+ track clean-up]
    C --> D[Upright person crops]
    D --> E[Tag detector<br/>small YOLO model]
    E --> F[Join track pieces<br/>into paths]
    F --> G{Tag seen twice<br/>within 0.4 s?}
    G -- yes --> H[Whole path = staff]
    G -- no --> I[Visitor]
    H --> J[CSV, video, plots]
```

### 1. Finding people on a fisheye image
YOLO is trained on people standing upright. On an overhead fisheye camera, only the people at the **top** of the image look upright; everyone else appears sideways or upside down, and YOLO misses them.

`fisheye_rotate_yolo.py` solves this by rotating the frame:

1. The frame is padded into a square centred on the fisheye centre, so nothing is cut off when it turns.
2. It is rotated 8 times (every 45°), and YOLO runs on all 8 rotations in one GPU batch.
3. From each rotation, only the people in the top sector (where they look upright) are kept. Neighbouring sectors overlap slightly so nobody falls through a gap. People near the centre, where there is no "up", come from the unrotated pass only.
4. Each kept box is rotated back into the original frame as a **tilted box** (4 corners).
5. Duplicates are removed with Non-Maximum Suppression (NMS) on the tilted boxes. Ordinary NMS applied on straight boxes misses duplicates here, because a 45° box's straight outline is much bigger than the person.

<img width="1600" height="800" alt="debug_rotations" src="https://github.com/user-attachments/assets/5935cb8c-90cb-4444-9515-cb4374aa70fa" />

### 2. Tracking
[ByteTrack](https://github.com/roboflow/trackers) gives each person an ID across frames. It sometimes hands one person's ID to someone else (for example from a seated customer to a passer-by), so each track is cut into pieces when:
- the person goes missing for more than 0.4 s, or
- the box suddenly overlaps its previous position by less than 30%, or
- the box suddenly grows or shrinks by more than 1.8×.

People smaller than 45 px are ignored, as they are too far away for a tag to be visible.

### 3. Training the tag detector
Every person is cut out **upright** as a 320 × 320 crop, using their tilted box. A small YOLO model (`yolo26n`) is trained on these crops to answer "is there a tag on this person, and where?". Real tags are rare, so most training examples are synthetic:

| Source | Saved as |
| --- | --- |
| Early video frames where nobody wears a tag | each person once with no tag, twice with a **fake tag** pasted on |
| Optional extra fisheye images (people without tags) | same as above |
| `not_tags.csv`: look-alikes (hands, chair edges) a previous model got wrong | "no tag", 6 times each |
| `real_tags.csv`: hand-labelled real tags | "tag", 12 times each with small shifts |

The fake tag is drawn to match the real one (a white card with a black strip and three black keys). It is squashed, rotated to a random angle, blended into the clothing (only its dark parts show on a light shirt, only its light parts on a dark top), blurred slightly and saved at a random JPEG quality, so it looks like a tag seen through a real camera.

### 4. Deciding who is staff
1. **Find tags.** Every person crop is checked by the tag detector. A tag only counts if it sits near the middle of the person's box, and each tag is given to the one person whose centre it is closest to (a tag can also appear in a neighbour's crop).
2. **Join track pieces into paths.** Each piece is matched to the piece most likely to be the same person a moment later, using distance, predicted walking position and how long they were missing (at most 0.8 s, 360 px, and a walking speed of 750 px/s). Two pieces are **never** joined if someone else was still standing at one of the spots. This stops a seated customer from being merged with a staff member who walks past them.
3. **Label staff.** A path is staff if the tag is seen (confidence ≥ 0.65) in two frames at most 0.4 s apart; a single sighting is often a mistake. The label then covers the **whole** path, including moments when the tag is hidden or the person has their back to the camera.
4. **Fill gaps.** Short gaps where a staff member was not detected are filled in by a straight line between the positions either side, and marked as estimated.

### 5. Works on any video size and frame rate
Every frame is resized so its diagonal is 1200 px, and about 12.5 frames per second are processed. All time settings are written in seconds. So the same settings, and the tag size the detector learned, work for other resolutions and frame rates.

---

## Output Results

### 1. Final staff detection video
https://github.com/user-attachments/assets/96791cf3-ba42-4b04-8b9e-1c1b3cbe65bf

### 2. Frames where staff is detected

One staff member appears in sample.mp4. He's detected from frame **340** to frame **1340**, which is about 13.6 s to 53.6 s in the video.

His tag is first seen at frames **378** to **384**. Two sightings that close together (within 0.4 s) are enough to mark his whole path as staff. That's why frames **340** to **376** are labelled staff too, even though no tag had been seen yet.

After that, the tag is visible in only 62 of his 501 frames. Most of those come as he walks up and down the middle aisle and passes the top or bottom of the image. He's still tracked when the tag is hidden, because the staff label belongs to his path, not to individual frames:

- ByteTrack follows him from frame to frame.
- The path linking step joins the pieces of his track again whenever the tracker loses him for a moment.

Complete record of the staff detection can be viewed in staff_frames.csv

<img width="1542" height="521" alt="staff_plots" src="https://github.com/user-attachments/assets/e1257486-06e9-401b-be11-8d83469c7bde" />

---

## Repository contents

| File | What it is |
| --- | --- |
| `staff_tag_rotation.ipynb` | The whole pipeline, as a Colab notebook. It also writes `fisheye_rotate_yolo.py` when run. |
| `real_tags.csv` | Hand-labelled real tags for `sample.mp4` (training only) |
| `not_tags.csv` | Hand-labelled look-alikes for `sample.mp4` (training only) |
| `tag.pt` | *(optional)* A trained tag detector, so others can skip training |

---

## Running it

### Requirements
- A Google account and [Google Colab](https://colab.research.google.com/) with a **T4 GPU** (Runtime > Change runtime type).
- An overhead fisheye CCTV video (`.mp4`, `.avi`, `.mov` or `.mkv`).

The notebook installs everything it needs (`ultralytics`, `supervision`, `trackers`). YOLO weights are downloaded automatically on first use.

### Option A: train the tag detector and run (full pipeline)
1. Open `staff_tag_rotation.ipynb` in Colab.
2. Set the runtime to **T4 GPU**.
3. In the upload cell, choose your video, plus `real_tags.csv`, `not_tags.csv` and `external_images.zip` if you have them.
4. In the **Settings** cell, set `TAG_FREE_UNTIL` to a frame number before which nobody in your video wears a tag.
5. Run all cells from top to bottom.
6. The last cell downloads the results and `tag.pt`. Keep `tag.pt` to reuse it.

### Option B: use a trained `tag.pt` on a new video
1. Open the notebook in Colab with a **T4 GPU**.
2. In the upload cell, choose the new video and `tag.pt`. No label files are needed.
3. If the fisheye circle is not in the middle of the frame, set `CENTRE = (x, y)` in the Settings cell.
4. Run **Setup**, **Step 1**, **Step 4** and **Step 5**.
5. **Skip Steps 2 and 3**, otherwise the detector is retrained and `tag.pt` is overwritten.

### Option C: run the full pipeline locally
You can also run the Jupyter Notebook file locally by fork and pull this repository to your device. Make sure that you set the **VIDEO** variable to your video file path.

---

## Training inputs (optional)

### `real_tags.csv`: real tags labelled by hand
One row per tag. Frame numbers are the video's own; positions are in the original video's pixels.

```csv
frame,x1,y1,x2,y2
460,437,49,453,56
812,499,655,516,665
```

### `not_tags.csv`: people who have no tag
The centre of a person who looks like they have a tag but doesn't (a hand, a chair edge). Useful for correcting mistakes a previous model made.

```csv
frame,x,y
392,259,83
498,610,665
```

Labels on frames that the notebook doesn't process (it uses every 2nd frame at 25 fps) are skipped and listed in the output. A frame can have several rows.

### Extra fisheye images
Overhead fisheye CCTV images of people **without** tags give the detector more people, clothes and floors to learn from. Put them in a folder, zip it as `external_images.zip` and upload it with the video; subfolders are fine. Or set `EXTERNAL_DIR` to a folder in Google Drive. If the fisheye circle is not in the middle of these images, set `EXTERNAL_CENTRE`.

---

## Main settings

All are in the **Settings** cell. Distances are in pixels at the working size (1200 px diagonal).

| Setting | Default | What it controls |
| --- | --- | --- |
| `CENTRE` | `None` (middle) | Fisheye centre of the video, in the original video's pixels |
| `STEP` | 45 | Rotation step in degrees (45 = 8 rotations; 30 = 12, slower but finer) |
| `MIN_SIZE` | 45 px | Smallest person checked for a tag |
| `TAG_CONF` | 0.65 | How sure the detector must be before a tag sighting counts |
| `PAIR_GAP` | 0.4 s | Max time between the two sightings that make a path staff |
| `SPLIT_GAP` / `MAX_GAP` | 0.4 s / 0.8 s | Gap that splits a track / longest gap that can be joined |
| `MAX_SPEED` / `MAX_JUMP` | 750 px/s / 360 px | Limits on how far a path can jump across a gap |
| `SEATED_DIST` | 35 px | How close counts as "the same spot" |
| `EPOCHS` | 15 | Tag detector training rounds |
| `TAG_FREE_UNTIL` | 300 | Frames before this have no tags (used for training) |

---

## Outputs

| File | Contents |
| --- | --- |
| `staff_frames.csv` | One row per processed frame: `frame`, `staff_present`, `path`, `x`, `y`, `tag_visible`, `estimated`. Positions are in the original video's pixels. Several staff in one frame give several rows. |
| `staff.mp4` | The annotated video (see colours below) |
| `staff_plots.png` | A timeline of staff presence and tag sightings, and staff positions over the first frame |
| `tag.pt` | The trained tag detector |

The notebook also prints the frame ranges in which staff are present.

**Video colours:**
- Green box: staff, tag visible in this frame
- Orange box: staff, tag hidden in this frame
- Grey label: staff not detected in this frame, position estimated
- Red dot: staff position; yellow line: where they walked in the last 2 seconds

---

## Limitations

- **Camera height.** The tag detector learns the tag's size from one camera. If people look much bigger or smaller in a new video, accuracy drops; retrain with labels from that camera.
- **Hand labels are per video.** `real_tags.csv`, `not_tags.csv` and `TAG_FREE_UNTIL` describe `sample.mp4` only. Make new ones to retrain on other footage.
- **Tags must be seen.** Staff who never show their tag twice within 0.4 s are missed. A visitor's path wrongly joined to a staff path is labelled staff too.
- **Speed.** Eight YOLO passes per frame are slow without a GPU.

---

## Built with
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) for person and tag detection
- [Roboflow Trackers](https://github.com/roboflow/trackers) (ByteTrack) and [Supervision](https://github.com/roboflow/supervision)
- OpenCV, NumPy, pandas, Matplotlib
