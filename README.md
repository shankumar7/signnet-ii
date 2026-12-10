<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="SignNet II" src="assets/logo-light.svg" width="480">
  </picture>

  <p>
    Real-time, two-way translation between American Sign Language and English,<br>
    built on hand and body tracking, running on an ordinary laptop CPU.
  </p>

  <p>
    <a href="https://github.com/shankumar7/signnet-ii/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/shankumar7/signnet-ii/actions/workflows/tests.yml/badge.svg"></a>
    <img alt="Python" src="https://img.shields.io/badge/python-3.10–3.12-4F46E5">
    <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-SVM-4F46E5">
    <img alt="MediaPipe" src="https://img.shields.io/badge/MediaPipe-Holistic-4F46E5">
    <img alt="License" src="https://img.shields.io/badge/license-MIT-4F46E5">
  </p>
</div>

<br>

People who sign and people who don't usually need an interpreter to talk. SignNet II closes that gap in both directions on an ordinary laptop: it reads signs from a webcam and writes them as English, and it turns typed English back into signs.

<table>
  <tr>
    <th width="45%">Sign → Text</th>
    <th>Text → Sign</th>
  </tr>
  <tr>
    <td><img src="docs/images/sign_to_text.gif" alt="Signs from the sample video recognised frame by frame"></td>
    <td><img src="docs/images/text_to_sign.png" alt="How can I help you, shown as five signs"></td>
  </tr>
  <tr>
    <td>The sample video: hand skeleton, predicted word, confidence and the sentence so far.</td>
    <td>“How can I help you?” as a sequence of signs.</td>
  </tr>
</table>

## Highlights

- **Two-way.** Sign to text from a webcam or video, and text to sign from any sentence.
- **Reads the hand in context.** Hand shape alone cannot tell *I* from *love* or *sorry*, which are all made against the chest. SignNet II also tracks the upper body and the second hand, so it knows where the sign is made.
- **Real time on a CPU.** A frame becomes about 100 numbers, so recognition runs at webcam speed without a GPU, and the app does not need TensorFlow.
- **Works for any signer.** Features are made independent of where the signer stands, how close they are to the camera, and whether they sign left- or right-handed.
- **Builds sentences, not just labels.** A sign is written once it is held steadily, so holding a sign does not repeat it every frame.
- **Measured honestly.** Results come from grouped cross-validation, so augmented copies of the same photo never leak between training and testing.

## How it works

```mermaid
flowchart LR
    subgraph S2T["Sign → Text"]
        A[Webcam / video frame] --> B[MediaPipe Holistic<br/>both hands + upper body]
        B --> C[Hand shape<br/>42 coordinates +<br/>210 joint distances]
        B --> D[Body context<br/>hand position vs chest and face,<br/>second hand]
        C --> K[SVM classifier]
        D --> K
        K --> E[Word + confidence]
        E --> F[Stability filter] --> G[Sentence]
    end
    subgraph T2S["Text → Sign"]
        H[Typed sentence] --> I[Tokenise + map<br/>phrases and synonyms]
        I --> J[Sign sequence<br/>with unknown words marked]
    end
```

**Sign to text.** Each frame goes through MediaPipe Holistic, which tracks both hands (21 keypoints each) and the upper body. The signing hand is the larger one in view. Its keypoints are shifted so the wrist is at the origin, scaled to unit size, and mirrored for left-handed signers, then described by those 42 coordinates plus the distances between every pair of joints (210 values), which capture the hand shape directly: how far apart the fingertips are and how curled each finger is.

Shape is not the whole sign, so the model also gets the body context: where the wrist and the centre of the hand are relative to the chest, where the face is, and, when the second hand is visible, where it is and what shape it makes. Positions are measured from the centre of the shoulders in units of shoulder width, so they do not depend on where the signer stands or how far they are from the camera. An RBF support vector machine classifies the combined features into one of 18 words. A stability filter only writes a word once it has been the top prediction in 6 of the last 10 frames, so a held sign is written once.

**Text to sign.** The sentence is lower-cased and split into words, multi-word phrases such as *thank you* are matched first, and common variants (*thanks*, *yeah*, *wants*) map to the sign they share. Each recognised word is shown as its reference sign; words outside the vocabulary are shown greyed out so the reader knows they were not signed.

## Results

Evaluated with grouped 5-fold cross-validation on 476 samples (224 distinct photos, 18 signs). The dataset contains up to three augmented copies of each photo, so all copies of a photo are kept in the same fold. A random split would let the model see near-identical copies of its test images and report inflated accuracy.

| Model | Sees | Accuracy | Macro-F1 |
|:--|:--|--:|--:|
| Original prototype: 1×1 CNN + attention + LSTM | hand shape | 72.2 % ± 5.9 | 0.691 |
| Transformer encoder over the 21 joints | hand shape | 69.4 % ± 10.3 | 0.673 |
| Transformer + augmentation (rotation, scale, noise) | hand shape | 77.5 % ± 6.6 | 0.756 |
| Transformer + joint-distance branch + augmentation | hand shape | 79.7 % ± 6.2 | 0.765 |
| Joint-distance features + SVM | hand shape | 82.1 % ± 6.2 | 0.795 |
| **Joint-distance features + body context + SVM (shipped)** | **hand shape, position, second hand** | **89.0 % ± 3.2** | **0.880** |

The neural models in [`signnet/model.py`](signnet/model.py) were the starting point, but with about 200 distinct photos they could not beat a well-chosen representation. Pairwise joint distances helped every classifier tried, and the SVM on those features generalised best. Adding body context then cut the error rate by more than a third and made results steadier across folds. The full numbers are in [`reports/metrics.json`](reports/metrics.json).

Body context helped most where hand shape is ambiguous:

| Sign | Hand shape only | With body context | Why |
|:--|--:|--:|:--|
| *love* | 45 % | **90 %** | Arms crossed on the chest: the second hand and the position give it away |
| *sorry* | 38 % | **67 %** | A fist circling on the chest, easily confused with other chest signs |
| *help* | 68 % | **79 %** | Two-handed: one hand rests on the other |

<p align="center">
  <img src="docs/images/confusion_matrix.png" alt="Confusion matrix" width="560">
</p>

The largest remaining confusions are *how* (73 %), which is two-handed but whose hands often overlap so much that the tracker loses one, and *sorry*, which still shares its place and a similar hand shape with *I* and *my*. Both point to signs that differ in movement rather than in a single frame, which is the next step below.

## Getting started

Requires Python 3.10 to 3.12 (MediaPipe does not support 3.13 yet) and a webcam for live use.

```bash
git clone https://github.com/shankumar7/signnet-ii.git
cd signnet-ii
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The trained model is included, so the app works straight away. In the app:

- **Sign to Text** tab: click *Start webcam* and sign one of the 18 words, or *Open video…* and pick `data/sample_video.mp4`.
- **Text to Sign** tab: type a sentence, press *Translate*, then *Play* to step through the signs one at a time.

### Try it in a browser

An optional Gradio interface lets you submit the included sample clip or a short video from your computer:

```bash
pip install -r requirements-demo.txt
python scripts/web_demo.py
```

Open the localhost URL printed by Gradio. The demo binds to `127.0.0.1` and does not create a public share link. Uploaded videos are processed by the local Python process. Use non-sensitive clips, and keep videos at or below 900 frames. For a public hosted demo, deploy this app to an account and machine you control, review its upload and retention behavior, and explicitly configure a public URL there.

The browser demo is a convenience wrapper around the same frame classifier as the desktop app; it is not a separate model or an evaluation benchmark.

<p align="center"><img src="docs/images/app.png" alt="The SignNet II app recognising the sign for get and building a sentence" width="760"></p>

### Rebuilding the model

```bash
pip install -r requirements-dev.txt   # adds TensorFlow for the comparison models
python scripts/extract_landmarks.py   # photos -> hand + body features in data/landmarks.npz
python scripts/train.py               # compare all models, train the shipped one (≈20 min on CPU)
python scripts/make_demo.py           # regenerate the images in this README
pytest                                # unit tests
ruff check .                          # lint
```

## Vocabulary

SignNet II recognises 18 everyday ASL signs:

> I · apple · can · get · good · have · help · how · like · love · my · no · sorry · thank you · want · yes · you · your

Adding a sign means adding a folder of example photos to `data/dataset/<word>/`, a reference image to `assets/signs/`, the word to `signnet/vocabulary.py`, and retraining.

## Project structure

```
app.py                     Desktop app (Tkinter)
signnet/
  body.py                  MediaPipe Holistic tracking and body-context features
  landmarks.py             Hand keypoint normalisation and drawing
  classifier.py            Shipped model: hand shape + body context + SVM
  model.py                 Neural models used for comparison
  augment.py               Keypoint augmentation for the neural models
  translator.py            Sign-to-text with sentence building, text-to-sign
  vocabulary.py            Signs, phrases and synonyms
scripts/                   Landmark extraction, training, demo generation
data/dataset/              Training photos, one folder per sign
models/                    Trained model
reports/                   Evaluation results
assets/                    Logo and reference sign images
docs/                      Project abstract, report and README images
tests/                     Unit tests
```

## Limitations and next steps

- **Static signs only.** Each frame is classified on its own. Signs that depend on movement need a sequence model over several frames; the landmark pipeline already produces the per-frame input for that.
- **Small vocabulary and dataset.** 18 signs from 224 distinct photos. More signers, lighting and backgrounds would make it more robust, and would give the transformer models in `signnet/model.py` enough data to be worth revisiting.
- **Text to sign uses reference images.** A natural next step is an animated avatar driven by keypoints.
- **Word-for-word output.** ASL grammar differs from English; a gloss-to-English language model would make sentences read naturally.

## Contributing

Bug reports, new signs and more training photos are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and how to add a sign, and please follow the [Code of Conduct](CODE_OF_CONDUCT.md). Security issues go through [SECURITY.md](SECURITY.md). Changes between versions are listed in the [changelog](CHANGELOG.md).

## Citation

If SignNet II is useful in your work, please cite it using the metadata in [CITATION.cff](CITATION.cff), or the *Cite this repository* button on GitHub.

## Credits

- Training images: [ASL Dataset](https://universe.roboflow.com/asl-dataset/asl-dataset-p9yw80) on Roboflow Universe.
- Hand and body tracking: [MediaPipe Holistic](https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker).
- The original project abstract and report are in [`docs/`](docs).

## License

[MIT](LICENSE)
