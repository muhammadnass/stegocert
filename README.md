# StegoCert

Certify how much an image can carry *before* you hide a message in it.

StegoCert hides text in images with a small neural network and issues a **Certified Recoverable Payload**: the largest message that will survive a chosen lossy channel at a loss rate you choose, or a refusal. It runs on an ordinary CPU; no NVIDIA GPU is needed.

## Set up once (Ubuntu)

1. Open this folder in VS Code: **File → Open Folder**.
2. Open the terminal (**Ctrl + `**) and run:

```bash
bash setup.sh
```

It checks for 3 GB of free space, downloads a few hundred megabytes, and needs roughly 2 GB when finished. If it asks for `python3-venv`, run the command it prints and start it again.

## Use the app

```bash
bash start_app.sh
```

The app opens at http://127.0.0.1:5000 and is reachable from this computer only. The trained model is included, so it works straight after setup.

- **Certify and hide**: choose an image, message, passphrase, channel and accepted loss rate. If the message is certified, download the PNG.
- **Send and reveal**: pass the PNG through an emulated channel, then read the message back.

Always send the PNG. Saving it as JPEG yourself adds damage that the certificate does not cover.

## Use the command line

```bash
source .venv/bin/activate
python -m stegocert certify photo.jpg
python -m stegocert hide photo.jpg "Meet at 6" out.png --key "my passphrase"
python -m stegocert send out.png received.png --channel social
python -m stegocert reveal received.png --key "my passphrase"
```

## Reproduce the paper

| Command | What it does | Time |
|---|---|---|
| `bash run_all.sh results` | Recomputes all tables and figures from the saved outcomes | a few minutes, plus a 280 MB image download the first time |
| `bash run_all.sh` | Everything from nothing: images, training, sending, evaluation | several hours; run it overnight |

In VS Code the same commands are under **Terminal → Run Task**.

## Test on a real platform

The channels in the main experiments are emulated. This tests the certificates on a real platform with one upload per photo, using 200 public BSDS500 photographs that were never used for training or calibration. The plan is fixed in `PLATFORM_TEST_PROTOCOL.md`.

```bash
# make the images yourself (needs the image download)
python -m experiments.s8_field_images
python -m stegocert field-prepare field_test/photos field_test/sent

# send every send_*.png to the platform as a photo, download them all into field_test/whatsapp/
python -m stegocert field-score field_test/sent field_test/whatsapp
```

The result, with an exact 95% confidence interval, is saved in `field_test/sent/field_result.json`. Copy it elsewhere before scoring another platform, because it is overwritten.

### Large photographs

```bash
python -m experiments.s8_large_photos            # downloads about 2.6 GB from the Ubuntu archive
python -m experiments.s11_large_field prepare
python -m experiments.s11_large_field score RECEIVED_FOLDER
```

## Results on WhatsApp Web

| Test | Received | Mean message | Lost |
|---|---|---|---|
| Small images, broad certificate | 194 | 10 bytes | 0 |
| Small images, long messages | 199 | 56 bytes | 0 |
| Large photographs, resized by the platform | 150 | 1,980 bytes | 1 |

Details and departures from the plan are in `PLATFORM_TEST_PROTOCOL.md`; the records are in `results/platform_whatsapp*.json`.

## What is where

| Folder | Contents |
|---|---|
| `stegocert/` | The tool: codec, framing, channels, recoverability model, certificates, app |
| `experiments/` | Steps s0 to s11, one file each |
| `models/`, `results/` | Trained weights and every measured result |
| `tests/` | `python -m pytest` |

## Limits you should know

- A certificate covers **recovery, not secrecy**. The hidden message can be detected; see `results/security.json`.
- The passphrase scrambles the message but does not encrypt it. Encrypt confidential text first.
- In the app, images are resized to 256 × 256 and a message can be at most 56 bytes. The large-photograph version (2,048 pixels, up to 2,000 bytes) is in `stegocert/large.py` and `experiments/s8_large_photos.py` to `s11_large_field.py`, not yet in the app.
- Certificates hold for images and channels like those used for calibration.

The ImageNet sample images are for research use and are downloaded by the script, not included here.

## Licence

MIT, see `LICENSE`. The licence covers the code and the trained models, not the photographs, which keep their own licences.
