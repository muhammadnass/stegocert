# Real-platform test: plan fixed before any result was seen

Written 26 December 2026, before any image was sent.

- **Images:** all 200 BSDS500 photographs of the held-out "shift" split. None was used for training or calibration, and none is left out.
- **Certificate:** strict, envelope of the three emulated channels, 10% loss level, 90% confidence.
- **Messages:** one random message of the full certified size per certified image.
- **Sending:** each `send_*.png` file once per platform, as a photo, in the platform's standard quality.
- **Receiving:** every photo downloaded from the chat, none removed or sent again because its message was lost.
- **Outcome:** share of received messages not recovered exactly, with an exact 95% Clopper-Pearson interval. The number of photos that could not be downloaded is reported separately.
- **Reading:** the certificate is supported on a platform if the upper limit of the interval is below 10%, contradicted if the lower limit is above 10%, and otherwise undecided.
- **Reporting:** the result is reported in the paper whatever it is.

## Record for each platform

| Platform | Date | App used to send | App used to download | Quality setting | Phone or browser version |
|---|---|---|---|---|---|
| WhatsApp | 26 Dec 2026 | WhatsApp Web | WhatsApp Web | Default; HD shown but not available | Chrome on Ubuntu (version not recorded) |

## Result 1: WhatsApp

194 sent in three batches (10, 95, 89), 194 received, 0 lost, 95% interval 0% to 1.9%. Supported. WhatsApp applied JPEG quality 92 with 4:2:0 subsampling and did not resize. The first 10 were checked for processing before the rest were sent, and are included.

## Test 2: long messages (added after Result 1 was known, before anything of it was sent)

- **Why:** WhatsApp proved to be a mild channel, so certificates for the harder envelope were cautious. This test uses the certificate for the matching channel, light recompression, which allows much longer messages.
- **Images:** the same 200 photographs. All 200 received a certificate for 56 bytes, the largest size.
- **Everything else** (strict certificate, 10% level, one transmission, no exclusions, interval, reading rule, reporting) is as above.
- In the paper it is to be described as added after the first result.

### Result 2

200 sent, 199 received, 0 lost, 95% interval 0% to 1.8% (0% to 2.8% if the missing photo is counted as lost). Supported.

**Departures from the plan.** All 200 were first sent together at about 22:31, did not display completely, were deleted and were sent again in two groups of 100 (22:42 and 23:08), before any image had been decoded. `send_000.png` was not in the first download, and that group had already been deleted from the chat, so it is counted as not received.

## Resizing trial (28 December 2026)

Five public photographs without hidden messages, sent once through WhatsApp Web at default quality. Longer side 1200 and 1600: size kept. Longer side 2048, 2560 and 3200: reduced to 1600. All JPEG quality 92, 4:2:0. No size between 1600 and 2048 was tried.

Compressing the sent images locally (Pillow, quality 92, 4:2:0) reproduces all 393 different images returned in tests 1 and 2, and the two unresized trial photographs, pixel for pixel. The resized ones were not reproduced exactly with any of five standard filters.

**Correction, same day:** Chrome's own `createImageBitmap` resizing at its default setting, saved as JPEG quality 92, reproduced the 3200-pixel photograph byte for byte and the other two resized ones closely (46-47 dB). WhatsApp Web therefore appears to resize in the browser, and a sender with the same browser could largely predict the result.

## Test 3: large photographs (plan fixed 28 December 2026, before anything of it was sent)

- **Why:** to test certificates on photographs that the platform resizes. Added after Results 1 and 2 and the resizing trial were known.
- **Images:** 150 photographs drawn at random from 631 (wallpaper packages of the Ubuntu archive, screened by eye for real photographs before any result existed). None was used for training or calibration. None is left out. Longer side 2048 pixels.
- **Certificate:** strict, 10% loss level, 90% confidence, calibrated on 351 other photographs. Declared channel: longer side reduced to 1280-2048 pixels, unknown resizing filter, JPEG quality 70-95. The range was set after the resizing trial but is wider than what the trial showed.
- **Messages:** one random message of the full certified size per photograph: 2,000 bytes in 147, 1,024 bytes in 3. All 150 were certified.
- **Sending:** each `big_*.jpg` once through WhatsApp Web as a photo at default quality, in three groups of 50.
- **Receiving, outcome, reading and reporting:** as in the first plan. Photographs that cannot be downloaded are reported separately.
- **Rehearsal, before sending:** with Chrome's resizing to 1600 pixels at quality 92, 0 of 150 were lost. With one random draw from the declared channel, 14 of 150 (9.3%, 95% interval 5.2% to 15.2%). The expected result on WhatsApp Web is therefore few or no losses. Nothing was changed after the rehearsal.

### Result 3

150 sent once each in three groups of 50 (28 December 2026, about 02:39, 12:02 and 12:13), 150 received, 1 lost (`big_002.jpg`, 5 of 16,016 bits wrong), 95% interval 0.02% to 3.7%. Supported. No departures from the plan. Group 1 was checked for completeness before the others were sent; no message was decoded until all three groups were in.
