# Privacy Policy

Last updated: 10 December 2026

This policy covers the Invisibility Cloak browser demo at https://rri-atharv37.github.io/invisibility-cloak/ (the "demo"). It is written for users in India and follows the Digital Personal Data Protection Act, 2023.

## What the demo does with your camera

When you press "Start camera", your browser asks for permission to use your camera. If you allow it, video frames are processed **only inside your browser, on your device**. The demo uses them to build a picture of the background, learn the colour of your cloth, detect where a person is in the frame, and draw the see-through effect.

- No camera frame, image, video or measurement is sent to us or to anyone else.
- Nothing from the camera is stored after you close or reload the tab, unless you choose to save it (see below).
- The demo does not use your microphone.

## What you can save

The "Still" and "Record" buttons create an image or video file and hand it to your browser as a normal download. That file stays on your device. We never receive a copy.

## What is stored in your browser

The demo saves three display settings (cinematic look on/off, person guard on/off, colour tolerance) in your browser's local storage so they are remembered next time. They contain no information about you. See the [Cookie Policy](#/cookies).

## Third parties

The demo is a static website hosted on **GitHub Pages**, operated by GitHub, Inc. When your browser downloads the page, the demo's code and its segmentation model file, GitHub receives the technical data any website receives, such as your IP address, browser type and the time of the request, and may keep it in its server logs under the [GitHub Privacy Statement](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement). All demo files come from that same site. The demo makes no requests to any other server.

We do not use analytics, advertising or tracking of any kind, and we do not sell or share personal data.

## Children

The demo is not directed at children. If you are under 18, please use it with the involvement of a parent or guardian.

## Your rights

Because we do not collect or store personal data, we hold nothing about you to access, correct or erase. You can clear the saved display settings at any time by clearing this site's data in your browser. Questions or grievances under the Digital Personal Data Protection Act, 2023 can be raised through the contact below.

## The desktop (Python) app

The downloadable Python app also processes the camera only on your computer. It writes files only when you press a save or record key, into a `recordings` folder on your own disk. The one exception is a cache folder, `~/.cache/invisibility-cloak/`, where the app keeps the fitted colour of your cloth (a few numbers, no image) in `last_model.json` after each calibration, so that the `L` key can load it again, and the segmentation and tracking models it downloads. Delete the folder to remove them.

## Changes

If the way the demo handles data changes, this page will be updated and the date above changed.

## Contact

Open an issue at https://github.com/RRI-Atharv37/invisibility-cloak/issues.
