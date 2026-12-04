# C192 iPhone Motion Capture

Record accelerometer and gyroscope data in iPhone Safari and export a CSV for the C192 predictor. This static capture page can be hosted on its own. The phone processes the sensor data in the browser. Downloading or sharing the CSV requires a user action.

## Capture on iPhone and predict on Windows

1. Open the HTTPS capture page directly in iPhone Safari. Tap **Start capture** and allow motion-sensor access. [Open the capture page](https://aps360-c192-iphone-capture.blushthrush9.chatgpt.site)
2. Fasten the iPhone at your waist with the screen facing out. From portrait, rotate it counterclockwise so its right edge is on top. The countdown starts once all six motion axes are available. Keep the page visible and continue the same activity until recording ends. Use **Cancel capture** during the sensor check, countdown, or recording.
3. Tap **Download CSV**, then find the file in **Files** on the iPhone. A failed or cancelled retake leaves the last successful CSV available on the same page. Transfer the original file to Windows using iCloud Drive, LocalSend on the same network, or your usual file-sharing app. [Apple download instructions](https://support.apple.com/en-us/102440) · [iCloud Drive](https://www.icloud.com/iclouddrive/) · [LocalSend](https://localsend.org/download)
4. Start C192 on Windows. Click **Choose CSV**, select the original file, choose **Both sensors**, and run the prediction. [C192 demo instructions](../../README.md#demo)

## Local preview and deployment

Run these commands from this directory with Node.js 20 or newer. The preview and tests use built-in Node.js modules.

```sh
node scripts/preview.mjs
node --test tests/*.test.mjs
```

Open `http://127.0.0.1:4173/` to preview the interface on the computer. To test motion capture on an iPhone, deploy the contents of `dist/` to an HTTPS static host that serves `.mjs` files as JavaScript. Open the hosted page directly in Safari so it can request sensor access in a secure context. [W3C motion-event specification](https://www.w3.org/TR/orientation-event/#devicemotion-event)

## Signal processing

- The page records roughly four seconds of six-axis motion events and uses their timestamps to check coverage, event rate, and gaps. A recording needs at least 3.8 seconds of coverage, a mean event rate of at least 45 Hz, and gaps no longer than 60 ms. The pipeline resamples at 20 ms intervals, filters the continuous signal, and takes the middle 128 samples.
- Following the UCI HAR acquisition protocol, the pipeline applies a three-point median filter and a third-order 20 Hz Butterworth low-pass filter. The median filter repeats boundary samples at the endpoints. The low-pass filter starts at the steady state of the first median-filtered value. [Signal processing code](dist/signal.mjs) · [UCI HAR paper](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)
- Acceleration includes gravity and is exported in `g`. The initial mapping flips the three acceleration signs from iPhone WebKit/Core Motion to align with the Android convention used for training. Angular velocity follows WebKit's X/Y/Z order and is converted to `rad/s`. The placement instruction uses the dominant `+X` gravity component of standing windows in UCI HAR as a reference. [WebKit iOS implementation](https://github.com/WebKit/WebKit/blob/main/Source/WebCore/platform/ios/WebCoreMotionManager.mm#L212-L227) · [Android sensor axes and units](https://developer.android.com/develop/sensors-and-location/sensors/sensors_motion#sensors-motion-accel)
- Each CSV has a fixed header followed by 128 rows of six readings. The timestamps are used during processing. C192 applies its training-set normalization during inference. [CSV template](../../aps360_har/web/template.csv)

## Check on an iPhone

The automated tests use simulated sensor readings. On a new iPhone, record its model, iOS version, event rate, and longest gap. Rest the phone on each of its six faces and rotate it around each axis to check for about `1 g` of total acceleration at rest, angular velocity near `0 rad/s` at rest, and the expected axis order and signs. Then capture standing and walking at waist level and transfer the original CSV files to Windows. Check that C192 produces a prediction and record whether it matches each activity.

